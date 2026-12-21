"""Train the MLP model and evaluate it (Issue #10).

Usage:
    uv run python -m src.train_mlp                # 訓練並在 test 集評估
    uv run python -m src.train_mlp --split val    # 調參用 (#11)：只看 val，不碰 test
    uv run python -m src.train_mlp --fake         # 用假資料測試流程（不寫入 results.csv）
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from src.evaluate import evaluate, format_metrics, log_result
from src.models.mlp import MLPModel

matplotlib.use("Agg")  # 只存檔、不開視窗，避免 Windows 上 Tk 初始化失敗

SEED = 42


def fake_dataset(window: int, num_features: int = 11, n: int = 2000):
    """產生假資料（已正規化）：y 是最後一小時 PM2.5（第 0 欄）加上雜訊。"""
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(n, window, num_features)).astype(np.float32)
    y = np.repeat(x[:, -1, :1], 6, axis=1) + 0.1 * rng.normal(size=(n, 6))
    y = y.astype(np.float32)
    a, b = int(n * 0.7), int(n * 0.85)  # 依順序 70 / 15 / 15
    return x[:a], y[:a], x[a:b], y[a:b], x[b:], y[b:]


def load_data(window: int, features: str, fake: bool):
    """回傳正規化後的六個陣列，以及把 PM2.5 轉回 μg/m³ 的函式。"""
    if fake:
        return fake_dataset(window), lambda y: y * 10.0 + 30.0
    from src.dataset import inverse_transform_pm25, load_dataset

    return load_dataset(window, features), inverse_transform_pm25


def train(model, x_train, y_train, x_val, y_val, args, device):
    """MSE + Adam，用 val loss 做 early stopping，回傳最佳模型與 loss 紀錄。"""
    # 資料量小，整份放上 device，省去逐批搬移
    x_train, y_train, x_val, y_val = (
        torch.from_numpy(a).to(device) for a in (x_train, y_train, x_val, y_val)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    history = {"train": [], "val": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        # 批次依時間順序、不打散，與 LSTM / GRU 的比較條件一致（#14）
        for idx in torch.arange(len(x_train), device=device).split(args.batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        train_loss = total / len(x_train)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}")

        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("val loss 一直是 NaN，請檢查資料或調低學習率")
    model.load_state_dict(best_state)
    return model, history


def plot_loss(history, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train"]) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train"], label="train")
    plt.plot(epochs, history["val"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.title("MLP loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"loss curve saved to {path}")


def main(argv: list[str] | None = None) -> None:
    # 預設值為 #11 調參選出的最佳設定
    parser = argparse.ArgumentParser(description="Train MLP for PM2.5 forecasting")
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--features", default="all")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--no-residual", action="store_true", help="關閉殘差預測")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split", choices=("val", "test"), default="test", help="評估用的資料")
    parser.add_argument("--fake", action="store_true", help="用假資料測試流程")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    (x_train, y_train, x_val, y_val, x_test, y_test), to_ugm3 = load_data(
        args.window, args.features, args.fake
    )
    model = MLPModel(
        window=args.window,
        num_features=x_train.shape[2],
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
        residual=not args.no_residual,
    ).to(device)
    model, history = train(model, x_train, y_train, x_val, y_val, args, device)

    # 只有最終設定（W=24、全部特徵、種子 42）評估 test 時才寫進 models/；
    # 調參、視窗比較（#8）與假資料放 results/checkpoints/（不進 git），避免覆蓋最終權重
    final = (
        args.split == "test" and not args.fake
        and args.window == 24 and args.features == "all" and args.seed == SEED
    )
    out_dir = Path("models/mlp") if final else Path(f"results/checkpoints/mlp_w{args.window}")
    model.save(
        out_dir,
        metadata={
            "features": args.features,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "seed": args.seed,
        },
    )
    print(f"model saved to {out_dir}")
    plot_loss(history, Path("results/figures/mlp_loss.png") if final else out_dir / "loss.png")

    x_eval, y_eval = (x_val, y_val) if args.split == "val" else (x_test, y_test)
    metrics = evaluate(to_ugm3(y_eval), to_ugm3(model.predict(x_eval)))
    if not args.fake:
        log_result(
            metrics,
            model="mlp",
            window=args.window,
            features=args.features,
            note=(
                f"seed={args.seed};layers={args.layers};hidden={args.hidden};"
                f"dropout={args.dropout};residual={not args.no_residual};"
                f"lr={args.lr};batch={args.batch_size};split={args.split}"
            ),
        )
    print(format_metrics(metrics))


if __name__ == "__main__":
    main()

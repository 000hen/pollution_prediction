"""Train the LSTM model and evaluate it on the test set (Issue #13).

Usage:
    uv run python -m src.train_lstm                # 訓練並在 test 集評估
    uv run python -m src.train_lstm --split val    # 調參用 (#14)：只看 val，不碰 test
    uv run python -m src.train_lstm --fake         # 用假資料測試流程（不寫入 results.csv）
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import inverse_transform_pm25, load_dataset
from src.evaluate import evaluate, evaluate_and_log, format_metrics
from src.models.lstm import LSTMModel

SEED = 42


def fake_dataset(window: int, num_features: int = 11, n: int = 2000):
    """產生假資料（已正規化）：y 是最後一小時 PM2.5（第 0 欄）加上雜訊。"""
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(n, window, num_features)).astype(np.float32)
    y = np.repeat(x[:, -1, :1], 6, axis=1) + 0.1 * rng.normal(size=(n, 6))
    y = y.astype(np.float32)
    a, b = int(n * 0.7), int(n * 0.85)  # 依時間順序 70 / 15 / 15
    return x[:a], y[:a], x[a:b], y[a:b], x[b:], y[b:]


def load_data(window: int, features: str, fake: bool):
    """回傳正規化後的 (X_train, y_train, X_val, y_val, X_test, y_test)，
    以及把 PM2.5 轉回 μg/m³ 的函式。
    """
    if fake:
        return fake_dataset(window), lambda y: y * 10.0 + 30.0
    return load_dataset(window, features), inverse_transform_pm25


def train(model, x_train, y_train, x_val, y_val, args, device):
    """MSE + Adam，用 val loss 做 early stopping，回傳最佳模型與 loss 紀錄。"""
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=False,  # 批次依時間順序，與 GRU 的比較條件一致（#14、#17）
    )
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    history = {"train": [], "val": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        train_loss = total / len(loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val_t), y_val_t).item()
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

    model.load_state_dict(best_state)
    return model, history


def plot_loss(history, path: Path) -> None:
    try:
        import matplotlib  # 不是專案必要依賴，沒裝就跳過畫圖

        matplotlib.use("Agg")  # 只存檔、不開視窗，避免 Windows 上 Tk 初始化失敗
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib 未安裝，略過 loss 曲線（可用 uv pip install matplotlib 安裝）")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(history["train"], label="train")
    plt.plot(history["val"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.title("LSTM loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train LSTM for PM2.5 forecasting")
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--features", default="all")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--no-residual", action="store_true", help="關閉殘差預測（#14 比較用）")
    parser.add_argument("--split", choices=("val", "test"), default="test", help="評估用的資料")
    parser.add_argument("--fake", action="store_true", help="用假資料測試流程")
    args = parser.parse_args(argv)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    (x_train, y_train, x_val, y_val, x_test, y_test), to_ugm3 = load_data(
        args.window, args.features, args.fake
    )
    model = LSTMModel(
        window=args.window,
        num_features=x_train.shape[2],
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
        residual=not args.no_residual,
    ).to(device)
    model, history = train(model, x_train, y_train, x_val, y_val, args, device)

    # 只有正式評估 test 時才寫進 models/；調參與假資料放 results/checkpoints/（不進 git）
    final = args.split == "test" and not args.fake
    out_dir = Path("models/lstm") if final else Path("results/checkpoints/lstm")
    fig_path = Path("results/figures/lstm_loss.png") if final else out_dir / "loss.png"
    model.save(out_dir, metadata={"lr": args.lr, "batch_size": args.batch_size, "seed": SEED})
    plot_loss(history, fig_path)

    # 反正規化回 μg/m³ 再算指標（AGENTS.md 實驗約定）
    x_eval, y_eval = (x_val, y_val) if args.split == "val" else (x_test, y_test)
    y_true, y_pred = to_ugm3(y_eval), to_ugm3(model.predict(x_eval))
    if args.fake:
        metrics = evaluate(y_true, y_pred)
    else:
        note = (
            f"seed={SEED};layers={args.layers};hidden={args.hidden};"
            f"dropout={args.dropout};residual={not args.no_residual};"
            f"lr={args.lr};batch={args.batch_size};split={args.split}"
        )
        metrics = evaluate_and_log(
            y_true, y_pred, model="lstm", window=args.window,
            features=args.features, note=note,
        )
    print(format_metrics(metrics))
    print(f"model saved to {out_dir}, loss curve saved to {fig_path}")


if __name__ == "__main__":
    main()

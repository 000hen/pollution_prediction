"""Check whether the final LSTM underestimates high PM2.5 on the test set.

Usage:
    uv run python -m src.high_pm25_lstm

泛化檢查：最終 LSTM（models/lstm，W=24）在 test 集高濃度時段是否系統性低估。
濃度分級的門檻只用 train 的目標值計算，並以 persistence（最後一小時的 PM2.5）作對照。
只讀取已訓練的模型，不重新訓練、不調參、不寫入 results.csv。
輸出 results/figures/lstm_high_pm25.png 與 lstm_high_pm25.md。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.compare_mlp import OUT_DIR

matplotlib.use("Agg")

PERCENTILES = (50, 90, 99)
SHOW_HORIZONS = (1, 6)


def level_edges(train_target: np.ndarray) -> np.ndarray:
    """由 train 目標值算出分級門檻（P50、P90、P99），不看 test。"""
    return np.percentile(train_target, PERCENTILES)


def level_labels() -> list[str]:
    p = [f"P{q}" for q in PERCENTILES]
    return [f"< {p[0]}"] + [f"{a}–{b}" for a, b in zip(p, p[1:])] + [f"≥ {p[-1]}"]


def bias_by_level(
    y_true: np.ndarray, y_pred: np.ndarray, y_persist: np.ndarray, edges: np.ndarray, horizon: int
) -> pd.DataFrame:
    """依實際值分級，回傳每級的樣本數、平均實際值、LSTM 與 persistence 的平均偏差與 RMSE。

    偏差 = 預測 − 實際，負值代表低估。``horizon`` 從 1 起算。
    """
    k = horizon - 1
    true, pred, persist = y_true[:, k], y_pred[:, k], y_persist[:, k]
    level = np.digitize(true, edges)  # 0..len(edges)
    rows = []
    for i, label in enumerate(level_labels()):
        m = level == i
        n = int(m.sum())
        if n == 0:
            rows.append({"level": label, "n": 0})
            continue
        err, err_p = pred[m] - true[m], persist[m] - true[m]
        rows.append({
            "level": label,
            "n": n,
            "actual": float(true[m].mean()),
            "bias_lstm": float(err.mean()),
            "bias_persist": float(err_p.mean()),
            "rmse_lstm": float(np.sqrt((err ** 2).mean())),
            "rmse_persist": float(np.sqrt((err_p ** 2).mean())),
        })
    return pd.DataFrame(rows).set_index("level")


def to_markdown(tables: dict[int, pd.DataFrame], edges: np.ndarray, beyond: dict) -> str:
    lines = [
        "# LSTM 在高 PM2.5 時段的表現（test 集）",
        "",
        "最終 LSTM（W=24、種子 42）。分級門檻由 train 目標值計算："
        + "、".join(f"P{q} = {e:.1f}" for q, e in zip(PERCENTILES, edges))
        + " μg/m³。偏差 = 預測 − 實際，負值代表低估。",
    ]
    for h, t in tables.items():
        lines += [
            "",
            f"## {h} 小時後",
            "",
            "| 實際值分級 | 樣本數 | 平均實際值 | LSTM 偏差 | Persistence 偏差 | LSTM RMSE | Persistence RMSE |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, r in t.iterrows():
            if r["n"] == 0:
                lines.append(f"| {label} | 0 | – | – | – | – | – |")
                continue
            lines.append(
                f"| {label} | {int(r['n'])} | {r['actual']:.1f} | {r['bias_lstm']:+.2f} | "
                f"{r['bias_persist']:+.2f} | {r['rmse_lstm']:.2f} | {r['rmse_persist']:.2f} |"
            )
    lines += [
        "",
        f"test 目標值超過 train 最大值（{beyond['train_max']:.1f} μg/m³）的樣本："
        f"{beyond['n']} 個（以 1 小時後計）。",
    ]
    return "\n".join(lines) + "\n"


def plot(y_true: np.ndarray, y_pred: np.ndarray, edges: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(SHOW_HORIZONS), figsize=(10, 4.5))
    hi = float(max(y_true.max(), y_pred.max())) * 1.05
    for ax, h in zip(axes, SHOW_HORIZONS):
        ax.scatter(y_true[:, h - 1], y_pred[:, h - 1], s=4, alpha=0.3)
        ax.plot([0, hi], [0, hi], color="black", lw=1, label="y = x")
        ax.axvline(edges[1], color="tab:red", ls="--", lw=1, label=f"train P90 = {edges[1]:.1f}")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        ax.set_title(f"{h}h ahead")
        ax.set_xlabel("actual PM2.5 (μg/m³)")
        ax.set_ylabel("LSTM prediction (μg/m³)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
    fig.suptitle("LSTM on the test set: actual vs predicted")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from src.dataset import inverse_transform_pm25, load_dataset
    from src.evaluate import evaluate
    from src.models.lstm import LSTMModel

    model = LSTMModel.load("models/lstm")
    x_train, y_train, _, _, x_test, y_test = load_dataset(
        model.get_config()["window"], "all", save_fitted_scaler=False
    )
    y_true = inverse_transform_pm25(y_test)
    y_pred = inverse_transform_pm25(model.predict(x_test))
    # persistence：最後一小時的 PM2.5（X 第 0 欄）重複 6 次
    y_persist = np.repeat(inverse_transform_pm25(x_test[:, -1, :1]), 6, axis=1)
    train_target = inverse_transform_pm25(y_train)

    # 確認載入的就是正式評估的模型（test 平均 RMSE 3.982）
    print(f"test avg RMSE = {evaluate(y_true, y_pred)['avg']['rmse']:.4f}")

    edges = level_edges(train_target)
    tables = {h: bias_by_level(y_true, y_pred, y_persist, edges, h) for h in SHOW_HORIZONS}
    train_max = float(train_target.max())
    beyond = {"train_max": train_max, "n": int((y_true[:, 0] > train_max).sum())}

    text = to_markdown(tables, edges, beyond)
    (OUT_DIR / "lstm_high_pm25.md").write_text(text, encoding="utf-8")
    plot(y_true, y_pred, edges, OUT_DIR / "lstm_high_pm25.png")
    print(text)


if __name__ == "__main__":
    main()

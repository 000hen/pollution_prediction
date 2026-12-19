"""Tune LSTM hyperparameters on the validation set only (Issue #14).

Usage:
    uv run python -m src.tune_lstm

搜尋條件與 GRU (#16) 相同，方便 #17 比較。第一階段固定 lr=0.001、batch=64 比較架構，
第二階段用最佳架構比較 lr 與 batch size。每組寫一筆到 results/results.csv（split=val），
已跑過的設定會跳過，中斷後可以直接重跑。全程不評估 test。
"""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

from src import train_lstm
from src.evaluate import DEFAULT_RESULTS_PATH

LAYERS = (1, 2)
HIDDEN = (32, 64, 128)
DROPOUT = (0.0, 0.2)  # 只作用在層與層之間，1 層時固定為 0
LRS = (1e-3, 3e-4)
BATCH_SIZES = (64, 128)
MAX_EPOCHS = 15
PATIENCE = 5


def logged_scores(path: Path = DEFAULT_RESULTS_PATH) -> dict[str, float]:
    """讀取已記錄的 LSTM val 結果，回傳 ``{note: 平均 RMSE}``。"""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {
            row["note"]: float(row["rmse"])
            for row in csv.DictReader(f)
            if row["model"] == "lstm"
            and row["window"] == "24"
            and row["features"] == "all"
            and row["horizon"] == "avg"
            and row["note"].endswith("split=val")
        }


def run(config: dict) -> float:
    """訓練一組設定並回傳 val 平均 RMSE；已有紀錄就直接沿用。"""
    note = (
        f"seed={train_lstm.SEED};layers={config['layers']};hidden={config['hidden']};"
        f"dropout={config['dropout']};residual=True;"
        f"lr={config['lr']};batch={config['batch-size']};split=val"
    )
    if note not in logged_scores():
        argv = ["--split", "val", "--epochs", str(MAX_EPOCHS), "--patience", str(PATIENCE)]
        for name, value in config.items():
            argv += [f"--{name}", str(value)]
        train_lstm.main(argv)
    score = logged_scores()[note]
    print(f"{config} val RMSE={score:.4f}", flush=True)
    return score


def main() -> dict:
    architectures = [
        {"layers": layers, "hidden": hidden, "dropout": dropout}
        for layers, hidden in product(LAYERS, HIDDEN)
        for dropout in (DROPOUT if layers > 1 else (0.0,))
    ]
    optimizers = [{"lr": lr, "batch-size": size} for lr, size in product(LRS, BATCH_SIZES)]

    stage_one = [arch | optimizers[0] for arch in architectures]
    best_arch = min(stage_one, key=run)
    best = min([best_arch | opt for opt in optimizers], key=run)
    print(f"\n最佳設定：{best}")
    return best


if __name__ == "__main__":
    main()

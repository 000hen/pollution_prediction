"""Tune MLP hyperparameters on the validation set only (Issue #11).

Usage:
    uv run python -m src.tune_mlp

每組設定寫一筆到 results/results.csv（split=val），已經跑過的設定會自動跳過，
所以中斷後可以直接重跑。第一階段用種子 42 跑完整網格，第二階段把前幾名再用
種子 43、44 各跑一次，以三個種子的平均 RMSE 選出最佳設定。全程不評估 test。
"""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

from src import train_mlp
from src.evaluate import DEFAULT_RESULTS_PATH

GRID = {
    "layers": (1, 2, 3),
    "hidden": (32, 64, 128),
    "lr": (1e-3, 3e-4, 1e-4),
    "dropout": (0.0, 0.2, 0.4),
}
TOP_K = 5
SEEDS = (42, 43, 44)
MAX_EPOCHS = 300  # 低學習率需要較多輪，實際輪數由 early stopping 決定


def logged_scores(path: Path = DEFAULT_RESULTS_PATH) -> dict[str, float]:
    """讀取已記錄的 MLP val 結果，回傳 ``{note: 平均 RMSE}``。"""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        return {
            row["note"]: float(row["rmse"])
            for row in csv.DictReader(f)
            if row["model"] == "mlp"
            and row["window"] == "24"
            and row["features"] == "all"
            and row["horizon"] == "avg"
            and row["note"].endswith("split=val")
        }


def run(config: dict, seed: int) -> float:
    """訓練一組設定並回傳 val 平均 RMSE；已有紀錄就直接沿用。"""
    note = (
        f"seed={seed};layers={config['layers']};hidden={config['hidden']};"
        f"dropout={config['dropout']};residual=True;lr={config['lr']};batch=64;split=val"
    )
    if note not in logged_scores():
        argv = ["--split", "val", "--seed", str(seed), "--epochs", str(MAX_EPOCHS)]
        for name, value in config.items():
            argv += [f"--{name}", str(value)]
        train_mlp.main(argv)
    return logged_scores()[note]


def main() -> None:
    configs = [dict(zip(GRID, values)) for values in product(*GRID.values())]
    scores = []
    for i, config in enumerate(configs, 1):
        scores.append((run(config, SEEDS[0]), config))
        print(f"[{i}/{len(configs)}] {config} val RMSE={scores[-1][0]:.4f}", flush=True)

    top = sorted(scores, key=lambda item: item[0])[:TOP_K]
    print(f"\n前 {TOP_K} 名以種子 {SEEDS} 複驗：")
    final = []
    for _, config in top:
        values = [run(config, seed) for seed in SEEDS]
        final.append((sum(values) / len(values), values, config))
    final.sort(key=lambda item: item[0])
    for mean, values, config in final:
        print(f"mean={mean:.4f} {values} {config}")
    print(f"\n最佳設定：{final[0][2]}")


if __name__ == "__main__":
    main()

"""Evaluate the training-free baselines and log the results (Issue #9).

Usage:
    uv run python -m src.run_baseline            # 使用 #6 的真實資料
    uv run python -m src.run_baseline --fake     # 用假資料測試流程（不寫入 results.csv）
"""

from __future__ import annotations

import argparse

import numpy as np

from src.evaluate import evaluate, format_metrics, log_result
from src.models.baseline import MovingAverageForecaster, PersistenceForecaster

SEED = 42
WINDOW = 24  # 所有 baseline 用同一個視窗，確保評估的樣本與 W=24 的模型相同
MOVING_AVG_HOURS = (3, 6, 24)
FEATURES = "pm25_only"


def fake_splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """產生隨機漫步的假 PM2.5 序列，切成視窗，只用來測試流程。"""
    rng = np.random.default_rng(SEED)
    splits = {}
    for split in ("val", "test"):
        series = np.abs(20 + np.cumsum(rng.normal(size=500)))
        windows = np.lib.stride_tricks.sliding_window_view(series, WINDOW + 6)
        splits[split] = (windows[:, :WINDOW, None], windows[:, WINDOW:])
    return splits


def load_splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """從 #6 讀取未正規化（μg/m³）的 val / test，baseline 不需要 train。"""
    from src.dataset import load_dataset

    _, _, x_val, y_val, x_test, y_test = load_dataset(WINDOW, FEATURES, scale=False)
    return {"val": (x_val, y_val), "test": (x_test, y_test)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate PM2.5 baselines")
    parser.add_argument("--fake", action="store_true", help="用假資料測試流程")
    args = parser.parse_args(argv)

    splits = fake_splits() if args.fake else load_splits()
    models = [PersistenceForecaster()]
    models += [MovingAverageForecaster(n) for n in MOVING_AVG_HOURS]

    # val 用來選最佳的 N，test 用來和其他模型比較
    for split, (x, y) in splits.items():
        for model in models:
            metrics = evaluate(y, model.predict(x))
            print(f"\n{model.name} n={model.n} [{split}]")
            print(format_metrics(metrics))
            if not args.fake:
                log_result(
                    metrics,
                    model=model.name,
                    window=WINDOW,
                    features=FEATURES,
                    note=f"n={model.n};split={split}",
                )


if __name__ == "__main__":
    main()

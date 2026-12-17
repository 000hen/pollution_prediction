"""Training-free baselines for PM2.5 forecasting (Issue #9).

Both models only read the PM2.5 column of ``x`` and repeat a single value over
all horizons, so predictions are in the same unit as the input.
"""

from __future__ import annotations

import numpy as np

from src.models.base import BaseForecaster


class MovingAverageForecaster(BaseForecaster):
    """未來每個小時都預測成過去 ``n`` 小時 PM2.5 的平均。"""

    name = "moving_avg"

    def __init__(self, n: int, target_index: int = 0) -> None:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        self.n = n
        self.target_index = target_index  # PM2.5 在特徵中的欄位，約定為第 0 欄

    def predict(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D input [N, W, F], got shape {arr.shape}")
        if arr.shape[1] < self.n:
            raise ValueError(f"Window {arr.shape[1]} is shorter than n={self.n}")
        mean = arr[:, -self.n :, self.target_index].mean(axis=1, keepdims=True)
        return np.repeat(mean, self.horizon, axis=1).astype(np.float32)


class PersistenceForecaster(MovingAverageForecaster):
    """未來每個小時都預測成「現在這小時」的值，等同 ``n=1`` 的移動平均。"""

    name = "persistence"

    def __init__(self, target_index: int = 0) -> None:
        super().__init__(n=1, target_index=target_index)

"""MLP model for PM2.5 forecasting (Issue #10)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.models.base import NUM_HORIZONS, BaseTorchModel


class MLPModel(BaseTorchModel):
    """把 ``[W, F]`` 攤平 -> ``layers`` 層隱藏層 (ReLU) -> 輸出 6 個 horizon。

    residual=True 時預測「相對最後一小時 PM2.5 的變化量」，與 LSTM (#13) 的設定相同，
    讓兩個模型能公平比較。需要 x 的第 0 欄是 PM2.5，且 y 與它用同一組 mean / std 正規化。
    """

    name = "mlp"

    def __init__(
        self,
        window: int,
        num_features: int,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.0,
        residual: bool = True,
        horizon: int = NUM_HORIZONS,
    ) -> None:
        super().__init__(window=window, num_features=num_features, horizon=horizon)
        if layers < 1:
            raise ValueError(f"layers must be >= 1, got {layers}")
        self.hidden = hidden
        self.layers = layers
        self.dropout = dropout
        self.residual = residual

        blocks: list[nn.Module] = [nn.Flatten()]
        size = window * num_features
        for _ in range(layers):
            blocks += [nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden
        blocks.append(nn.Linear(size, horizon))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)  # [B, horizon]
        if self.residual:
            y = y + x[:, -1, :1]  # 加回最後一小時的 PM2.5
        return y

    def get_config(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "num_features": self.num_features,
            "hidden": self.hidden,
            "layers": self.layers,
            "dropout": self.dropout,
            "residual": self.residual,
            "horizon": self.horizon,
        }

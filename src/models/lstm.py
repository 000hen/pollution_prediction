"""LSTM model for PM2.5 forecasting (Issue #13)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.models.base import NUM_HORIZONS, BaseTorchModel


class LSTMModel(BaseTorchModel):
    """LSTM -> 取最後一個時間步的 hidden state -> 全連接層輸出 6 個 horizon。"""

    name = "lstm"

    def __init__(
        self,
        window: int,
        num_features: int,
        hidden: int = 64,
        layers: int = 1,
        dropout: float = 0.0,
        horizon: int = NUM_HORIZONS,
    ) -> None:
        super().__init__(window=window, num_features=num_features, horizon=horizon)
        self.hidden = hidden
        self.layers = layers
        self.dropout = dropout
        # PyTorch 的 LSTM dropout 只作用在層與層之間，1 層時要設 0
        self.lstm = nn.LSTM(
            num_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)  # [B, W, hidden]
        return self.fc(out[:, -1])  # [B, horizon]

    def get_config(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "num_features": self.num_features,
            "hidden": self.hidden,
            "layers": self.layers,
            "dropout": self.dropout,
            "horizon": self.horizon,
        }

"""GRU model for direct six-hour PM2.5 forecasting (Issue #16)."""

from typing import Any

import torch
from torch import nn

from src.models.base import NUM_HORIZONS, BaseTorchModel


class GRUModel(BaseTorchModel):
    """Forecast from the last hidden state, optionally relative to the latest PM2.5.

    Residual forecasts require PM2.5 in the first input column, standardized
    with the same mean and scale as the targets.
    """

    name = "gru"

    def __init__(
        self,
        window: int,
        num_features: int,
        hidden: int = 64,
        layers: int = 1,
        dropout: float = 0.0,
        residual: bool = True,
        horizon: int = NUM_HORIZONS,
    ) -> None:
        super().__init__(window=window, num_features=num_features, horizon=horizon)
        self.hidden = hidden
        self.layers = layers
        self.dropout = dropout
        self.residual = residual
        self.gru = nn.GRU(
            num_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        forecast = self.fc(out[:, -1])
        if self.residual:
            forecast = forecast + x[:, -1, :1]
        return forecast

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

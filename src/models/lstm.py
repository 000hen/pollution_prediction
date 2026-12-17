"""LSTM model for PM2.5 forecasting (Issue #13)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.models.base import NUM_HORIZONS, BaseTorchModel


class LSTMModel(BaseTorchModel):
    """LSTM -> 取最後一個時間步的 hidden state -> 全連接層輸出 6 個 horizon。

    residual=True 時改成預測「相對最後一小時 PM2.5 的變化量」：
    輸出 = x[:, -1, 0] + fc(...)。需要 x 的第 0 欄是 PM2.5，且 y 與它用同一組
    mean / std 正規化。這讓模型遇到超出訓練範圍的濃度時不會被 LSTM 的
    tanh 飽和限制住（模擬資料上極端值的低估從約 20 降到約 1 μg/m³）。
    """

    name = "lstm"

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
        y = self.fc(out[:, -1])  # [B, horizon]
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

"""Unified model I/O interfaces for Baseline and PyTorch models.

All forecasting models in this project follow the same I/O contract:
- Input ``x``: shape ``[N, W, F]`` (``float32``), where ``N`` is sample count,
  ``W`` is lookback window length, and ``F`` is number of features.
- Output ``y_pred``: shape ``[N, 6]`` (``float32``), predicting future 1..6h PM2.5.

PyTorch models (MLP, LSTM, GRU) inherit :class:`BaseTorchModel`, which provides
standardized ``predict``, ``count_parameters``, ``save`` (``weights.pt`` +
``config.json``), and ``load`` aligned with Hugging Face storage (Issue #23).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
from torch import nn

NUM_HORIZONS = 6
WEIGHTS_FILENAME = "weights.pt"
CONFIG_FILENAME = "config.json"


class BaseForecaster(ABC):
    """Common inference interface shared by Baseline, MLP, LSTM, and GRU."""

    name: str = "base"
    horizon: int = NUM_HORIZONS

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict future ``horizon`` PM2.5 values for input ``x`` of shape ``[N, W, F]``."""


class BaseTorchModel(nn.Module, BaseForecaster):
    """Base class for PyTorch forecasting models (MLP, LSTM, GRU).

    Subclasses only need to define ``name``, ``__init__``, ``forward``, and
    ``get_config`` (returning the keyword arguments needed to reconstruct the
    model via ``cls(**params)``).
    """

    def __init__(
        self,
        window: int,
        num_features: int,
        horizon: int = NUM_HORIZONS,
    ) -> None:
        super().__init__()
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if num_features < 1:
            raise ValueError(f"num_features must be >= 1, got {num_features}")
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.window = window
        self.num_features = num_features
        self.horizon = horizon

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: ``[B, W, F] -> [B, horizon]``."""

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable ``__init__`` kwargs to reconstruct this model."""

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _infer_device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def predict(
        self,
        x: np.ndarray,
        batch_size: int = 256,
        device: str | torch.device | None = None,
    ) -> np.ndarray:
        """Run batched inference in eval mode and return ``[N, horizon]`` float32 array."""
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(
                f"Expected 3D input [N, W, F], got shape {arr.shape}"
            )
        if arr.shape[0] < 1:
            raise ValueError(f"Input must contain at least 1 sample, got {arr.shape}")
        if arr.shape[1] != self.window or arr.shape[2] != self.num_features:
            raise ValueError(
                f"Expected input feature shape (*, {self.window}, {self.num_features}), "
                f"got {arr.shape}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        original_device = self._infer_device()
        target_device = (
            torch.device(device) if device is not None else original_device
        )
        moved_device = target_device != original_device
        was_training = self.training
        self.eval()
        if moved_device:
            self.to(target_device)
        outputs: list[np.ndarray] = []
        try:
            with torch.no_grad():
                for start in range(0, arr.shape[0], batch_size):
                    batch = torch.from_numpy(arr[start : start + batch_size]).to(
                        target_device
                    )
                    preds = self(batch).detach().cpu().numpy()
                    outputs.append(preds)
        finally:
            if moved_device:
                self.to(original_device)
            if was_training:
                self.train()

        result = np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
        if result.shape != (arr.shape[0], self.horizon):
            raise ValueError(
                f"Model forward() returned shape {result.shape}, "
                f"expected ({arr.shape[0]}, {self.horizon})"
            )
        return result

    def save(
        self,
        save_dir: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save ``weights.pt`` and ``config.json`` to ``save_dir``."""
        target = Path(save_dir)
        target.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {
            "model": self.name,
            "params": self.get_config(),
        }
        if metadata:
            payload["metadata"] = metadata

        (target / CONFIG_FILENAME).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        torch.save(self.state_dict(), target / WEIGHTS_FILENAME)
        return target

    @classmethod
    def load(
        cls,
        save_dir: str | Path,
        device: str | torch.device = "cpu",
    ) -> Self:
        """Load a model from ``save_dir`` containing ``config.json`` and ``weights.pt``."""
        source = Path(save_dir)
        config_path = source / CONFIG_FILENAME
        weights_path = source / WEIGHTS_FILENAME

        payload = json.loads(config_path.read_text(encoding="utf-8"))
        model = cls(**payload["params"])
        state_dict = torch.load(
            weights_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model

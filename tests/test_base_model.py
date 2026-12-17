"""Unit tests for src/models/base.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from src.models.base import (
    CONFIG_FILENAME,
    WEIGHTS_FILENAME,
    BaseForecaster,
    BaseTorchModel,
)


class _DummyLinearModel(BaseTorchModel):
    name = "dummy"

    def __init__(
        self,
        window: int,
        num_features: int,
        hidden: int = 8,
        horizon: int = 6,
    ) -> None:
        super().__init__(window=window, num_features=num_features, horizon=horizon)
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(window * num_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.size(0), -1))

    def get_config(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "num_features": self.num_features,
            "hidden": self.hidden,
            "horizon": self.horizon,
        }


def test_base_torch_model_predict_save_load_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = _DummyLinearModel(window=24, num_features=11, hidden=16)
    assert isinstance(model, BaseForecaster)
    assert model.count_parameters() == (24 * 11 * 16 + 16) + (16 * 6 + 6)

    x = np.random.default_rng(42).normal(size=(10, 24, 11)).astype(np.float32)
    model.train()
    preds_before = model.predict(x, batch_size=4)
    assert model.training is True
    assert preds_before.shape == (10, 6)
    assert preds_before.dtype == np.float32

    save_dir = tmp_path / "models" / "dummy"
    model.save(save_dir, metadata={"features": "all", "seed": 42})
    assert (save_dir / WEIGHTS_FILENAME).is_file()
    assert (save_dir / CONFIG_FILENAME).is_file()

    cfg = json.loads((save_dir / CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert cfg["model"] == "dummy"
    assert cfg["params"] == {
        "window": 24,
        "num_features": 11,
        "hidden": 16,
        "horizon": 6,
    }
    assert cfg["metadata"] == {"features": "all", "seed": 42}

    loaded = _DummyLinearModel.load(save_dir)
    assert loaded.training is False
    preds_after = loaded.predict(x, batch_size=4)
    np.testing.assert_allclose(preds_before, preds_after, rtol=1e-6, atol=1e-6)


def test_base_torch_model_predict_validates_input_shape() -> None:
    model = _DummyLinearModel(window=6, num_features=11)
    with pytest.raises(ValueError, match="3D input"):
        model.predict(np.zeros((5, 66), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected input feature shape"):
        model.predict(np.zeros((5, 12, 11), dtype=np.float32))
    with pytest.raises(ValueError, match="at least 1 sample"):
        model.predict(np.zeros((0, 6, 11), dtype=np.float32))

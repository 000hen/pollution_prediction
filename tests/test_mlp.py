"""Unit tests for the MLP model (Issue #10)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.mlp import MLPModel


def test_output_shape_and_parameter_count() -> None:
    model = MLPModel(window=24, num_features=11)
    assert model(torch.randn(5, 24, 11)).shape == (5, 6)
    # 手算：(24*11*64 + 64) + (64*64 + 64) + (64*6 + 6)
    assert model.count_parameters() == 16960 + 4160 + 390


def test_invalid_layers_raise() -> None:
    with pytest.raises(ValueError, match="layers"):
        MLPModel(window=6, num_features=2, layers=0)


def test_residual_adds_last_pm25() -> None:
    model = MLPModel(window=6, num_features=2, residual=True)
    torch.nn.init.zeros_(model.net[-1].weight)
    torch.nn.init.zeros_(model.net[-1].bias)
    x = torch.randn(3, 6, 2)
    # 網路輸出為 0 時，預測值就等於最後一小時的 PM2.5（第 0 欄）
    assert torch.allclose(model(x), x[:, -1, :1].expand(3, 6))


def test_save_and_load(tmp_path: Path) -> None:
    model = MLPModel(window=12, num_features=3, hidden=16, layers=3, dropout=0.1, residual=False)
    x = np.random.default_rng(0).normal(size=(4, 12, 3)).astype(np.float32)
    model.save(tmp_path)
    loaded = MLPModel.load(tmp_path)
    assert loaded.get_config() == model.get_config()
    np.testing.assert_allclose(loaded.predict(x), model.predict(x), rtol=1e-5)

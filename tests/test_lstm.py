"""Unit tests for src/models/lstm.py."""

from __future__ import annotations

import numpy as np
import torch

from src.models.lstm import LSTMModel


def test_output_shape():
    model = LSTMModel(window=24, num_features=11)
    x = torch.randn(5, 24, 11)
    assert model(x).shape == (5, 6)


def test_save_and_load(tmp_path):
    model = LSTMModel(window=12, num_features=3, hidden=16, layers=2, dropout=0.1)
    x = np.random.default_rng(0).normal(size=(4, 12, 3)).astype(np.float32)

    model.save(tmp_path)
    loaded = LSTMModel.load(tmp_path)

    assert loaded.get_config() == model.get_config()
    np.testing.assert_allclose(loaded.predict(x), model.predict(x), rtol=1e-5)


def test_residual_adds_last_pm25():
    model = LSTMModel(window=6, num_features=2, residual=True)
    torch.nn.init.zeros_(model.fc.weight)
    torch.nn.init.zeros_(model.fc.bias)
    x = torch.randn(3, 6, 2)
    # fc 輸出為 0 時，預測值就等於最後一小時的 PM2.5（第 0 欄）
    assert torch.allclose(model(x), x[:, -1, :1].expand(3, 6))

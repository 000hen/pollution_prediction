"""Unit tests for the MLP model and training script (Issue #10)."""

from __future__ import annotations

import csv
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import train_mlp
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


def test_early_stopping_restores_best_weights() -> None:
    torch.manual_seed(42)
    x_tr, y_tr, x_va, y_va, _, _ = train_mlp.fake_dataset(window=6, n=300)
    model = MLPModel(window=6, num_features=11, hidden=128)
    args = Namespace(lr=1e-2, batch_size=32, epochs=200, patience=3)
    model, history = train_mlp.train(model, x_tr, y_tr, x_va, y_va, args, "cpu")

    best = min(history["val"])
    assert len(history["val"]) == history["val"].index(best) + 1 + args.patience
    val_mse = float(np.mean((model.predict(x_va) - y_va) ** 2))
    assert val_mse == pytest.approx(best, rel=1e-4)


def test_training_batches_keep_time_order() -> None:
    seen = []

    class Recorder(MLPModel):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.training:
                seen.append(x[:, 0, 0].detach().clone())
            return super().forward(x)

    x_tr, y_tr, x_va, y_va, _, _ = train_mlp.fake_dataset(window=6, n=100)
    x_tr[:, 0, 0] = np.arange(len(x_tr))  # 用樣本編號標記時間順序
    args = Namespace(lr=1e-3, batch_size=16, epochs=2, patience=5)
    train_mlp.train(Recorder(window=6, num_features=11), x_tr, y_tr, x_va, y_va, args, "cpu")
    order = torch.arange(len(x_tr), dtype=torch.float32)
    assert torch.equal(torch.cat(seen), torch.cat([order, order]))


@pytest.mark.parametrize("split", ["val", "test"])
def test_real_run_logs_in_ugm3(
    split: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = train_mlp.fake_dataset(window=24, n=200)
    fake_module = SimpleNamespace(
        load_dataset=lambda window, features: data,
        inverse_transform_pm25=lambda y: y * 10.0 + 30.0,
    )
    monkeypatch.setitem(sys.modules, "src.dataset", fake_module)
    monkeypatch.chdir(tmp_path)
    train_mlp.main(["--epochs", "2", "--split", split])

    # 調參（val）不可覆蓋正式模型
    assert (tmp_path / "models" / "mlp" / "weights.pt").exists() == (split == "test")
    with (tmp_path / "results" / "results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7
    assert all(r["model"] == "mlp" and r["note"].endswith(f"split={split}") for r in rows)

    saved = tmp_path / ("models/mlp" if split == "test" else "results/checkpoints/mlp_w24")
    x, y = (data[2], data[3]) if split == "val" else (data[4], data[5])
    mae_ugm3 = 10.0 * np.abs(MLPModel.load(saved).predict(x) - y).mean()
    assert float(rows[-1]["mae"]) == pytest.approx(mae_ugm3, abs=1e-3)


def test_fake_run_does_not_write_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    train_mlp.main(["--fake", "--epochs", "1"])
    assert not (tmp_path / "results" / "results.csv").exists()
    assert not (tmp_path / "models").exists()


def test_window_test_run_does_not_overwrite_final_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        train_mlp,
        "load_data",
        lambda window, features, fake: (train_mlp.fake_dataset(window, n=200), lambda y: y),
    )
    monkeypatch.chdir(tmp_path)
    train_mlp.main(["--window", "6", "--split", "test", "--epochs", "1"])
    assert not (tmp_path / "models").exists()
    assert (tmp_path / "results" / "checkpoints" / "mlp_w6" / "weights.pt").exists()

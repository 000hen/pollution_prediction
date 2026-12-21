"""Unit tests for src/models/lstm.py."""

from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.dataset import FEATURE_SETS
from src.models.lstm import LSTMModel
from src.train_lstm import main, train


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


@pytest.mark.parametrize(
    ("window", "split", "final"),
    [(24, "val", False), (24, "test", True), (6, "test", False)],
)
def test_train_on_dataset_logs_selected_split(tmp_path, monkeypatch, window, split, final):
    """用合成的清洗後資料走完真實資料路徑；只有最終設定的 test 會寫進 models/lstm。

    調參（val）與視窗比較（#8，W≠24）都不可覆蓋正式模型。
    """
    monkeypatch.chdir(tmp_path)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    values = np.random.default_rng(42).uniform(1, 30, size=(400, 11))
    data = pd.DataFrame(values, columns=FEATURE_SETS["all"])
    data.insert(0, "time", pd.date_range("2023-01-01", periods=len(data), freq="h"))
    data.to_csv(processed / "板橋_clean.csv", index=False)

    main(["--window", str(window), "--hidden", "4", "--epochs", "1", "--split", split])

    with (tmp_path / "results" / "results.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 7
    assert all(row["window"] == str(window) for row in rows)
    assert all(row["note"].endswith(f"split={split}") for row in rows)
    # 均勻分布 1–30 的誤差約數個 μg/m³；若沒反正規化，RMSE 會在 1 附近
    assert float(rows[-1]["rmse"]) > 4
    assert (tmp_path / "models" / "lstm").exists() == final
    figure = (
        "results/figures/lstm_loss.png" if final
        else f"results/checkpoints/lstm_w{window}/loss.png"
    )
    assert (tmp_path / figure).stat().st_size > 0


def test_training_batches_keep_time_order():
    """批次須依時間順序，才能與 GRU 同條件比較（#14、#17）。"""
    x = np.arange(10, dtype=np.float32).reshape(10, 1, 1)
    y = np.zeros((10, 6), dtype=np.float32)
    model = LSTMModel(window=1, num_features=1, hidden=2)
    seen = []
    model.register_forward_pre_hook(
        lambda m, inputs: seen.extend(inputs[0][:, 0, 0].tolist()) if m.training else None
    )
    args = SimpleNamespace(batch_size=3, lr=1e-3, epochs=1, patience=1)

    train(model, x, y, x, y, args, "cpu")

    assert seen == list(range(10))

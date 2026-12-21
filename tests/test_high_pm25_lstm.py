"""Unit tests for the LSTM high-PM2.5 check."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import high_pm25_lstm as hp


def test_edges_come_from_train_only() -> None:
    train = np.arange(1, 101, dtype=float)
    assert np.allclose(hp.level_edges(train), np.percentile(train, [50, 90, 99]))


def test_bias_by_level_groups_by_actual_value() -> None:
    edges = np.array([10.0, 20.0, 30.0])
    y_true = np.array([5.0, 15.0, 25.0, 25.0, 40.0])[:, None].repeat(6, axis=1)
    y_pred = y_true + np.array([1.0, 0.0, -2.0, -4.0, -10.0])[:, None]
    y_persist = y_true.copy()

    table = hp.bias_by_level(y_true, y_pred, y_persist, edges, horizon=6)

    assert list(table.index) == hp.level_labels()
    assert table["n"].tolist() == [1, 1, 2, 1]
    assert table.loc["P90–P99", "bias_lstm"] == -3.0
    assert np.isclose(table.loc["P90–P99", "rmse_lstm"], np.sqrt(10.0))
    assert table.loc["≥ P99", "bias_persist"] == 0.0


def test_markdown_and_plot(tmp_path: Path) -> None:
    edges = np.array([10.0, 20.0, 30.0])
    y_true = np.linspace(1, 40, 50)[:, None].repeat(6, axis=1)
    y_pred = y_true * 0.9
    tables = {h: hp.bias_by_level(y_true, y_pred, y_true, edges, h) for h in hp.SHOW_HORIZONS}

    text = hp.to_markdown(tables, edges, {"train_max": 50.0, "n": 0})
    assert "## 1 小時後" in text and "## 6 小時後" in text

    hp.plot(y_true, y_pred, edges, tmp_path / "plot.png")
    assert (tmp_path / "plot.png").stat().st_size > 0

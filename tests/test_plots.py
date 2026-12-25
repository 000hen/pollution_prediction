"""Unit tests for the comparison tables and figures (Issue #36)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src import config, plots
from src.evaluate import format_note, log_result


def log(path: Path, model: str, value: float, note: str, window: int = 24, features: str = "all") -> None:
    row = {"mae": value, "rmse": value, "r2": 1 - value}
    metrics = {"per_horizon": {h: row for h in range(1, 7)}, "avg": row}
    log_result(metrics, model=model, window=window, features=features, note=note, csv_path=path)


def test_baseline_is_chosen_on_val_and_duplicated_test_raises(tmp_path):
    path = tmp_path / "results.csv"
    log(path, "persistence", 0.6, "n=1;split=val", features="pm25_only")
    log(path, "persistence", 0.9, "n=1;split=test", features="pm25_only")
    log(path, "moving_avg", 0.7, "n=3;split=val", features="pm25_only")
    log(path, "moving_avg", 0.8, "n=3;split=test", features="pm25_only")
    log(path, "mlp", 0.5, "seed=42;split=test")
    log(path, "mlp", 0.1, "seed=42;experiment=ablation;split=test")

    df = plots.load((*plots.BASELINES, "mlp"), path)
    assert plots.best_baseline(df) == "Persistence"
    assert list(plots.test_table(df, "rmse").index) == ["Persistence", "Moving avg 3h", "MLP"]

    log(path, "mlp", 0.5, "seed=43;split=test")
    with pytest.raises(ValueError, match="重複"):
        plots.test_table(plots.load(("mlp",), path), "rmse")


def test_four_model_comparison_uses_only_official_test_runs(tmp_path):
    path = tmp_path / "results.csv"
    log(path, "persistence", 0.6, "n=1;split=val", features="pm25_only")
    log(path, "persistence", 0.9, "n=1;split=test", features="pm25_only")
    log(path, "moving_avg", 0.7, "n=3;split=val", features="pm25_only")
    log(path, "moving_avg", 0.8, "n=3;split=test", features="pm25_only")
    for model in ("mlp", "lstm", "gru"):
        log(path, model, 0.5, "seed=42;split=test")
    log(path, "gru", 0.1, "seed=42;split=test;experiment=ablation")
    log(path, "gru", 0.2, "seed=43;split=test")
    log(path, "lstm", 0.4, "seed=42;split=test", window=6)

    rows, baseline_hours = plots.comparison_runs(path)
    assert baseline_hours == 1
    scores = plots.test_table(rows, "rmse")["avg"].to_dict()
    assert scores == {"Persistence": 0.9, "MLP": 0.5, "LSTM": 0.5, "GRU": 0.5}


def test_first_full_week_uses_the_same_targets_for_both_horizons():
    start = np.datetime64("2025-08-01T00")
    first = start + np.r_[0:100, 110:300].astype("timedelta64[h]")
    times = first[:, None] + np.arange(6).astype("timedelta64[h]")
    week = plots.first_common_week(times)
    assert len(week) == 168
    assert np.isin(week, times[:, 0]).all() and np.isin(week, times[:, -1]).all()
    assert week[0] == start + np.timedelta64(115, "h")
    assert (np.diff(week) == np.timedelta64(1, "h")).all()


def test_val_seed_table_only_uses_tested_config(tmp_path):
    path = tmp_path / "results.csv"
    tested = "hidden=8;residual=True;lr=0.001"
    for seed, value in ((42, 0.2), (43, 0.4)):
        for model in ("lstm", "mlp"):
            log(path, model, value, f"seed={seed};{tested};split=val")
    log(path, "lstm", 0.6, "seed=42;hidden=8;residual=False;lr=0.001;split=val")
    log(path, "lstm", 0.9, "seed=42;hidden=16;residual=True;lr=0.001;split=val")
    for model in ("lstm", "mlp"):
        log(path, model, 0.9, f"seed=42;{tested};split=test")

    table = plots.val_seed_table(plots.load(("lstm", "mlp"), path))
    assert table.loc["LSTM", "n"] == 2 and round(table.loc["LSTM", "mean"], 6) == 0.3
    assert table.loc["LSTM（關閉殘差）", "mean"] == 0.6
    assert round(table.loc["MLP", "mean"], 6) == 0.3


def test_window_table_picks_best_on_val(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "results.csv"
    final = config.FINAL["mlp"]
    for w, values in ((6, (0.6, 0.8, 0.7)), (12, (0.5, 0.5, 0.5)), (24, (0.5, 0.7, 0.6))):
        for seed, value in zip(config.SEEDS, values):
            log(path, "mlp", value, format_note(seed, final, "val"), window=w)
    for w, value in ((6, 0.1), (12, 0.3), (24, 0.2)):
        log(path, "mlp", value, format_note(42, final, "test"), window=w)
    log(path, "mlp", 0.0, format_note(42, final | {"hidden": 8}, "val"), window=6)

    plots.window("mlp", path)
    text = Path("results/figures/window_mlp.md").read_text(encoding="utf-8")
    assert "最佳視窗為 W=12" in text
    assert "| W=6 | 3 | 0.700 | 0.600 | 0.800 |" in text
    assert Path("results/figures/window_mlp.png").stat().st_size > 0


def test_ablation_pairs_each_seed_with_its_control(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "results.csv"
    for seed, control in zip(config.SEEDS, (1.0, 2.0, 3.0)):
        log(path, "gru", control, f"seed={seed};experiment=ablation;split=test")
        log(path, "gru", control + 0.3, f"seed={seed};experiment=ablation;split=test", features="no_rh")

    plots.ablation("gru", path)
    text = Path("results/figures/ablation_gru.md").read_text(encoding="utf-8")
    assert "| 移除濕度 | 1.3000 | 2.3000 | 3.3000 | 2.3000 | +0.3000 |" in text


def test_bias_by_level_groups_by_actual_value():
    edges = np.array([10.0, 20.0, 30.0])
    actual = np.array([5.0, 15.0, 25.0, 25.0])[:, None].repeat(6, axis=1)
    forecast = actual + np.array([1.0, 0.0, -2.0, -4.0])[:, None]

    table = plots.bias_by_level(actual, {"LSTM": forecast, "Persistence": actual}, edges, horizon=6)

    assert list(table.index) == ["< P50", "P50–P90", "P90–P99", "≥ P99"]
    assert table["n"].tolist() == [1, 1, 2, 0]
    assert table.loc["P90–P99", "LSTM bias"] == -3.0
    assert np.isclose(table.loc["P90–P99", "LSTM rmse"], np.sqrt(10.0))
    assert table.loc["P90–P99", "Persistence bias"] == 0.0


def test_high_pm25_levels_come_from_train_only(tmp_path, monkeypatch):
    class LastHour:
        @classmethod
        def load(cls, _):
            return cls()

        def predict(self, x):
            return x[:, -1, :1].repeat(6, axis=1)

    monkeypatch.chdir(tmp_path)
    y_train = np.arange(1, 101, dtype=float)[:, None].repeat(6, axis=1)
    y_test = np.linspace(1, 150, 60)[:, None].repeat(6, axis=1)
    x_test = (y_test[:, :1] - 2)[:, None, :].repeat(24, axis=1)
    monkeypatch.setattr(plots, "load_test_windows", lambda **_: (x_test, y_test, None, None))
    monkeypatch.setattr(plots, "load_dataset", lambda *_, **__: (None, y_train))
    monkeypatch.setattr(plots, "inverse_transform_pm25", lambda y, _: y)
    monkeypatch.setattr(plots, "pull_model", lambda *_, **__: "unused")
    monkeypatch.setitem(plots.MODELS, "lstm", LastHour)

    plots.high_pm25("lstm")
    text = Path("results/figures/high_pm25_lstm.md").read_text(encoding="utf-8")
    assert "P50 = 50.5、P90 = 90.1、P99 = 99.0" in text
    assert "-2.00 | -2.00 | 2.00 | 2.00" in text
    assert Path("results/figures/high_pm25_lstm.png").stat().st_size > 0

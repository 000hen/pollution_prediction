"""Unit tests for the LSTM vs MLP comparison (Issue #15)."""

from __future__ import annotations

from pathlib import Path

from src import compare_lstm
from src.evaluate import log_result


def _log(path: Path, model: str, value: float, note: str) -> None:
    row = {"mae": value, "rmse": value, "r2": 1 - value}
    metrics = {"per_horizon": {h: row for h in range(1, 7)}, "avg": row}
    log_result(metrics, model=model, window=24, features="all", note=note, csv_path=path)


def test_comparison_uses_test_rows_and_picks_baseline_on_val(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    _log(path, "persistence", 0.6, "n=1;split=val")
    _log(path, "persistence", 0.9, "n=1;split=test")
    _log(path, "moving_avg", 0.7, "n=3;split=val")
    _log(path, "moving_avg", 0.8, "n=3;split=test")
    _log(path, "mlp", 0.5, "seed=42;split=test")
    _log(path, "lstm", 0.1, "seed=42;split=val")
    _log(path, "lstm", 0.4, "seed=42;split=test")

    df = compare_lstm.load_results(path)
    # test 上移動平均較好，但 baseline 必須依 val 選
    assert compare_lstm.best_baseline(df) == "Persistence"

    text = compare_lstm.to_markdown(df)
    assert text.startswith("# LSTM、MLP 與 baseline 比較")
    assert "| LSTM | " + " | ".join(["0.400"] * 7) + " |" in text
    assert "| " + " | ".join(["-20.0%"] * 7) + " |" in text  # 0.4 比 0.5 低 20%

    compare_lstm.plot_rmse(df, tmp_path / "plot.png")
    assert (tmp_path / "plot.png").stat().st_size > 0

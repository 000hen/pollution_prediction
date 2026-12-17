"""Unit tests for the MLP vs baseline comparison (Issue #12)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import compare_mlp
from src.evaluate import log_result


def _log(path: Path, model: str, value: float, note: str) -> None:
    row = {"mae": value, "rmse": value, "r2": 1 - value}
    metrics = {"per_horizon": {h: row for h in range(1, 7)}, "avg": row}
    log_result(metrics, model=model, window=24, features="all", note=note, csv_path=path)


def test_table_uses_test_and_moving_average_is_chosen_on_val(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    _log(path, "moving_avg", 0.2, "n=3;split=val")
    _log(path, "moving_avg", 0.9, "n=3;split=test")
    _log(path, "moving_avg", 0.5, "n=6;split=val")
    _log(path, "moving_avg", 0.4, "n=6;split=test")
    _log(path, "mlp", 0.1, "seed=42;split=val")
    _log(path, "mlp", 0.3, "seed=42;split=test")

    df = compare_mlp.load_results(path)
    # test 上 6h 較好，但 N 必須依 val 選，所以是 3h
    assert compare_mlp.best_moving_average(df) == "Moving avg 3h"
    # 由最差排到最好
    assert list(compare_mlp.test_table(df, "rmse").index) == [
        "Moving avg 3h", "Moving avg 6h", "MLP"
    ]
    assert compare_mlp.test_table(df, "rmse").loc["MLP", "avg"] == 0.3

    _log(path, "mlp", 0.3, "seed=43;split=test")
    with pytest.raises(ValueError, match="重複"):
        compare_mlp.test_table(compare_mlp.load_results(path), "rmse")

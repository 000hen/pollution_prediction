"""Unit tests for src/evaluate.py with hand-calculated verification values."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from src.evaluate import (
    CSV_FIELDNAMES,
    evaluate,
    evaluate_and_log,
    format_metrics,
    log_result,
)


def test_evaluate_hand_calculated_metrics() -> None:
    """Verify per-horizon and average MAE, RMSE, and R² against hand calculations."""
    y_true = np.array(
        [
            [10.0, 10.0, 10.0, 10.0, 10.0, 0.0],
            [20.0, 20.0, 20.0, 20.0, 20.0, 4.0],
        ]
    )
    y_pred = np.array(
        [
            [10.0, 12.0, 13.0, 15.0, 20.0, 1.0],
            [20.0, 18.0, 25.0, 15.0, 10.0, 3.0],
        ]
    )

    result = evaluate(y_true, y_pred)

    expected = {
        1: {"mae": 0.0, "rmse": 0.0, "r2": 1.0},
        2: {"mae": 2.0, "rmse": 2.0, "r2": 0.84},
        3: {"mae": 4.0, "rmse": math.sqrt(17.0), "r2": 0.32},
        4: {"mae": 5.0, "rmse": 5.0, "r2": 0.0},
        5: {"mae": 10.0, "rmse": 10.0, "r2": -3.0},
        6: {"mae": 1.0, "rmse": 1.0, "r2": 0.75},
    }

    for horizon, exp in expected.items():
        got = result["per_horizon"][horizon]
        assert got["mae"] == pytest.approx(exp["mae"])
        assert got["rmse"] == pytest.approx(exp["rmse"])
        assert got["r2"] == pytest.approx(exp["r2"])

    assert result["avg"]["mae"] == pytest.approx(22.0 / 6.0)
    assert result["avg"]["rmse"] == pytest.approx((18.0 + math.sqrt(17.0)) / 6.0)
    assert result["avg"]["r2"] == pytest.approx(-0.09 / 6.0)


def test_evaluate_constant_target_returns_nan_r2() -> None:
    y_true = np.full((3, 6), 15.0)
    y_pred = np.full((3, 6), 15.0)

    result = evaluate(y_true, y_pred)
    for horizon in range(1, 7):
        assert result["per_horizon"][horizon]["mae"] == 0.0
        assert result["per_horizon"][horizon]["rmse"] == 0.0
        assert math.isnan(result["per_horizon"][horizon]["r2"])
    assert math.isnan(result["avg"]["r2"])


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        (np.zeros((2, 5)), np.zeros((2, 5))),
        (np.zeros((2, 6)), np.zeros((3, 6))),
        (np.zeros((6,)), np.zeros((6,))),
        (np.zeros((0, 6)), np.zeros((0, 6))),
        (np.array([[np.nan, 1, 2, 3, 4, 5]]), np.zeros((1, 6))),
        (np.zeros((1, 6)), np.array([[np.inf, 1, 2, 3, 4, 5]])),
    ],
)
def test_evaluate_rejects_invalid_inputs(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    with pytest.raises(ValueError):
        evaluate(y_true, y_pred)


def test_log_result_creates_and_appends_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "results" / "results.csv"
    y_true = np.array([[10.0] * 6, [20.0] * 6])
    y_pred = np.array([[12.0] * 6, [18.0] * 6])

    metrics = evaluate(y_true, y_pred)
    log_result(metrics, model="mlp", window=24, features="all", note="seed=42;split=test", csv_path=csv_path)
    evaluate_and_log(
        y_true,
        y_pred,
        model="lstm",
        window=12,
        features="no_wind",
        note="seed=42;split=test",
        csv_path=csv_path,
    )

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_FIELDNAMES
        rows = list(reader)

    assert len(rows) == 14
    assert [r["horizon"] for r in rows[:7]] == ["1", "2", "3", "4", "5", "6", "avg"]
    assert rows[0]["model"] == "mlp"
    assert rows[0]["window"] == "24"
    assert rows[0]["features"] == "all"
    assert rows[0]["mae"] == "2.0000"
    assert rows[0]["rmse"] == "2.0000"
    assert rows[0]["r2"] == "0.8400"
    assert rows[7]["model"] == "lstm"
    assert rows[13]["horizon"] == "avg"


def test_format_metrics_contains_all_horizons() -> None:
    y_true = np.array([[10.0] * 6, [20.0] * 6])
    y_pred = np.array([[11.0] * 6, [19.0] * 6])
    table = format_metrics(evaluate(y_true, y_pred))
    for label in ("1h", "2h", "3h", "4h", "5h", "6h", "avg"):
        assert label in table

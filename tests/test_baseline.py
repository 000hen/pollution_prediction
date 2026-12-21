"""Unit tests for the baselines (Issue #9)."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.base import BaseForecaster
from src.models.baseline import MovingAverageForecaster, PersistenceForecaster


def _sample() -> np.ndarray:
    """2 個樣本、4 小時、2 個特徵；第 0 欄是 PM2.5，第 1 欄是不該被用到的值。"""
    pm25 = np.array([[1.0, 2.0, 3.0, 10.0], [8.0, 6.0, 4.0, 2.0]])
    return np.stack([pm25, np.full_like(pm25, 999.0)], axis=2).astype(np.float32)


def test_persistence_repeats_last_hour() -> None:
    model = PersistenceForecaster()
    pred = model.predict(_sample())
    assert isinstance(model, BaseForecaster)
    assert pred.dtype == np.float32
    np.testing.assert_array_equal(pred, [[10.0] * 6, [2.0] * 6])


def test_moving_average_uses_last_n_hours() -> None:
    # 手算：(2+3+10)/3 = 5、(6+4+2)/3 = 4；四小時平均為 16/4 = 4、20/4 = 5
    np.testing.assert_allclose(
        MovingAverageForecaster(3).predict(_sample()), [[5.0] * 6, [4.0] * 6]
    )
    np.testing.assert_allclose(
        MovingAverageForecaster(4).predict(_sample()), [[4.0] * 6, [5.0] * 6]
    )


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="n must be"):
        MovingAverageForecaster(0)
    with pytest.raises(ValueError, match="shorter than"):
        MovingAverageForecaster(5).predict(_sample())
    with pytest.raises(ValueError, match="3D"):
        PersistenceForecaster().predict(np.zeros((2, 4)))

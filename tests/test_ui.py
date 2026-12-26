"""Unit tests for the forecasting code that runs inside the Cloudflare Worker."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

import forecast
from src.models import MODELS
from src.models.base import BaseTorchModel
from src.preprocess import CLEAN_FEATURE_COLUMNS, OUTLIER_BOUNDS, clean_hourly_table

WINDOW = 24


@pytest.fixture
def networks() -> dict[str, BaseTorchModel]:
    torch.manual_seed(42)
    return {
        name: cls(window=WINDOW, num_features=11, hidden=8, layers=2, dropout=0.2).eval()
        for name, cls in MODELS.items()
    }


@pytest.fixture
def bundle(networks) -> forecast.Arrays:
    arrays = {
        "window": np.array(WINDOW),
        "features": np.array(CLEAN_FEATURE_COLUMNS),
        "mean": np.linspace(1.0, 11.0, 11),
        "scale": np.linspace(2.0, 4.0, 11),
    }
    for name, network in networks.items():
        arrays[f"{name}/rmse"] = np.linspace(3.0, 5.0, 6)
        for key, tensor in network.state_dict().items():
            arrays[f"{name}/{key}"] = tensor.numpy()
    return arrays


def make_table(hours: int) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    index = pd.date_range("2026-01-01", periods=hours, freq="h", name="time")
    return pd.DataFrame({item: rng.uniform(1.0, 40.0, hours) for item in OUTLIER_BOUNDS}, index=index)


def to_history(table: pd.DataFrame) -> forecast.History:
    return {
        time.strftime(forecast.TIME_FORMAT): row.dropna().to_dict() for time, row in table.iterrows()
    }


def test_validity_bounds_match_training():
    assert forecast.VALID_RANGES == OUTLIER_BOUNDS


@pytest.mark.parametrize("name", MODELS)
def test_numpy_model_matches_pytorch(name, networks, bundle):
    x = np.random.default_rng(42).normal(size=(WINDOW, 11)).astype(np.float32)
    actual = forecast.run_model(name, forecast.model_arrays(bundle, name), x)
    np.testing.assert_allclose(actual, networks[name].predict(x[None])[0], atol=1e-5)


def test_payload_matches_training_pipeline_with_short_gaps(networks, bundle):
    table = make_table(WINDOW + 2)
    table.iloc[10:13, 0] = np.nan
    table.iloc[5, 9] = np.nan

    clean, _ = clean_hourly_table(table)
    scaled = ((clean.to_numpy()[-WINDOW:] - bundle["mean"]) / bundle["scale"])[None].astype(np.float32)

    payload = forecast.build_payload(bundle, to_history(table))
    assert payload["ready_hours"] == WINDOW
    assert len(payload["observations"]) == WINDOW
    assert payload["times"][::5] == ["2026-01-02T02:00", "2026-01-02T07:00"]
    assert [entry["model"] for entry in payload["forecasts"]] == list(MODELS)
    for entry in payload["forecasts"]:
        expected = networks[entry["model"]].predict(scaled)[0] * bundle["scale"][0] + bundle["mean"][0]
        np.testing.assert_allclose(entry["PM2.5"], np.maximum(expected, 0), atol=0.051)


def test_long_gap_or_short_history_gives_no_forecast(bundle):
    table = make_table(WINDOW)
    table.iloc[10:14] = np.nan
    payload = forecast.build_payload(bundle, to_history(table))
    assert (payload["ready_hours"], payload["forecasts"]) == (10, [])

    assert forecast.build_payload(bundle, to_history(make_table(5)))["ready_hours"] == 5
    assert forecast.build_payload(bundle, {})["ready_hours"] == 0


def test_forecast_starts_from_latest_hour_with_both_sources(bundle):
    history = to_history(make_table(WINDOW))
    history["2026-01-02T00:00"] = {"PM2.5": 12.0}
    payload = forecast.build_payload(bundle, history)
    assert payload["times"][0] == "2026-01-02T00:00"
    assert payload["observations"][-1]["time"] == "2026-01-01T23:00"
    assert len(payload["observations"]) == WINDOW


def test_parsers_merge_into_one_hour_and_drop_invalid_values():
    moenv = {
        "records": [
            {"sitename": "古亭", "publishtime": "2026/12/26 14:00:00", "pm2.5": "99"},
            {
                "sitename": "板橋", "publishtime": "2026/12/26 14:00:00", "pm2.5": "7", "pm10": "",
                "o3": "34", "no2": "-", "co": "0.24", "so2": "1", "wind_speed": "2.6", "wind_direc": "52",
            },
        ]
    }
    cwa = {
        "records": {
            "Station": [
                {
                    "StationId": "C0AJ80",
                    "ObsTime": {"DateTime": "2026-12-26T14:00:00+08:00"},
                    "WeatherElement": {"AirTemperature": "11.8", "RelativeHumidity": "-99"},
                }
            ]
        }
    }
    air = forecast.parse_moenv(moenv)
    assert air == forecast.parse_moenv(moenv["records"])
    assert forecast.merge_history({}, air, forecast.parse_cwa(cwa)) == {
        "2026-12-26T14:00": {
            "PM2.5": 7.0, "O3": 34.0, "CO": 0.24, "SO2": 1.0,
            "WIND_SPEED": 2.6, "WIND_DIREC": 52.0, "AMB_TEMP": 11.8,
        }
    }


def test_history_keeps_only_recent_hours():
    merged = forecast.merge_history(to_history(make_table(60)), {"2026-01-03T12:00": {"RH": 50.0}})
    assert len(merged) == forecast.HISTORY_HOURS
    assert list(merged)[-1] == "2026-01-03T12:00"

"""Turn hourly observations into a six-hour PM2.5 forecast with NumPy only.

Mirrors ``src/preprocess.py`` and ``src/models/``, which need pandas and PyTorch
and therefore cannot run inside a Python Worker.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

SITE = "板橋"
CWA_STATION_ID = "C0AJ80"
HISTORY_HOURS = 48
MAX_GAP_HOURS = 3
HORIZONS = 6
TIME_FORMAT = "%Y-%m-%dT%H:00"

VALID_RANGES = {
    "PM2.5": (0.0, 1000.0),
    "PM10": (0.0, 2000.0),
    "O3": (0.0, 500.0),
    "NO2": (0.0, 500.0),
    "CO": (0.0, 50.0),
    "SO2": (0.0, 500.0),
    "AMB_TEMP": (-10.0, 50.0),
    "RH": (0.0, 100.0),
    "WIND_SPEED": (0.0, 60.0),
    "WIND_DIREC": (0.0, 360.0),
}

MOENV_FIELDS = {
    "PM2.5": "pm2.5",
    "PM10": "pm10",
    "O3": "o3",
    "NO2": "no2",
    "CO": "co",
    "SO2": "so2",
    "WIND_SPEED": "wind_speed",
    "WIND_DIREC": "wind_direc",
}
CWA_FIELDS = {"AMB_TEMP": "AirTemperature", "RH": "RelativeHumidity"}

Arrays = dict[str, np.ndarray]
Row = dict[str, float]
History = dict[str, Row]


def load_bundle(path: Path) -> Arrays:
    with np.load(path) as archive:
        return dict(archive)


def model_arrays(bundle: Arrays, name: str) -> Arrays:
    prefix = f"{name}/"
    return {key.removeprefix(prefix): value for key, value in bundle.items() if key.startswith(prefix)}


def _parse_row(source: dict[str, Any], fields: dict[str, str]) -> Row:
    row: Row = {}
    for item, field in fields.items():
        try:
            value = float(source[field])
        except (KeyError, TypeError, ValueError):
            continue
        low, high = VALID_RANGES[item]
        if low <= value <= high:
            row[item] = value
    return row


def parse_moenv(payload: Any) -> History:
    """Read the Banqiao row of the real-time dataset ``aqx_p_432``."""
    records = payload["records"] if isinstance(payload, dict) else payload
    record = next(r for r in records if r["sitename"] == SITE)
    published = record["publishtime"].replace("/", "-")
    hour = datetime.fromisoformat(published).strftime(TIME_FORMAT)
    return {hour: _parse_row(record, MOENV_FIELDS)}


def parse_cwa(payload: dict[str, Any]) -> History:
    """Read the Banqiao station of the CWA observation dataset ``O-A0001-001``."""
    station = next(s for s in payload["records"]["Station"] if s["StationId"] == CWA_STATION_ID)
    hour = datetime.fromisoformat(station["ObsTime"]["DateTime"]).strftime(TIME_FORMAT)
    return {hour: _parse_row(station["WeatherElement"], CWA_FIELDS)}


def merge_history(history: History, *updates: History) -> History:
    merged = {hour: dict(row) for hour, row in history.items()}
    for update in updates:
        for hour, row in update.items():
            merged.setdefault(hour, {}).update(row)
    return dict(sorted(merged.items())[-HISTORY_HOURS:])


def _fill_short_gaps(values: np.ndarray) -> np.ndarray:
    known = np.flatnonzero(~np.isnan(values))
    filled = values.copy()
    for left, right in zip(known, known[1:]):
        if 1 < right - left <= MAX_GAP_HOURS + 1:
            filled[left : right + 1] = np.linspace(values[left], values[right], right - left + 1)
    return filled


def _feature_table(history: History, end: datetime, hours: int, features: list[str]) -> np.ndarray:
    times = [(end - timedelta(hours=back)).strftime(TIME_FORMAT) for back in reversed(range(hours))]
    raw = {
        item: np.array([history.get(time, {}).get(item, math.nan) for time in times])
        for item in VALID_RANGES
    }
    radians = np.deg2rad(raw["WIND_DIREC"])
    raw["WIND_SIN"] = np.sin(radians)
    raw["WIND_COS"] = np.cos(radians)
    return np.column_stack([_fill_short_gaps(raw[name]) for name in features])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _gru_layer(sequence: np.ndarray, w_ih, w_hh, b_ih, b_hh) -> np.ndarray:
    hidden = np.zeros(w_hh.shape[1])
    states = []
    for step in sequence:
        in_reset, in_update, in_new = np.split(w_ih @ step + b_ih, 3)
        h_reset, h_update, h_new = np.split(w_hh @ hidden + b_hh, 3)
        reset, update = _sigmoid(in_reset + h_reset), _sigmoid(in_update + h_update)
        candidate = np.tanh(in_new + reset * h_new)
        hidden = (1.0 - update) * candidate + update * hidden
        states.append(hidden)
    return np.array(states)


def _lstm_layer(sequence: np.ndarray, w_ih, w_hh, b_ih, b_hh) -> np.ndarray:
    hidden = np.zeros(w_hh.shape[1])
    cell = np.zeros(w_hh.shape[1])
    states = []
    for step in sequence:
        gates = w_ih @ step + b_ih + w_hh @ hidden + b_hh
        in_gate, forget_gate, candidate, out_gate = np.split(gates, 4)
        cell = _sigmoid(forget_gate) * cell + _sigmoid(in_gate) * np.tanh(candidate)
        hidden = _sigmoid(out_gate) * np.tanh(cell)
        states.append(hidden)
    return np.array(states)


def _run_recurrent(layer_fn, kind: str, arrays: Arrays, x: np.ndarray) -> np.ndarray:
    sequence = x
    layer = 0
    while f"{kind}.weight_ih_l{layer}" in arrays:
        parts = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
        sequence = layer_fn(sequence, *(arrays[f"{kind}.{part}_l{layer}"] for part in parts))
        layer += 1
    return arrays["fc.weight"] @ sequence[-1] + arrays["fc.bias"]


def _run_mlp(arrays: Arrays, x: np.ndarray) -> np.ndarray:
    layers = sorted(int(key.split(".")[1]) for key in arrays if key.endswith(".weight"))
    value = x.reshape(-1)
    for layer in layers:
        value = arrays[f"net.{layer}.weight"] @ value + arrays[f"net.{layer}.bias"]
        if layer != layers[-1]:
            value = np.maximum(value, 0.0)
    return value


FORWARD = {
    "mlp": _run_mlp,
    "lstm": partial(_run_recurrent, _lstm_layer, "lstm"),
    "gru": partial(_run_recurrent, _gru_layer, "gru"),
}


def run_model(name: str, arrays: Arrays, x: np.ndarray) -> np.ndarray:
    """Residual forecast of one model for one ``[W, F]`` standardized window."""
    return FORWARD[name](arrays, x) + x[-1, 0]


def build_payload(bundle: Arrays, history: History) -> dict[str, Any]:
    """Assemble the API response, forecasting from the latest complete hour."""
    features = bundle["features"].tolist()
    window = int(bundle["window"])
    complete = [hour for hour, row in history.items() if row.keys() >= VALID_RANGES.keys()]
    observations = [{"time": hour, **row} for hour, row in history.items()]
    payload: dict[str, Any] = {
        "site": SITE,
        "window": window,
        "ready_hours": 0,
        "observations": observations[-window:],
        "times": [],
        "forecasts": [],
    }
    if not complete:
        return payload

    issued = datetime.strptime(complete[-1], TIME_FORMAT)
    table = _feature_table(history, issued, window, features)
    missing = np.flatnonzero(np.isnan(table).any(axis=1))
    payload["ready_hours"] = window - 1 - int(missing[-1]) if missing.size else window
    if missing.size:
        return payload

    payload["observations"] = [row for row in observations if row["time"] <= complete[-1]][-window:]
    payload["times"] = [
        (issued + timedelta(hours=ahead)).strftime(TIME_FORMAT) for ahead in range(1, HORIZONS + 1)
    ]
    x = (table - bundle["mean"]) / bundle["scale"]
    for name in FORWARD:
        arrays = model_arrays(bundle, name)
        pm25 = run_model(name, arrays, x) * bundle["scale"][0] + bundle["mean"][0]
        payload["forecasts"].append(
            {
                "model": name,
                "PM2.5": np.maximum(pm25, 0.0).round(1).tolist(),
                "rmse": arrays["rmse"].round(1).tolist(),
                "avg_rmse": round(float(arrays["rmse"].mean()), 4),
            }
        )
    return payload

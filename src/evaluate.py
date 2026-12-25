"""Shared evaluation metrics and experiment result logging (Issue #2)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NUM_HORIZONS = 6
DEFAULT_RESULTS_PATH = Path("results/results.csv")
CSV_FIELDNAMES = [
    "model",
    "window",
    "features",
    "horizon",
    "mae",
    "rmse",
    "r2",
    "note",
]


def _to_2d_float_array(values: Any, name: str) -> np.ndarray:
    """Convert array-like (including torch.Tensor) to a validated 2D float64 array."""
    if hasattr(values, "detach") and callable(values.detach):
        values = values.detach().cpu().numpy()

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D array with shape [N, {NUM_HORIZONS}], got shape {arr.shape}"
        )
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must contain at least 1 sample, got shape {arr.shape}")
    if arr.shape[1] != NUM_HORIZONS:
        raise ValueError(
            f"{name} must have {NUM_HORIZONS} horizons (columns), got shape {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr


def evaluate(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Compute per-horizon (1..6h) and average MAE, RMSE, and R² in μg/m³.

    Args:
        y_true: Ground-truth PM2.5 values with shape ``[N, 6]`` (unit: μg/m³).
        y_pred: Predicted PM2.5 values with shape ``[N, 6]`` (unit: μg/m³).

    Returns:
        Dictionary with keys:
        - ``"per_horizon"``: ``{1: {"mae": ..., "rmse": ..., "r2": ...}, ..., 6: ...}``
        - ``"avg"``: ``{"mae": ..., "rmse": ..., "r2": ...}`` (arithmetic mean over horizons 1..6)
    """
    yt = _to_2d_float_array(y_true, "y_true")
    yp = _to_2d_float_array(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got {yt.shape} vs {yp.shape}"
        )

    per_horizon: dict[int, dict[str, float]] = {}
    for idx in range(NUM_HORIZONS):
        horizon = idx + 1
        true_h = yt[:, idx]
        pred_h = yp[:, idx]
        diff = true_h - pred_h

        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff**2)))
        ss_res = float(np.sum(diff**2))
        ss_tot = float(np.sum((true_h - np.mean(true_h)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")

        per_horizon[horizon] = {"mae": mae, "rmse": rmse, "r2": r2}

    avg = {
        metric: float(np.mean([per_horizon[h][metric] for h in range(1, NUM_HORIZONS + 1)]))
        for metric in ("mae", "rmse", "r2")
    }
    return {"per_horizon": per_horizon, "avg": avg}


def log_result(
    metrics: dict[str, Any],
    model: str,
    window: int,
    features: str,
    note: str = "",
    csv_path: str | Path = DEFAULT_RESULTS_PATH,
) -> Path:
    """Append evaluation results (horizons 1..6 and avg) to ``results/results.csv``.

    Args:
        metrics: Output dictionary from :func:`evaluate`.
        model: Short model name (e.g., ``"persistence"``, ``"mlp"``, ``"lstm"``, ``"gru"``).
        window: Input lookback window length in hours (e.g., ``6``, ``12``, ``24``).
        features: Feature set label (e.g., ``"all"``, ``"pm25_only"``, ``"no_wind"``).
        note: Optional experiment note (e.g., ``"seed=42;layers=2;hidden=64;split=test"``).
        csv_path: Destination CSV path. Defaults to ``results/results.csv``.

    Returns:
        Resolved path to the CSV file written.
    """
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not path.exists()) or (path.stat().st_size == 0)

    rows: list[dict[str, Any]] = []
    for horizon in range(1, NUM_HORIZONS + 1):
        m = metrics["per_horizon"][horizon]
        rows.append(
            {
                "model": model,
                "window": window,
                "features": features,
                "horizon": horizon,
                "mae": f"{m['mae']:.4f}",
                "rmse": f"{m['rmse']:.4f}",
                "r2": f"{m['r2']:.4f}",
                "note": note,
            }
        )

    avg = metrics["avg"]
    rows.append(
        {
            "model": model,
            "window": window,
            "features": features,
            "horizon": "avg",
            "mae": f"{avg['mae']:.4f}",
            "rmse": f"{avg['rmse']:.4f}",
            "r2": f"{avg['r2']:.4f}",
            "note": note,
        }
    )

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    return path


def evaluate_and_log(
    y_true: Any,
    y_pred: Any,
    model: str,
    window: int,
    features: str,
    note: str = "",
    csv_path: str | Path = DEFAULT_RESULTS_PATH,
) -> dict[str, Any]:
    """Evaluate predictions and append the metrics to the results CSV."""
    metrics = evaluate(y_true, y_pred)
    log_result(
        metrics=metrics,
        model=model,
        window=window,
        features=features,
        note=note,
        csv_path=csv_path,
    )
    return metrics


def format_metrics(metrics: dict[str, Any]) -> str:
    """Format evaluation metrics as an aligned summary table."""
    lines = ["horizon |     MAE |    RMSE |      R2", "--------+---------+---------+--------"]
    for horizon in range(1, NUM_HORIZONS + 1):
        m = metrics["per_horizon"][horizon]
        lines.append(
            f"{f'{horizon}h':>7} | {m['mae']:7.4f} | {m['rmse']:7.4f} | {m['r2']:7.4f}"
        )
    avg = metrics["avg"]
    lines.append("--------+---------+---------+--------")
    lines.append(
        f"{'avg':>7} | {avg['mae']:7.4f} | {avg['rmse']:7.4f} | {avg['r2']:7.4f}"
    )
    return "\n".join(lines)


def format_note(seed: int, params: dict[str, Any], split: str, experiment: str | None = None) -> str:
    """``seed=…;<settings>;[experiment=…;]split=…`` as written by every trained model."""
    parts = [
        f"seed={seed}", f"layers={params['layers']}", f"hidden={params['hidden']}",
        f"dropout={params['dropout']}", f"residual={params['residual']}",
        f"lr={params['lr']}", f"batch={params['batch_size']}",
    ]
    if experiment:
        parts.append(f"experiment={experiment}")
    return ";".join([*parts, f"split={split}"])


def read_results(csv_path: str | Path = DEFAULT_RESULTS_PATH) -> pd.DataFrame:
    """Read the results CSV and split each note into ``seed``, ``split``, ``experiment`` and ``config``."""
    df = pd.read_csv(csv_path, dtype={"horizon": str, "note": str}, keep_default_na=False)
    fields = df["note"].map(lambda note: dict(item.split("=", 1) for item in note.split(";") if "=" in item))
    df["seed"] = fields.map(lambda f: int(f["seed"]) if "seed" in f else None).astype("Int64")
    df["split"] = fields.map(lambda f: f.get("split"))
    df["experiment"] = fields.map(lambda f: f.get("experiment"))
    df["config"] = df["note"].map(
        lambda note: ";".join(
            item for item in note.split(";") if not item.startswith(("seed=", "split=", "experiment="))
        )
    )
    return df

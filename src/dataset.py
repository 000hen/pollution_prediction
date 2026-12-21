"""Sliding-window dataset loader with chronological split and train-only scaling (Issue #6).

This module is the single entry point for Baseline, MLP, LSTM, and GRU models:
    from src.dataset import load_dataset, inverse_transform_pm25

    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(window=24, features="all")

Conventions enforced (Issue #1 & #6):
    - Chronological split: Train 70% / Val 15% / Test 15% (no shuffling, no window
      crossing split boundaries).
    - Normalization: ``StandardScaler`` fit ONLY on ``train`` and saved to
      ``data/processed/scaler.pkl``.
    - Shapes: ``X`` is ``[N, W, F]`` (``float32``), ``y`` is ``[N, 6]`` (``float32``).
    - Missing data: Windows containing any NaN (long gaps > 3h) are skipped.
    - Auto-sync: If local clean data is missing, automatically calls ``src.hub.pull_data()``.

CLI usage:
    uv run python -m src.dataset summary
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.hub import pull_data
from src.preprocess import (
    CLEAN_FEATURE_COLUMNS,
    DEFAULT_PROCESSED_DIR,
    PARQUET_SPLIT_FILENAMES,
    clean_csv_path,
    clean_parquet_path,
)

TARGET_COLUMN = "PM2.5"
DEFAULT_SITE = "板橋"
NUM_HORIZONS = 6
DEFAULT_WINDOW = 24
DEFAULT_SPLIT_RATIOS = (0.70, 0.15, 0.15)
SCALER_FILENAME = "scaler.pkl"

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "all": CLEAN_FEATURE_COLUMNS,
    "pm25_only": ("PM2.5",),
    "no_wind": tuple(
        c for c in CLEAN_FEATURE_COLUMNS if c not in ("WIND_SPEED", "WIND_SIN", "WIND_COS")
    ),
    "no_rh": tuple(c for c in CLEAN_FEATURE_COLUMNS if c != "RH"),
    "no_temp": tuple(c for c in CLEAN_FEATURE_COLUMNS if c != "AMB_TEMP"),
    "no_other_pollutants": tuple(
        c for c in CLEAN_FEATURE_COLUMNS if c not in ("PM10", "O3", "NO2", "CO", "SO2")
    ),
}


def resolve_feature_columns(
    features: str | Sequence[str] = "all",
    drop_features: Sequence[str] | None = None,
) -> list[str]:
    """Resolve a feature preset name or explicit column list, applying optional drops."""
    if isinstance(features, str):
        if features not in FEATURE_SETS:
            raise ValueError(
                f"Unknown feature preset {features!r}. Expected one of {sorted(FEATURE_SETS)}."
            )
        selected = list(FEATURE_SETS[features])
    else:
        selected = list(features)
        unknown = [c for c in selected if c not in CLEAN_FEATURE_COLUMNS]
        if unknown:
            raise ValueError(
                f"Unknown feature column(s): {unknown}. Valid columns: {CLEAN_FEATURE_COLUMNS}."
            )

    if drop_features:
        drop_set = set(drop_features)
        unknown_drop = sorted(drop_set - set(CLEAN_FEATURE_COLUMNS))
        if unknown_drop:
            raise ValueError(
                f"Unknown drop_features column(s): {unknown_drop}. "
                f"Valid columns: {CLEAN_FEATURE_COLUMNS}."
            )
        selected = [c for c in selected if c not in drop_set]

    if not selected:
        raise ValueError("At least one input feature must remain after filtering.")
    return selected


def _has_parquet_splits(processed_dir: Path) -> bool:
    return all((processed_dir / name).is_file() for name in PARQUET_SPLIT_FILENAMES)


def _read_parquet_split(path: Path, site: str | None) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "site" in df.columns:
        available = sorted(df["site"].dropna().astype(str).unique().tolist())
        if site is not None:
            target_site = site
        elif DEFAULT_SITE in available:
            target_site = DEFAULT_SITE
        elif len(available) == 1:
            target_site = available[0]
        else:
            raise ValueError(
                f"Multiple sites found in {path}: {available}. Please specify 'site' explicitly."
            )
        df = df[df["site"].astype(str) == target_site]
        if df.empty:
            raise ValueError(
                f"Site {target_site!r} not found in {path}. Available sites: {available}."
            )
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values("time").set_index("time")
    else:
        df = df.sort_index()
    missing_cols = [c for c in CLEAN_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Parquet split {path} is missing columns: {missing_cols}")
    return df.loc[:, list(CLEAN_FEATURE_COLUMNS)]


def _read_clean_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"])
            df = df.set_index("time")
    else:
        df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    missing_cols = [c for c in CLEAN_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Clean dataset {path} is missing columns: {missing_cols}")
    return df.sort_index().loc[:, list(CLEAN_FEATURE_COLUMNS)]


def resolve_clean_csv(
    site: str | None = None,
    data_dir: str | Path = "data",
    *,
    auto_pull: bool = True,
) -> Path:
    """Locate ``<site>_clean.parquet`` or ``<site>_clean.csv``, auto-pulling from HF if missing."""
    data_root = Path(data_dir)
    processed_dir = data_root / "processed"

    def _find() -> Path | None:
        if site is not None:
            pq = clean_parquet_path(site, processed_dir)
            if pq.is_file():
                return pq
            csv_p = clean_csv_path(site, processed_dir)
            return csv_p if csv_p.is_file() else None

        for pattern in ("*_clean.parquet", "*_clean.csv"):
            candidates = sorted(processed_dir.glob(pattern))
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1:
                default_file = processed_dir / f"{DEFAULT_SITE}{pattern[1:]}"
                if default_file.is_file():
                    return default_file
                names = [p.name for p in candidates]
                raise ValueError(
                    f"Multiple {pattern} files found in {processed_dir}: {names}. "
                    "Please specify 'site' explicitly."
                )
        return None

    found = _find()
    if found is not None:
        return found

    if auto_pull:
        pull_data(local_dir=str(data_root), force=True)
        found = _find()
        if found is not None:
            return found

    expected = (
        str(clean_parquet_path(site, processed_dir))
        if site is not None
        else str(processed_dir / "*_clean.parquet")
    )
    raise FileNotFoundError(
        f"Clean dataset not found at {expected}. "
        "Run 'python -m src.hub pull-data' or preprocess raw data first."
    )


def chronological_split(
    df: pd.DataFrame,
    ratios: tuple[float, float, float] = DEFAULT_SPLIT_RATIOS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame into ``(train, val, test)`` without shuffling."""
    train_r, val_r, test_r = ratios
    if train_r <= 0 or val_r <= 0 or test_r <= 0 or not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must be positive and sum to 1.0, got {ratios}")

    n = len(df)
    train_end = int(n * train_r)
    val_end = train_end + int(n * val_r)
    if train_end < 1 or val_end <= train_end or val_end >= n:
        raise ValueError(f"Dataset length {n} is too small for split ratios {ratios}")

    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def fit_scaler(train_df: pd.DataFrame) -> StandardScaler:
    """Fit a ``StandardScaler`` on the canonical 11 feature columns of ``train_df``."""
    scaler = StandardScaler()
    scaler.fit(train_df.loc[:, list(CLEAN_FEATURE_COLUMNS)].astype(np.float64))
    return scaler


def save_scaler(
    scaler: StandardScaler,
    scaler_path: str | Path = DEFAULT_PROCESSED_DIR / SCALER_FILENAME,
) -> Path:
    path = Path(scaler_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(scaler, fh)
    return path


def load_scaler(
    scaler_path: str | Path = DEFAULT_PROCESSED_DIR / SCALER_FILENAME,
) -> StandardScaler:
    path = Path(scaler_path)
    if not path.is_file():
        raise FileNotFoundError(f"Scaler file not found: {path}")
    with path.open("rb") as fh:
        scaler = pickle.load(fh)
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"Expected StandardScaler in {path}, got {type(scaler).__name__}")
    return scaler


def inverse_transform_pm25(
    y_scaled: np.ndarray,
    scaler: StandardScaler | None = None,
    *,
    scaler_path: str | Path = DEFAULT_PROCESSED_DIR / SCALER_FILENAME,
) -> np.ndarray:
    """Convert standardized PM2.5 predictions/targets back to original ``μg/m³`` units."""
    sc = scaler if scaler is not None else load_scaler(scaler_path)
    pm25_idx = CLEAN_FEATURE_COLUMNS.index(TARGET_COLUMN)
    mean = float(sc.mean_[pm25_idx])
    scale = float(sc.scale_[pm25_idx])
    arr = np.asarray(y_scaled, dtype=np.float32)
    return (arr * scale + mean).astype(np.float32, copy=False)


def _transform_df(df: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    transformed = scaler.transform(df.loc[:, list(CLEAN_FEATURE_COLUMNS)].astype(np.float64))
    return pd.DataFrame(transformed, index=df.index, columns=list(CLEAN_FEATURE_COLUMNS))


def _window_indices(mask_values, target_values, window, horizon):
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    # Prefix sums let us check each candidate without examining every row again.
    feat_valid = np.isfinite(mask_values).all(axis=1)
    target_valid = np.isfinite(target_values)
    feat_prefix = np.concatenate(([0], np.cumsum(feat_valid, dtype=np.int64)))
    target_prefix = np.concatenate(([0], np.cumsum(target_valid, dtype=np.int64)))
    starts = np.arange(len(mask_values) - window - horizon + 1, dtype=np.int64)
    x_ok = (feat_prefix[starts + window] - feat_prefix[starts]) == window
    y_ok = (target_prefix[starts + window + horizon] - target_prefix[starts + window]) == horizon
    starts = starts[x_ok & y_ok, None]
    return starts + np.arange(window), starts + window + np.arange(horizon)


def build_sliding_windows(
    feature_values: np.ndarray,
    target_values: np.ndarray,
    *,
    window: int,
    horizon: int = NUM_HORIZONS,
    mask_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create ``(X, y)`` sliding windows, skipping any window containing NaN.

    Args:
        feature_values: 2D array ``[T, F]`` of input features.
        target_values: 1D array ``[T]`` of PM2.5 target values.
        window: Lookback window length ``W``.
        horizon: Forecast horizon length (default ``6``).
        mask_values: Optional 2D array ``[T, F_all]`` used to determine valid input
            windows consistently across feature ablation runs.
    """
    check_arr = mask_values if mask_values is not None else feature_values
    x_indices, y_indices = _window_indices(check_arr, target_values, window, horizon)
    return feature_values[x_indices].astype(np.float32), target_values[y_indices].astype(np.float32)


def _load_raw_splits(site, data_dir, split_ratios, auto_pull):
    data_root = Path(data_dir)
    processed_dir = data_root / "processed"
    use_prebuilt_splits = split_ratios == DEFAULT_SPLIT_RATIOS
    if use_prebuilt_splits and not _has_parquet_splits(processed_dir):
        has_clean = any(processed_dir.glob("*_clean.parquet")) or any(
            processed_dir.glob("*_clean.csv")
        )
        if not has_clean and auto_pull:
            pull_data(local_dir=str(data_root), force=True)

    if use_prebuilt_splits and _has_parquet_splits(processed_dir):
        return tuple(
            _read_parquet_split(processed_dir / name, site=site)
            for name in PARQUET_SPLIT_FILENAMES
        )
    clean_path = resolve_clean_csv(site=site, data_dir=data_root, auto_pull=auto_pull)
    return chronological_split(_read_clean_table(clean_path), ratios=split_ratios)


def load_test_windows(
    window: int = DEFAULT_WINDOW,
    *,
    site: str | None = None,
    data_dir: str | Path = "data",
    auto_pull: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Load official all-feature test windows with a timestamp for each target.

    Return scaled ``X``, scaled ``y``, target timestamps shaped like ``y``, and
    the train-fitted scaler. This in-memory scaler leaves local artifacts intact.
    """
    train, _, test = _load_raw_splits(site, data_dir, DEFAULT_SPLIT_RATIOS, auto_pull)
    scaler = fit_scaler(train)
    scaled = _transform_df(test, scaler)
    features = scaled.to_numpy(dtype=np.float64)
    targets = scaled[TARGET_COLUMN].to_numpy(dtype=np.float64)
    x_indices, y_indices = _window_indices(features, targets, window, NUM_HORIZONS)
    return (
        features[x_indices].astype(np.float32), targets[y_indices].astype(np.float32),
        test.index.to_numpy(dtype="datetime64[ns]")[y_indices], scaler,
    )


def load_dataset(
    window: int = DEFAULT_WINDOW,
    features: str | Sequence[str] = "all",
    *,
    drop_features: Sequence[str] | None = None,
    site: str | None = None,
    data_dir: str | Path = "data",
    horizon: int = NUM_HORIZONS,
    split_ratios: tuple[float, float, float] = DEFAULT_SPLIT_RATIOS,
    scale: bool = True,
    scale_target: bool = True,
    consistent_ablation_mask: bool = True,
    save_fitted_scaler: bool = True,
    auto_pull: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load chronologically split, scaled sliding-window arrays for training and evaluation.

    Returns:
        ``(X_train, y_train, X_val, y_val, X_test, y_test)`` with ``X`` shape
        ``[N, window, F]`` (``float32``) and ``y`` shape ``[N, horizon]`` (``float32``).
    """
    selected_cols = resolve_feature_columns(features=features, drop_features=drop_features)
    train_raw, val_raw, test_raw = _load_raw_splits(site, data_dir, split_ratios, auto_pull)

    if scale:
        scaler = fit_scaler(train_raw)
        if save_fitted_scaler:
            save_scaler(scaler, Path(data_dir) / "processed" / SCALER_FILENAME)
        train_feat_df = _transform_df(train_raw, scaler)
        val_feat_df = _transform_df(val_raw, scaler)
        test_feat_df = _transform_df(test_raw, scaler)
    else:
        train_feat_df, val_feat_df, test_feat_df = train_raw, val_raw, test_raw

    splits = (
        (train_raw, train_feat_df),
        (val_raw, val_feat_df),
        (test_raw, test_feat_df),
    )

    outputs: list[np.ndarray] = []
    for raw_split, feat_split in splits:
        x_vals = feat_split.loc[:, selected_cols].to_numpy(dtype=np.float64)
        y_source = feat_split if (scale and scale_target) else raw_split
        y_vals = y_source[TARGET_COLUMN].to_numpy(dtype=np.float64)
        mask_vals = (
            feat_split.loc[:, list(CLEAN_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
            if consistent_ablation_mask
            else None
        )
        X, y = build_sliding_windows(
            x_vals,
            y_vals,
            window=window,
            horizon=horizon,
            mask_values=mask_vals,
        )
        outputs.extend([X, y])

    return (
        outputs[0],
        outputs[1],
        outputs[2],
        outputs[3],
        outputs[4],
        outputs[5],
    )


def summarize_windows(
    windows: Sequence[int] = (6, 12, 24),
    *,
    site: str | None = None,
    data_dir: str | Path = "data",
    features: str = "all",
    auto_pull: bool = True,
) -> dict[int, dict[str, Any]]:
    """Return sample counts and shapes across ``windows`` (useful for Issue #6)."""
    summary: dict[int, dict[str, Any]] = {}
    for w in windows:
        X_tr, y_tr, X_va, y_va, X_te, y_te = load_dataset(
            window=w,
            features=features,
            site=site,
            data_dir=data_dir,
            auto_pull=auto_pull,
        )
        summary[w] = {
            "train": int(X_tr.shape[0]),
            "val": int(X_va.shape[0]),
            "test": int(X_te.shape[0]),
            "total": int(X_tr.shape[0] + X_va.shape[0] + X_te.shape[0]),
            "x_shape_train": tuple(X_tr.shape),
            "y_shape_train": tuple(y_tr.shape),
        }
    return summary


def format_window_summary(summary: dict[int, dict[str, Any]]) -> str:
    lines = [
        "window |   train |     val |    test |   total | X_train shape",
        "-------+---------+---------+---------+---------+--------------",
    ]
    for w, info in summary.items():
        lines.append(
            f"{f'W={w}':>6} | {info['train']:7d} | {info['val']:7d} | "
            f"{info['test']:7d} | {info['total']:7d} | {info['x_shape_train']}"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.dataset",
        description="Inspect sliding-window dataset sample counts and fit scaler.pkl.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_sum = sub.add_parser("summary", help="Print sample counts for W = 6 / 12 / 24")
    p_sum.add_argument("--site", default=None, help="Station name (auto-detected if omitted)")
    p_sum.add_argument("--data-dir", default="data", help="Data root directory")
    p_sum.add_argument("--features", default="all", help="Feature preset name")
    p_sum.add_argument(
        "--windows",
        type=int,
        nargs="+",
        default=[6, 12, 24],
        help="Window lengths to summarize",
    )
    p_sum.add_argument("--no-pull", action="store_true", help="Disable automatic HF pull_data()")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "summary":
        summary = summarize_windows(
            windows=args.windows,
            site=args.site,
            data_dir=args.data_dir,
            features=args.features,
            auto_pull=not args.no_pull,
        )
        print(format_window_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

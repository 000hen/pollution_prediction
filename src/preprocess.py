"""Preprocess MOENV AQX_P_15 raw CSVs into hourly wide and cleaned tables (Issues #4 & #5).

Pipeline stages:
    1. ``hourly`` (Issue #4): Melt ``monitorvalue00..23`` into continuous hourly
       timestamps, convert non-numeric markers (``#``, ``*``, ``x``, etc.) to NaN
       while recording marker frequencies, pivot by ``itemengname``, and save to
       ``data/processed/<site>_hourly.csv``.
    2. ``clean`` (Issue #5): Mask out-of-range outliers as NaN, convert
       ``WIND_DIREC`` (degrees) to ``WIND_SIN`` / ``WIND_COS``, linearly
       interpolate only short interior gaps (<= 3 hours) while leaving long gaps
       (> 3 hours) as NaN, and save to ``data/processed/<site>_clean.csv``.

CLI usage:
    uv run python -m src.preprocess hourly --site 板橋
    uv run python -m src.preprocess clean --site 板橋
    uv run python -m src.preprocess all --site 板橋
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.download import DEFAULT_RAW_DIR, EXPECTED_RAW_ITEMS, RAW_MONITOR_VALUE_COLUMNS

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_MAX_GAP_HOURS = 3
DEFAULT_SPLIT_RATIOS = (0.70, 0.15, 0.15)
PARQUET_SPLIT_FILENAMES = ("train.parquet", "val.parquet", "test.parquet")

HOURLY_RAW_COLUMNS = EXPECTED_RAW_ITEMS
CLEAN_FEATURE_COLUMNS = (
    "PM2.5",
    "PM10",
    "O3",
    "NO2",
    "CO",
    "SO2",
    "AMB_TEMP",
    "RH",
    "WIND_SPEED",
    "WIND_SIN",
    "WIND_COS",
)

# Physical validity bounds (inclusive); values outside are treated as missing (Issue #5).
OUTLIER_BOUNDS: dict[str, tuple[float, float]] = {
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


def hourly_csv_path(site: str, processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> Path:
    return Path(processed_dir) / f"{site}_hourly.csv"


def clean_csv_path(site: str, processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> Path:
    return Path(processed_dir) / f"{site}_clean.csv"


def clean_parquet_path(site: str, processed_dir: str | Path = DEFAULT_PROCESSED_DIR) -> Path:
    return Path(processed_dir) / f"{site}_clean.parquet"


def _parse_numeric_and_count_markers(
    raw_series: pd.Series,
) -> tuple[pd.Series, dict[str, int]]:
    """Convert raw string values to float, counting every non-numeric marker."""
    cleaned = raw_series.fillna("").astype(str).str.strip()
    numeric = pd.to_numeric(cleaned, errors="coerce")
    non_numeric_mask = numeric.isna()
    markers = cleaned[non_numeric_mask]
    counts: Counter[str] = Counter(markers.tolist())
    # Represent empty string clearly as "<empty>" in reports.
    formatted_counts = {
        ("<empty>" if k == "" else k): int(v)
        for k, v in counts.most_common()
    }
    return numeric.astype(np.float64), formatted_counts


def build_hourly_table(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    site: str = "板橋",
    *,
    items: tuple[str, ...] = HOURLY_RAW_COLUMNS,
    start_time: str | pd.Timestamp | None = None,
    end_time: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a continuous hourly wide DataFrame for ``site`` from raw monthly CSVs."""
    root = Path(raw_dir)
    csv_files = sorted(root.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No raw CSV files found in {root}")

    frames: list[pd.DataFrame] = []
    for path in csv_files:
        df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        df.columns = [c.strip().lower() for c in df.columns]
        if "sitename" not in df.columns:
            continue
        df["sitename"] = df["sitename"].astype(str).str.strip()
        sub = df[df["sitename"] == site]
        if not sub.empty:
            frames.append(sub)

    if not frames:
        raise ValueError(f"No records found for site {site!r} in {root}")

    raw_df = pd.concat(frames, ignore_index=True)
    raw_df["itemengname"] = raw_df["itemengname"].astype(str).str.strip()
    raw_df = raw_df[raw_df["itemengname"].isin(items)].copy()
    if raw_df.empty:
        raise ValueError(f"No records matching expected items {items} for site {site!r}")

    value_cols = [c for c in RAW_MONITOR_VALUE_COLUMNS if c in raw_df.columns]
    if len(value_cols) != 24:
        missing_cols = sorted(set(RAW_MONITOR_VALUE_COLUMNS) - set(value_cols))
        raise ValueError(f"Missing monitorvalue columns in raw CSV: {missing_cols}")

    long_df = raw_df.melt(
        id_vars=["monitordate", "itemengname"],
        value_vars=value_cols,
        var_name="hour_col",
        value_name="raw_value",
    )

    hours = long_df["hour_col"].str.slice(-2).astype(int)
    dates = pd.to_datetime(
        long_df["monitordate"].astype(str).str.strip(),
        format="mixed",
        errors="coerce",
    ).dt.normalize()
    if dates.isna().any():
        bad_count = int(dates.isna().sum())
        raise ValueError(f"Failed to parse {bad_count} monitordate values.")

    long_df["time"] = dates + pd.to_timedelta(hours, unit="h")
    if start_time is not None:
        long_df = long_df[long_df["time"] >= pd.Timestamp(start_time)]
    if end_time is not None:
        long_df = long_df[long_df["time"] <= pd.Timestamp(end_time)]
    if long_df.empty:
        raise ValueError(
            f"No records remain for site {site!r} within [{start_time}, {end_time}]."
        )
    long_df["value"], marker_counts = _parse_numeric_and_count_markers(long_df["raw_value"])

    dup_mask = long_df.duplicated(subset=["time", "itemengname"], keep=False)
    num_duplicates = int(dup_mask.sum() - long_df[dup_mask].drop_duplicates(["time", "itemengname"]).shape[0])

    # Keep last non-null observation if duplicate (time, itemengname) entries exist.
    long_df = (
        long_df.sort_values(["time", "itemengname"])
        .groupby(["time", "itemengname"], as_index=False)["value"]
        .last()
    )

    wide = long_df.pivot(index="time", columns="itemengname", values="value")
    wide = wide.reindex(columns=list(items))

    t_start = pd.Timestamp(start_time) if start_time is not None else wide.index.min()
    t_end = pd.Timestamp(end_time) if end_time is not None else wide.index.max()
    full_index = pd.date_range(start=t_start, end=t_end, freq="h", name="time")
    wide = wide.reindex(full_index)

    assert wide.index.is_monotonic_increasing
    assert not wide.index.has_duplicates

    missing_rates = {col: float(wide[col].isna().mean()) for col in wide.columns}
    stats = {
        "site": site,
        "num_rows": int(len(wide)),
        "time_min": str(full_index[0]),
        "time_max": str(full_index[-1]),
        "num_duplicates_resolved": num_duplicates,
        "marker_counts": marker_counts,
        "missing_rates": missing_rates,
    }
    return wide, stats


def _interpolate_short_gaps(series: pd.Series, max_gap: int = DEFAULT_MAX_GAP_HOURS) -> pd.Series:
    """Linearly interpolate ONLY interior NaN runs of length <= ``max_gap``.

    Long gaps (length > ``max_gap``) and leading/trailing NaNs are kept as NaN.
    Unlike ``Series.interpolate(limit=max_gap)``, this never partially fills the
    edges of a long gap.
    """
    if max_gap < 1 or not series.isna().any():
        return series.copy()

    values = series.to_numpy(dtype=np.float64, copy=True)
    n = len(values)
    is_na = np.isnan(values)

    i = 0
    while i < n:
        if not is_na[i]:
            i += 1
            continue
        start = i
        while i < n and is_na[i]:
            i += 1
        end = i  # exclusive
        gap_len = end - start

        # Only fill interior gaps (valid value on both sides) with length <= max_gap.
        if gap_len <= max_gap and start > 0 and end < n:
            left_val = values[start - 1]
            right_val = values[end]
            step = (right_val - left_val) / (gap_len + 1)
            for offset in range(gap_len):
                values[start + offset] = left_val + step * (offset + 1)

    return pd.Series(values, index=series.index, name=series.name)


def clean_hourly_table(
    hourly_df: pd.DataFrame,
    *,
    bounds: dict[str, tuple[float, float]] = OUTLIER_BOUNDS,
    max_gap_hours: int = DEFAULT_MAX_GAP_HOURS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean hourly wide table: mask outliers, encode wind direction, interpolate short gaps."""
    df = hourly_df.copy()
    missing_before_outliers = {
        col: float(df[col].isna().mean()) for col in HOURLY_RAW_COLUMNS if col in df.columns
    }

    outlier_counts: dict[str, int] = {}
    for col, (low, high) in bounds.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        invalid_mask = series.notna() & ((series < low) | (series > high))
        outlier_counts[col] = int(invalid_mask.sum())
        series = series.mask(invalid_mask, np.nan)
        df[col] = series

    # Convert WIND_DIREC (0..360 deg) to sin/cos BEFORE interpolating so angles
    # across the 0/360 boundary interpolate smoothly.
    if "WIND_DIREC" in df.columns:
        radians = np.deg2rad(df["WIND_DIREC"].to_numpy(dtype=np.float64))
        df["WIND_SIN"] = np.sin(radians)
        df["WIND_COS"] = np.cos(radians)
        df = df.drop(columns=["WIND_DIREC"])

    df = df.reindex(columns=list(CLEAN_FEATURE_COLUMNS))
    missing_before_interp = {col: float(df[col].isna().mean()) for col in CLEAN_FEATURE_COLUMNS}

    for col in CLEAN_FEATURE_COLUMNS:
        df[col] = _interpolate_short_gaps(df[col], max_gap=max_gap_hours)

    missing_after = {col: float(df[col].isna().mean()) for col in CLEAN_FEATURE_COLUMNS}
    stats = {
        "max_gap_hours": max_gap_hours,
        "outlier_counts": outlier_counts,
        "missing_before_outliers": missing_before_outliers,
        "missing_before_interp": missing_before_interp,
        "missing_after": missing_after,
    }
    return df, stats


def save_hourly_table(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    site: str = "板橋",
    *,
    start_time: str | None = None,
    end_time: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build and write ``data/processed/<site>_hourly.csv``."""
    wide, stats = build_hourly_table(
        raw_dir=raw_dir,
        site=site,
        start_time=start_time,
        end_time=end_time,
    )
    out_path = hourly_csv_path(site, processed_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out_path, index_label="time", date_format="%Y-%m-%d %H:%M:%S")
    return out_path, stats


def save_clean_table(
    site: str = "板橋",
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    *,
    max_gap_hours: int = DEFAULT_MAX_GAP_HOURS,
    write_csv: bool = True,
    write_parquet: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Read ``<site>_hourly.csv``, clean it, and write ``<site>_clean.parquet`` (and CSV)."""
    in_path = hourly_csv_path(site, processed_dir)
    if not in_path.exists():
        raise FileNotFoundError(
            f"Hourly CSV not found: {in_path}. Run 'python -m src.preprocess hourly' first."
        )
    hourly_df = pd.read_csv(in_path, parse_dates=["time"], index_col="time")
    clean_df, stats = clean_hourly_table(hourly_df, max_gap_hours=max_gap_hours)

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = clean_csv_path(site, out_dir)
    parquet_out = clean_parquet_path(site, out_dir)

    if write_csv:
        clean_df.to_csv(csv_out, index_label="time", date_format="%Y-%m-%d %H:%M:%S")
    if write_parquet:
        pq_df = clean_df.astype(np.float32).reset_index()
        pq_df.to_parquet(parquet_out, index=False)

    return (parquet_out if write_parquet and not write_csv else csv_out), stats


def export_parquet_splits(
    sites: tuple[str, ...] | list[str] = ("板橋", "古亭", "忠明"),
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    *,
    split_ratios: tuple[float, float, float] = DEFAULT_SPLIT_RATIOS,
) -> dict[str, Path]:
    """Export chronological 70/15/15 splits as ``train.parquet``, ``val.parquet``, ``test.parquet``.

    Each station is split strictly chronologically on its own timeline before
    combining, and includes a ``site`` column so Hugging Face Dataset Viewer and
    ``src.dataset.load_dataset(site=...)`` can read any station directly.
    """
    train_r, val_r, test_r = split_ratios
    if train_r <= 0 or val_r <= 0 or test_r <= 0 or not np.isclose(sum(split_ratios), 1.0):
        raise ValueError(f"Split ratios must be positive and sum to 1.0, got {split_ratios}")

    proc_dir = Path(processed_dir)
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for site in sites:
        pq_path = clean_parquet_path(site, proc_dir)
        csv_path = clean_csv_path(site, proc_dir)
        if pq_path.is_file():
            df = pd.read_parquet(pq_path)
            df["time"] = pd.to_datetime(df["time"])
        elif csv_path.is_file():
            df = pd.read_csv(csv_path, parse_dates=["time"])
        else:
            raise FileNotFoundError(
                f"Neither {pq_path} nor {csv_path} found for site {site!r}."
            )

        df = df.sort_values("time").reset_index(drop=True)
        for col in CLEAN_FEATURE_COLUMNS:
            df[col] = df[col].astype(np.float32)
        df.insert(1, "site", str(site))

        n = len(df)
        train_end = int(n * train_r)
        val_end = train_end + int(n * val_r)
        train_parts.append(df.iloc[:train_end])
        val_parts.append(df.iloc[train_end:val_end])
        test_parts.append(df.iloc[val_end:])

    proc_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for split_name, parts in (
        ("train", train_parts),
        ("val", val_parts),
        ("test", test_parts),
    ):
        out_path = proc_dir / f"{split_name}.parquet"
        combined = pd.concat(parts, ignore_index=True)
        combined.to_parquet(out_path, index=False)
        outputs[split_name] = out_path
    return outputs


def format_hourly_report(stats: dict[str, Any]) -> str:
    lines = [
        f"Site: {stats['site']}",
        f"Time range: {stats['time_min']} .. {stats['time_max']} ({stats['num_rows']} hours)",
        f"Duplicates resolved: {stats['num_duplicates_resolved']}",
        "",
        "Non-numeric marker counts:",
    ]
    if stats["marker_counts"]:
        for marker, count in stats["marker_counts"].items():
            lines.append(f"  {marker!r}: {count}")
    else:
        lines.append("  (none)")
    lines.extend(["", "Missing rate per column (hourly wide table):"])
    for col, rate in stats["missing_rates"].items():
        lines.append(f"  {col:12s}: {rate * 100:6.2f}%")
    return "\n".join(lines)


def format_clean_report(stats: dict[str, Any]) -> str:
    lines = [
        f"Short-gap interpolation threshold: <= {stats['max_gap_hours']} hours",
        "",
        "Outliers masked as NaN:",
    ]
    for col, count in stats["outlier_counts"].items():
        lines.append(f"  {col:12s}: {count}")
    lines.extend(
        [
            "",
            "Missing rate before vs after short-gap interpolation:",
            "column       | before_interp | after_interp",
            "-------------+---------------+-------------",
        ]
    )
    for col in CLEAN_FEATURE_COLUMNS:
        before = stats["missing_before_interp"][col] * 100
        after = stats["missing_after"][col] * 100
        lines.append(f"{col:12s} | {before:12.2f}% | {after:11.2f}%")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.preprocess",
        description="Convert raw AQX_P_15 CSVs to hourly wide and cleaned tables.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name, help_text in (
        ("hourly", "Build <site>_hourly.csv from raw monthly CSVs (Issue #4)"),
        ("clean", "Clean <site>_hourly.csv into <site>_clean.csv (Issue #5)"),
        ("all", "Run both hourly and clean stages sequentially"),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("--site", default="板橋", help="Target station name")
        p.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR), help="Raw CSV directory")
        p.add_argument(
            "--processed-dir",
            default=str(DEFAULT_PROCESSED_DIR),
            help="Processed output directory",
        )
        p.add_argument("--start-time", default=None, help="Optional start timestamp")
        p.add_argument("--end-time", default=None, help="Optional end timestamp")
        p.add_argument(
            "--max-gap-hours",
            type=int,
            default=DEFAULT_MAX_GAP_HOURS,
            help="Maximum consecutive missing hours to linearly interpolate",
        )

    p_exp = sub.add_parser(
        "export-splits",
        help="Export train.parquet, val.parquet, test.parquet from cleaned station files",
    )
    p_exp.add_argument(
        "--sites",
        nargs="+",
        default=["板橋", "古亭", "忠明"],
        help="Station names to include in Parquet splits",
    )
    p_exp.add_argument(
        "--processed-dir",
        default=str(DEFAULT_PROCESSED_DIR),
        help="Processed directory containing <site>_clean.parquet/.csv",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "export-splits":
        paths = export_parquet_splits(
            sites=args.sites,
            processed_dir=args.processed_dir,
        )
        for split_name, path in paths.items():
            df_split = pd.read_parquet(path)
            print(f"Saved {split_name}: {path} ({len(df_split)} rows)")
        return 0

    if args.command in ("hourly", "all"):
        out_path, stats = save_hourly_table(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            site=args.site,
            start_time=args.start_time,
            end_time=args.end_time,
        )
        print(f"Saved hourly table: {out_path}")
        print(format_hourly_report(stats))

    if args.command in ("clean", "all"):
        out_path, stats = save_clean_table(
            site=args.site,
            processed_dir=args.processed_dir,
            max_gap_hours=args.max_gap_hours,
        )
        print(f"\nSaved clean table: {out_path}")
        print(format_clean_report(stats))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

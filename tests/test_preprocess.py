"""Unit tests for src/preprocess.py (Issues #4 & #5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    CLEAN_FEATURE_COLUMNS,
    HOURLY_RAW_COLUMNS,
    build_hourly_table,
    clean_hourly_table,
    save_clean_table,
    save_hourly_table,
)


def _write_synthetic_raw_csv(path: Path) -> None:
    cols = [
        "siteid",
        "sitename",
        "itemid",
        "itemname",
        "itemengname",
        "itemunit",
        "monitordate",
        *[f"monitorvalue{h:02d}" for h in range(24)],
    ]
    rows: list[dict[str, str]] = []
    # Write day 1 (YYYY-MM-DD) and day 3 (YYYY-MM-DD HH:MM:SS, as seen in older MOENV rows)
    # leaving day 2 missing to verify mixed date parsing and hourly reindexing.
    for date_str in ("2024-01-01", "2024-01-03 00:00:00"):
        for item in HOURLY_RAW_COLUMNS:
            row = {
                "siteid": "6",
                "sitename": "板橋",
                "itemid": "1",
                "itemname": item,
                "itemengname": item,
                "itemunit": "",
                "monitordate": date_str,
            }
            for h in range(24):
                row[f"monitorvalue{h:02d}"] = str(10.0 + h)
            if date_str == "2024-01-01" and item == "PM2.5":
                row["monitorvalue01"] = "#"
                row["monitorvalue02"] = "*"
                row["monitorvalue03"] = "x"
                row["monitorvalue04"] = ""
            rows.append(row)

    # Add a duplicate row for 2024-01-01 PM2.5 to verify deduplication.
    dup_row = dict(rows[0])
    dup_row["monitorvalue00"] = "99.0"
    rows.append(dup_row)

    # Add another station that must be ignored.
    other_row = dict(rows[0])
    other_row["sitename"] = "古亭"
    rows.append(other_row)

    pd.DataFrame(rows, columns=cols).to_csv(path, index=False, encoding="utf-8")


def test_build_hourly_table_continuous_and_marker_counts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_synthetic_raw_csv(raw_dir / "AQX_P_15_2024_01.csv")

    wide, stats = build_hourly_table(raw_dir=raw_dir, site="板橋")

    # 3 full days (Jan 1 00:00 .. Jan 3 23:00) = 72 continuous hours.
    assert len(wide) == 72
    assert wide.index.is_monotonic_increasing
    assert not wide.index.has_duplicates
    assert list(wide.columns) == list(HOURLY_RAW_COLUMNS)

    # Duplicate row resolved with last value.
    assert wide.loc[pd.Timestamp("2024-01-01 00:00:00"), "PM2.5"] == pytest.approx(99.0)
    assert stats["num_duplicates_resolved"] == 24

    # Non-numeric markers recorded (#, *, x, <empty> appear twice because of duplicate row).
    assert stats["marker_counts"]["#"] == 2
    assert stats["marker_counts"]["*"] == 2
    assert stats["marker_counts"]["x"] == 2
    assert stats["marker_counts"]["<empty>"] == 2

    # Jan 2 (24 hours) should be present in index as NaN.
    assert wide.loc[pd.Timestamp("2024-01-02 12:00:00")].isna().all()


def test_clean_hourly_table_outliers_wind_and_gap_threshold() -> None:
    idx = pd.date_range("2024-01-01 00:00:00", periods=15, freq="h", name="time")
    data = {col: np.full(15, 20.0, dtype=np.float64) for col in HOURLY_RAW_COLUMNS}
    data["WIND_DIREC"] = np.full(15, 350.0, dtype=np.float64)
    # 1-hour gap across 0/360 boundary: 350 -> NaN -> 10 should interpolate near 0 deg (cos ~ 1, sin ~ 0).
    data["WIND_DIREC"][2] = np.nan
    data["WIND_DIREC"][3] = 10.0

    # Outliers: negative PM2.5 and PM2.5 > 1000.
    data["PM2.5"][1] = -5.0
    data["PM2.5"][2] = 1500.0  # creates a 2-hour interior gap at indices 1,2 -> SHOULD interpolate

    # Long gap of 4 consecutive hours at indices 6,7,8,9 -> MUST remain NaN (not partially filled!).
    data["PM2.5"][6:10] = np.nan

    # Leading NaN at index 0 -> MUST remain NaN (no extrapolation).
    data["PM10"][0] = np.nan

    hourly_df = pd.DataFrame(data, index=idx)
    clean_df, stats = clean_hourly_table(hourly_df, max_gap_hours=3)

    assert list(clean_df.columns) == list(CLEAN_FEATURE_COLUMNS)
    assert "WIND_DIREC" not in clean_df.columns
    assert stats["outlier_counts"]["PM2.5"] == 2

    # 2-hour gap at indices 1..2 linearly interpolated between 20.0 and 20.0.
    assert clean_df["PM2.5"].iloc[1] == pytest.approx(20.0)
    assert clean_df["PM2.5"].iloc[2] == pytest.approx(20.0)

    # 4-hour gap at indices 6..9 MUST stay completely NaN.
    assert clean_df["PM2.5"].iloc[6:10].isna().all()

    # Leading NaN stays NaN.
    assert np.isnan(clean_df["PM10"].iloc[0])

    # Wind direction 350 -> NaN -> 10 interpolated in sin/cos space points ~North (sin ~ 0, cos > 0.98).
    assert clean_df["WIND_SIN"].iloc[2] == pytest.approx(0.0, abs=1e-6)
    assert clean_df["WIND_COS"].iloc[2] == pytest.approx(np.cos(np.deg2rad(10.0)), abs=1e-6)


def test_save_hourly_and_clean_roundtrip(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()
    _write_synthetic_raw_csv(raw_dir / "AQX_P_15_2024_01.csv")

    hourly_path, _ = save_hourly_table(raw_dir=raw_dir, processed_dir=proc_dir, site="板橋")
    assert hourly_path.exists()

    clean_path, clean_stats = save_clean_table(site="板橋", processed_dir=proc_dir)
    assert clean_path.exists()
    df_clean = pd.read_csv(clean_path, parse_dates=["time"], index_col="time")
    assert list(df_clean.columns) == list(CLEAN_FEATURE_COLUMNS)
    assert len(df_clean) == 72
    assert clean_stats["max_gap_hours"] == 3

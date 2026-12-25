"""Unit tests for src/dataset.py (Issue #6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataset import (
    FEATURE_SETS,
    SCALER_FILENAME,
    inverse_transform_pm25,
    load_dataset,
    load_scaler,
    load_test_windows,
    resolve_feature_columns,
    summarize_windows,
)
from src.preprocess import CLEAN_FEATURE_COLUMNS


def _write_clean_csv(
    data_dir: Path,
    *,
    num_hours: int = 200,
    site: str = "板橋",
    inject_long_gap_at: int | None = None,
) -> Path:
    idx = pd.date_range("2024-01-01 00:00:00", periods=num_hours, freq="h", name="time")
    rng = np.random.default_rng(42)
    # Give train / val / test noticeably different means to verify scaler only fits on train.
    t = np.arange(num_hours, dtype=np.float64)
    data: dict[str, np.ndarray] = {}
    for i, col in enumerate(CLEAN_FEATURE_COLUMNS):
        data[col] = (i + 1) * 10.0 + 0.5 * t + rng.normal(0.0, 1.0, size=num_hours)

    df = pd.DataFrame(data, index=idx)
    if inject_long_gap_at is not None:
        df.iloc[inject_long_gap_at : inject_long_gap_at + 4, 0] = np.nan

    out = data_dir / "processed" / f"{site}_clean.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index_label="time", date_format="%Y-%m-%d %H:%M:%S")
    return out


def test_load_dataset_shapes_dtypes_and_chronological_split(tmp_path: Path) -> None:
    _write_clean_csv(tmp_path, num_hours=200)
    # 70% = 140, 15% = 30, 15% = 30. With W=6, H=6:
    # train samples = 140 - 6 - 6 + 1 = 129
    # val samples   = 30 - 6 - 6 + 1 = 19
    # test samples  = 30 - 6 - 6 + 1 = 19
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_dataset(
        window=6,
        features="all",
        data_dir=tmp_path,
        auto_pull=False,
    )

    assert X_tr.shape == (129, 6, 11)
    assert y_tr.shape == (129, 6)
    assert X_va.shape == (19, 6, 11)
    assert y_va.shape == (19, 6)
    assert X_te.shape == (19, 6, 11)
    assert y_te.shape == (19, 6)

    for arr in (X_tr, y_tr, X_va, y_va, X_te, y_te):
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()


def test_scaler_fits_only_on_train_and_inverse_transforms_exactly(tmp_path: Path) -> None:
    csv_path = _write_clean_csv(tmp_path, num_hours=200)
    df = pd.read_csv(csv_path, parse_dates=["time"], index_col="time")

    X_tr, y_tr, _, _, _, y_te = load_dataset(
        window=6,
        features="all",
        data_dir=tmp_path,
        auto_pull=False,
    )
    scaler_path = tmp_path / "processed" / SCALER_FILENAME
    assert scaler_path.is_file()

    scaler = load_scaler(scaler_path)
    expected_train_pm25_mean = df["PM2.5"].iloc[:140].mean()
    expected_train_pm25_std = df["PM2.5"].iloc[:140].std(ddof=0)
    assert scaler.mean_[0] == pytest.approx(expected_train_pm25_mean, rel=1e-6)
    assert scaler.scale_[0] == pytest.approx(expected_train_pm25_std, rel=1e-6)

    # First test window starts at index 170, so y_te[0] corresponds to raw PM2.5[176:182].
    y_te_unscaled = inverse_transform_pm25(y_te, scaler=scaler)
    expected_y_te0 = df["PM2.5"].iloc[176:182].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(y_te_unscaled[0], expected_y_te0, rtol=1e-5, atol=1e-4)

    # Also verify no data leakage across boundary: last train target ends at index 139.
    y_tr_unscaled = inverse_transform_pm25(y_tr, scaler_path=scaler_path)
    expected_y_tr_last = df["PM2.5"].iloc[134:140].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(y_tr_unscaled[-1], expected_y_tr_last, rtol=1e-5, atol=1e-4)


def test_windows_overlapping_long_gap_are_skipped(tmp_path: Path) -> None:
    # Inject a 4-hour NaN gap inside train at indices 50..53.
    _write_clean_csv(tmp_path, num_hours=200, inject_long_gap_at=50)
    X_tr, y_tr, _, _, _, _ = load_dataset(
        window=6,
        features="all",
        data_dir=tmp_path,
        auto_pull=False,
    )
    # Without gap: 129 samples. A 4-hour NaN block at [50..53] invalidates any window
    # [s .. s+11] overlapping [50..53], i.e. s in [39..53] -> 15 windows skipped.
    assert X_tr.shape[0] == 129 - 15
    assert np.isfinite(X_tr).all()
    assert np.isfinite(y_tr).all()


def test_test_window_times_stay_aligned_after_missing_hours(tmp_path: Path) -> None:
    path = _write_clean_csv(tmp_path, num_hours=300, inject_long_gap_at=273)
    _, _, _, _, expected_x, expected_y = load_dataset(
        window=6, data_dir=tmp_path, auto_pull=False, save_fitted_scaler=False,
    )
    x, y, times, scaler = load_test_windows(window=6, data_dir=tmp_path, auto_pull=False)
    np.testing.assert_array_equal(x, expected_x)
    np.testing.assert_array_equal(y, expected_y)
    assert times.shape == y.shape
    assert (np.diff(times[:, 0]) > np.timedelta64(1, "h")).any()
    data = pd.read_csv(path, parse_dates=["time"], index_col="time")
    observed = np.asarray(data.loc[times.ravel(), "PM2.5"]).reshape(y.shape)
    np.testing.assert_allclose(inverse_transform_pm25(y, scaler), observed, atol=1e-4)
    assert not (tmp_path / "processed" / SCALER_FILENAME).exists()


def test_feature_presets_and_drop_features(tmp_path: Path) -> None:
    _write_clean_csv(tmp_path, num_hours=200)

    assert resolve_feature_columns("pm25_only") == ["PM2.5"]
    assert len(resolve_feature_columns("no_wind")) == 8
    assert len(resolve_feature_columns("no_rh")) == 10
    assert len(resolve_feature_columns("no_temp")) == 10
    assert len(resolve_feature_columns("no_other_pollutants")) == 6
    assert resolve_feature_columns("all", drop_features=["RH", "CO"]) == [
        c for c in CLEAN_FEATURE_COLUMNS if c not in ("RH", "CO")
    ]

    for preset, cols in FEATURE_SETS.items():
        X_tr, _, _, _, _, _ = load_dataset(
            window=6,
            features=preset,
            data_dir=tmp_path,
            auto_pull=False,
        )
        assert X_tr.shape == (129, 6, len(cols))


def test_auto_pull_invoked_when_local_clean_csv_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    called: list[str] = []

    def fake_pull_data(local_dir: str = "data", *, force: bool = False) -> str:
        called.append((local_dir, force))
        _write_clean_csv(Path(local_dir), num_hours=200)
        return local_dir

    monkeypatch.setattr("src.dataset.pull_data", fake_pull_data)

    X_tr, _, _, _, _, _ = load_dataset(window=6, data_dir=tmp_path, auto_pull=True)
    assert called == [(str(tmp_path), True)]
    assert X_tr.shape == (129, 6, 11)


def test_summarize_windows(tmp_path: Path) -> None:
    _write_clean_csv(tmp_path, num_hours=300)
    summary = summarize_windows(windows=(6, 12, 24), data_dir=tmp_path, auto_pull=False)
    assert set(summary.keys()) == {6, 12, 24}
    assert summary[6]["train"] > summary[12]["train"] > summary[24]["train"]


def test_load_dataset_reads_parquet_splits_and_filters_site(tmp_path: Path) -> None:
    from src.preprocess import export_parquet_splits

    _write_clean_csv(tmp_path, num_hours=200, site="板橋")
    _write_clean_csv(tmp_path, num_hours=200, site="古亭")
    paths = export_parquet_splits(
        sites=("板橋", "古亭"),
        processed_dir=tmp_path / "processed",
    )
    assert all(p.is_file() for p in paths.values())

    # Remove CSVs to guarantee load_dataset reads from Parquet splits.
    for csv_file in (tmp_path / "processed").glob("*_clean.csv"):
        csv_file.unlink()

    X_tr, y_tr, X_va, y_va, X_te, y_te = load_dataset(
        window=6,
        features="all",
        site="古亭",
        data_dir=tmp_path,
        auto_pull=False,
    )
    assert X_tr.shape == (129, 6, 11)
    assert X_va.shape == (19, 6, 11)
    assert X_te.shape == (19, 6, 11)
    assert y_tr.dtype == np.float32

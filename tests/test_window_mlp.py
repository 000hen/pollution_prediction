"""Unit tests for the MLP window comparison (Issue #8)."""

from __future__ import annotations

from pathlib import Path

from src import window_mlp
from src.evaluate import log_result


def _log(path: Path, window: int, seed: int, split: str, value: float, note: str | None = None) -> None:
    row = {"mae": value, "rmse": value, "r2": 1 - value}
    metrics = {"per_horizon": {h: row for h in range(1, 7)}, "avg": row}
    log_result(
        metrics, model="mlp", window=window, features="all",
        note=note or window_mlp.note_for(seed, split), csv_path=path,
    )


def test_note_matches_train_mlp_format() -> None:
    assert window_mlp.note_for(43, "val") == (
        "seed=43;layers=1;hidden=64;dropout=0.4;residual=True;lr=0.0001;batch=64;split=val"
    )


def test_missing_runs_skips_logged_and_other_configs(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    for seed in window_mlp.SEEDS:
        _log(path, 24, seed, "val", 0.5)
    _log(path, 24, 42, "test", 0.4)
    # 其他設定（例如關閉殘差）不算已跑過
    _log(path, 6, 42, "val", 0.9, note=window_mlp.note_for(42, "val").replace("True", "False"))

    missing = window_mlp.missing_runs(path)

    assert all(w != 24 for w, _, _ in missing)
    assert (6, 42, "val") in missing
    assert len(missing) == 8  # W=6、12 各 3 個 val + 1 個 test


def test_tables_average_val_seeds_and_pick_best_on_val(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    for window, values in ((6, (0.6, 0.8)), (12, (0.5, 0.5)), (24, (0.5, 0.7))):
        for seed, value in zip(window_mlp.SEEDS, values):
            _log(path, window, seed, "val", value)
    _log(path, 12, 42, "val", 0.9)  # 重複記錄只取第一筆
    # test 上 W=6 最好，但最佳視窗必須依 val 選
    for window, value in ((6, 0.1), (12, 0.3), (24, 0.2)):
        _log(path, window, 42, "test", value)

    df = window_mlp.load_results(path)
    val = window_mlp.val_table(df)

    assert round(val.loc[6, "avg"], 6) == 0.7
    assert val.loc[12, "n"] == 2 and val.loc[12, "max"] == 0.5
    text = window_mlp.to_markdown(df)
    assert "最佳視窗為 W=12" in text
    assert "| W=6 | " + " | ".join(["0.100"] * 7) + " |" in text

    window_mlp.plot_rmse(df, tmp_path / "plot.png")
    assert (tmp_path / "plot.png").stat().st_size > 0

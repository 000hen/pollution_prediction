"""Unit tests for MLP tuning (Issue #11)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import train_mlp, tune_mlp


def test_tuning_only_uses_val_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        train_mlp,
        "load_data",
        lambda window, features, fake: (train_mlp.fake_dataset(window, n=200), lambda y: y),
    )
    monkeypatch.setattr(
        tune_mlp, "GRID", {"layers": (1, 2), "hidden": (8,), "lr": (1e-3,), "dropout": (0.0,)}
    )
    monkeypatch.setattr(tune_mlp, "TOP_K", 1)
    monkeypatch.setattr(tune_mlp, "MAX_EPOCHS", 1)

    tune_mlp.main()
    text = Path("results/results.csv").read_text(encoding="utf-8")
    assert "split=test" not in text
    assert not Path("models").exists()
    assert len(tune_mlp.logged_scores()) == 2 + 2  # 2 組設定 + 第一名多跑 2 個種子
    assert "最佳設定" in capsys.readouterr().out

    tune_mlp.main()  # 重跑時全部跳過，不會重複寫入
    assert Path("results/results.csv").read_text(encoding="utf-8") == text

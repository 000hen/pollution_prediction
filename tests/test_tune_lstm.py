"""Unit tests for LSTM tuning (Issue #14)."""

from __future__ import annotations

from pathlib import Path

from src import train_lstm, tune_lstm


def test_tuning_only_uses_val_and_resumes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        train_lstm,
        "load_data",
        lambda window, features, fake: (train_lstm.fake_dataset(window, n=200), lambda y: y),
    )
    monkeypatch.setattr(tune_lstm, "HIDDEN", (4,))
    monkeypatch.setattr(tune_lstm, "MAX_EPOCHS", 1)

    best = tune_lstm.main()
    text = Path("results/results.csv").read_text(encoding="utf-8")
    scores = tune_lstm.logged_scores()
    assert len(scores) == 3 + 3  # 3 種架構 + 最佳架構的另外 3 組 lr / batch
    assert "split=test" not in text
    assert not Path("models").exists()
    best_note = min(scores, key=scores.get)
    assert f"layers={best['layers']};" in best_note
    assert f"lr={best['lr']};batch={best['batch-size']};" in best_note

    assert tune_lstm.main() == best  # 重跑時全部跳過，不會重複寫入
    assert Path("results/results.csv").read_text(encoding="utf-8") == text

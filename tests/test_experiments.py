"""Unit tests for the shared experiments and the single CLI entrypoint (Issue #36)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src import config, experiments
from src.__main__ import main
from src.dataset import FEATURE_SETS
from src.evaluate import read_results
from src.models.lstm import LSTMModel
from src.models.mlp import MLPModel
from src.training import train as fit

SMALL = {"hidden": 4, "epochs": 1, "batch_size": 16}


def rows(path: Path = Path("results/results.csv")) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        experiments, "load_data",
        lambda window, features, fake=False: (experiments.fake_dataset(window, n=200), lambda y: y),
    )


@pytest.fixture
def clean_csv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    data = pd.DataFrame(np.random.default_rng(42).uniform(1, 30, size=(400, 11)), columns=FEATURE_SETS["all"])
    data.insert(0, "time", pd.date_range("2023-01-01", periods=len(data), freq="h"))
    data.to_csv(processed / "板橋_clean.csv", index=False)


def test_training_batches_keep_time_order():
    x = np.arange(10, dtype=np.float32).reshape(10, 1, 1)
    y = np.zeros((10, 6), dtype=np.float32)
    model = LSTMModel(window=1, num_features=1, hidden=2)
    seen = []
    model.register_forward_pre_hook(
        lambda m, inputs: seen.extend(inputs[0][:, 0, 0].tolist()) if m.training else None
    )
    fit(model, x, y, x, y, lr=1e-3, batch_size=3, epochs=1, patience=1, device="cpu")
    assert seen == list(range(10))


def test_early_stopping_restores_best_weights():
    torch.manual_seed(42)
    x_tr, y_tr, x_va, y_va, _, _ = experiments.fake_dataset(window=6, n=300)
    model = MLPModel(window=6, num_features=11, hidden=128)
    history = fit(model, x_tr, y_tr, x_va, y_va, lr=1e-2, batch_size=32, epochs=200, patience=3, device="cpu")
    best = min(history["val"])
    assert len(history["val"]) == history["val"].index(best) + 1 + 3
    assert float(np.mean((model.predict(x_va) - y_va) ** 2)) == pytest.approx(best, rel=1e-4)


@pytest.mark.parametrize("name", ["mlp", "lstm", "gru"])
@pytest.mark.parametrize(("window", "split", "final"), [(24, "val", False), (24, "test", True), (6, "test", False)])
def test_train_logs_split_and_only_final_test_writes_models(clean_csv, tmp_path, name, window, split, final):
    experiments.train(name, split, window=window, **SMALL)

    logged = rows()
    assert len(logged) == 7
    assert all(r["model"] == name and r["window"] == str(window) for r in logged)
    assert logged[-1]["note"].startswith("seed=42;") and logged[-1]["note"].endswith(f";split={split}")
    assert float(logged[-1]["rmse"]) > 4
    assert (tmp_path / "models" / name).exists() == final
    loss = f"results/figures/loss_{name}.png" if final else f"results/checkpoints/{name}/w{window}_all_s42/loss.png"
    assert (tmp_path / loss).stat().st_size > 0


def test_fake_run_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["train", "--model", "mlp", "--fake", "--epochs", "1", "--split", "test"])
    main(["train", "--model", "persistence", "--fake"])
    assert not (tmp_path / "results" / "results.csv").exists()
    assert not (tmp_path / "models").exists()


def test_cli_overrides_final_setting(fake_data):
    main(["train", "--model", "lstm", "--hidden", "4", "--epochs", "1", "--no-residual", "--seed", "43"])
    assert rows()[-1]["note"] == "seed=43;layers=2;hidden=4;dropout=0.2;residual=False;lr=0.001;batch=128;split=val"


def test_baseline_logs_unscaled_pm25(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = experiments.fake_dataset(24, n=200)
    calls = []

    def load_dataset(window, features, *, scale):
        calls.append((window, features, scale))
        return data

    monkeypatch.setattr("src.dataset.load_dataset", load_dataset)
    experiments.train("moving_avg", "test", n=6)
    assert calls == [(24, "pm25_only", False)]
    assert {(r["model"], r["features"], r["note"]) for r in rows()} == {("moving_avg", "pm25_only", "n=6;split=test")}


def test_tune_uses_val_only_and_resumes(fake_data, monkeypatch):
    space = {"grid": {"layers": (1, 2), "hidden": (4,), "dropout": (0.0, 0.2)}, "then": {"lr": (1e-3, 3e-4)}}
    monkeypatch.setitem(config.SEARCH, "lstm", space)
    monkeypatch.setitem(config.FINAL, "lstm", config.FINAL["lstm"] | {"epochs": 1})

    best = experiments.tune("lstm")
    text = Path("results/results.csv").read_text(encoding="utf-8")
    assert len(experiments.logged("lstm", 24)) == 3 + 1
    assert "split=test" not in text
    assert not Path("models").exists()
    assert experiments.tune("lstm") == best
    assert Path("results/results.csv").read_text(encoding="utf-8") == text


def test_tune_reseeds_top_configs(fake_data, monkeypatch):
    monkeypatch.setitem(config.SEARCH, "mlp", {"grid": {"layers": (1, 2), "hidden": (4,)}, "reseed_top": 1})
    monkeypatch.setitem(config.FINAL, "mlp", config.FINAL["mlp"] | {"epochs": 1})
    experiments.tune("mlp")
    assert len(experiments.logged("mlp", 24)) == 2 + 2


def test_window_requires_final_test_then_fills_the_rest(fake_data, monkeypatch):
    monkeypatch.setitem(config.FINAL, "mlp", config.FINAL["mlp"] | SMALL)
    with pytest.raises(RuntimeError, match="final test"):
        experiments.window("mlp")

    experiments.train("mlp", "test")
    weights = Path("models/mlp/weights.pt").read_bytes()
    experiments.window("mlp")
    df = read_results()
    avg = df[df["horizon"] == "avg"]
    assert sorted(zip(avg["window"], avg["split"])) == sorted(
        [(w, "val") for w in config.WINDOWS for _ in config.SEEDS] + [(w, "test") for w in config.WINDOWS]
    )
    assert Path("results/figures/window_mlp.md").exists()
    assert Path("models/mlp/weights.pt").read_bytes() == weights


def test_ablation_tags_runs_and_keeps_final_model(fake_data, monkeypatch):
    monkeypatch.setitem(config.FINAL, "gru", config.FINAL["gru"] | SMALL)
    experiments.ablation("gru")
    df = read_results()
    assert set(df["experiment"]) == {"ablation"}
    assert set(df["split"]) == {"test"}
    assert len(df) == len(experiments.ABLATION_FEATURES) * len(config.SEEDS) * 7
    assert not Path("models").exists()
    assert Path("results/figures/ablation_gru.md").exists()

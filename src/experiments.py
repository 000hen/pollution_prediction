"""Train, tune, window, ablation and timing experiments shared by every model (Issue #36)."""

from __future__ import annotations

import platform
from itertools import product
from time import perf_counter
from typing import Any

import numpy as np
import torch

from src import config, plots
from src.evaluate import (
    DEFAULT_RESULTS_PATH,
    evaluate,
    format_metrics,
    format_note,
    log_result,
    read_results,
)
from src.models import MODELS
from src.models.baseline import MovingAverageForecaster, PersistenceForecaster
from src.training import train as fit

BASELINES = ("persistence", "moving_avg")
ABLATION_FEATURES = ("all", "pm25_only", "no_wind", "no_rh", "no_temp", "no_other_pollutants")


def fake_dataset(window: int, num_features: int = 11, n: int = 2000):
    """Standardized fake data whose target is the last PM2.5 value plus noise."""
    rng = np.random.default_rng(config.SEED)
    x = rng.normal(size=(n, window, num_features)).astype(np.float32)
    y = (np.repeat(x[:, -1, :1], 6, axis=1) + 0.1 * rng.normal(size=(n, 6))).astype(np.float32)
    a, b = int(n * 0.7), int(n * 0.85)
    return x[:a], y[:a], x[a:b], y[a:b], x[b:], y[b:]


def load_data(window: int, features: str, fake: bool = False):
    """Return the six standardized arrays and a function that converts PM2.5 back to μg/m³."""
    if fake:
        return fake_dataset(window), lambda y: y * 10.0 + 30.0
    from src.dataset import inverse_transform_pm25, load_dataset

    return load_dataset(window, features), inverse_transform_pm25


def train(
    name: str,
    split: str = "val",
    window: int | None = None,
    features: str = "all",
    seed: int = config.SEED,
    experiment: str | None = None,
    fake: bool = False,
    n: int = 3,
    **overrides: Any,
) -> dict[str, Any]:
    """Train one model (or evaluate one baseline) and log the chosen split to results.csv."""
    if name in BASELINES:
        return evaluate_baseline(name, split, window or 24, n, fake)

    params = config.FINAL[name] | {k: v for k, v in overrides.items() if v is not None}
    window = window or params["window"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    (x_train, y_train, x_val, y_val, x_test, y_test), to_ugm3 = load_data(window, features, fake)
    model = MODELS[name](
        window=window, num_features=x_train.shape[2], hidden=params["hidden"],
        layers=params["layers"], dropout=params["dropout"], residual=params["residual"],
    ).to(device)
    history = fit(
        model, x_train, y_train, x_val, y_val, lr=params["lr"], batch_size=params["batch_size"],
        epochs=params["epochs"], patience=params["patience"], device=device,
        batch_validation=name == "gru",  # keeps the RNG sequence behind the recorded GRU results
    )

    final = (
        split == "test" and not fake and experiment is None and seed == config.SEED
        and window == config.FINAL[name]["window"] and features == "all"
    )
    out_dir = (
        config.MODELS_DIR / name if final
        else config.CHECKPOINTS / name / f"w{window}_{features}_s{seed}"
    )
    model.save(out_dir, metadata={"features": features, "seed": seed, **params})
    plots.loss(history, config.FIGURES / f"loss_{name}.png" if final else out_dir / "loss.png", name)

    x_eval, y_eval = (x_val, y_val) if split == "val" else (x_test, y_test)
    metrics = evaluate(to_ugm3(y_eval), to_ugm3(model.predict(x_eval)))
    if not fake:
        log_result(
            metrics, model=name, window=window, features=features,
            note=format_note(seed, params, split, experiment),
        )
    print(format_metrics(metrics))
    print(f"model saved to {out_dir}")
    return metrics


def evaluate_baseline(name: str, split: str, window: int, n: int, fake: bool) -> dict[str, Any]:
    model = PersistenceForecaster() if name == "persistence" else MovingAverageForecaster(n)
    if fake:
        data = fake_dataset(window)
    else:
        from src.dataset import load_dataset

        data = load_dataset(window, "pm25_only", scale=False)
    x, y = (data[2], data[3]) if split == "val" else (data[4], data[5])
    metrics = evaluate(y, model.predict(x[:, :, :1]))
    if not fake:
        log_result(
            metrics, model=model.name, window=window, features="pm25_only",
            note=f"n={model.n};split={split}",
        )
    print(format_metrics(metrics))
    return metrics


def logged(name: str, window: int, features: str = "all") -> dict[str, float]:
    """``{note: average RMSE}`` of the runs already in results.csv."""
    if not DEFAULT_RESULTS_PATH.exists():
        return {}
    df = read_results()
    df = df[
        (df["model"] == name) & (df["window"] == window)
        & (df["features"] == features) & (df["horizon"] == "avg")
    ]
    return dict(zip(df["note"], df["rmse"].astype(float)))


def grid(space: dict[str, tuple]) -> list[dict[str, Any]]:
    return [dict(zip(space, values)) for values in product(*space.values())]


def tune(name: str) -> dict[str, Any]:
    """Search ``config.SEARCH[name]`` on val only; runs already logged are reused."""
    space = config.SEARCH[name]
    base = config.FINAL[name] | {k: v[0] for k, v in space.get("then", {}).items()}
    window = base["window"]

    def score(params: dict[str, Any], seed: int = config.SEED) -> float:
        key = format_note(seed, params, "val")
        if key not in logged(name, window):
            train(name, "val", seed=seed, **params)
        return logged(name, window)[key]

    candidates = [
        base | p for p in grid(space["grid"])
        if name == "mlp" or p["layers"] > 1 or p["dropout"] == 0
    ]
    best = min(candidates, key=score)
    if "then" in space:
        best = min([best | p for p in grid(space["then"])], key=score)
    if "reseed_top" in space:
        top = sorted(candidates, key=score)[: space["reseed_top"]]
        best = min(top, key=lambda p: np.mean([score(p, seed) for seed in config.SEEDS]))
    searched = {**space["grid"], **space.get("then", {})}
    print(f"best: { {k: best[k] for k in searched} }")
    return best


def window(name: str) -> None:
    """Compare W = 6 / 12 / 24 with the final setting: val with three seeds, test with seed 42."""
    params = config.FINAL[name]
    for w in config.WINDOWS:
        runs = [(seed, "val") for seed in config.SEEDS] + [(config.SEED, "test")]
        for seed, split in runs:
            if format_note(seed, params, split) in logged(name, w):
                continue
            if w == params["window"] and split == "test":
                raise RuntimeError(f"run the final test first: python -m src train --model {name} --split test")
            train(name, split, window=w, seed=seed)
    plots.window(name)


def ablation(name: str) -> None:
    """Drop feature groups one at a time; each group is trained with three seeds and tested once."""
    params = config.FINAL[name]
    for features in ABLATION_FEATURES:
        for seed in config.SEEDS:
            if format_note(seed, params, "test", "ablation") not in logged(name, params["window"], features):
                train(name, "test", features=features, seed=seed, experiment="ablation")
    plots.ablation(name)


def benchmark(threads: int = 2) -> None:
    """Time LSTM and GRU training with their final settings on the same CPU (Issue #17)."""
    from src.dataset import load_dataset

    x_train, y_train, x_val, y_val, _, _ = load_dataset(24, "all", save_fitted_scaler=False)
    torch.set_num_threads(threads)
    timings = {}
    for name in ("lstm", "gru"):
        params = config.FINAL[name]
        torch.manual_seed(config.SEED)
        model = MODELS[name](
            window=params["window"], num_features=x_train.shape[2], hidden=params["hidden"],
            layers=params["layers"], dropout=params["dropout"], residual=params["residual"],
        )
        started = perf_counter()
        history = fit(
            model, x_train, y_train, x_val, y_val, lr=params["lr"], batch_size=params["batch_size"],
            epochs=params["epochs"], patience=params["patience"], device="cpu",
            batch_validation=name == "gru",
        )
        timings[name] = (model.count_parameters(), perf_counter() - started, len(history["val"]))
    plots.compare_lstm_gru(timings, f"{platform.machine()} CPU、PyTorch {torch.__version__}、{threads} 個執行緒")

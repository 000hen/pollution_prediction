"""Run Issue #18 with the saved Issue #16 GRU settings and three fixed seeds.

Usage: uv run python -m src.run_gru_ablation --workers 4
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from src.dataset import SCALER_FILENAME, inverse_transform_pm25, load_dataset, load_scaler
from src.evaluate import DEFAULT_RESULTS_PATH, NUM_HORIZONS, evaluate, log_result
from src.hub import pull_model
from src.models.gru import GRUModel
from src.training import train


SEEDS = (42, 43, 44)
GROUPS = {
    "all": ("全部特徵", "All features"),
    "pm25_only": ("僅 PM2.5 歷史", "PM2.5 only"),
    "no_wind": ("移除風速及風向", "Without wind"),
    "no_rh": ("移除濕度", "Without humidity"),
    "no_temp": ("移除溫度", "Without temperature"),
    "no_other_pollutants": ("移除其他污染物", "Without other pollutants"),
}
EXPERIMENT = "experiment=ablation"
HORIZONS = {str(horizon) for horizon in range(1, NUM_HORIZONS + 1)} | {"avg"}


def run_trial(features, seed, params, metadata, data_dir, scaler):
    """Fit one model and evaluate the restored checkpoint once, without saving weights."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x_train, y_train, x_val, y_val, x_test, y_test = load_dataset(
        window=params["window"], features=features, site=metadata["site"],
        data_dir=data_dir, auto_pull=False, save_fitted_scaler=False,
    )
    model = GRUModel(**(params | {"num_features": x_train.shape[2]}))
    print(f"Training {features}, seed {seed}", flush=True)
    train(
        model, x_train, y_train, x_val, y_val, lr=metadata["lr"],
        batch_size=metadata["batch_size"], epochs=metadata["max_epochs"],
        patience=metadata["patience"], device="cpu",
    )
    return evaluate(
        inverse_transform_pm25(y_test, scaler),
        inverse_transform_pm25(model.predict(x_test), scaler),
    )


def trial_notes(params, metadata):
    settings = (
        f"site={metadata['site']};layers={params['layers']};hidden={params['hidden']};"
        f"dropout={params['dropout']};residual={params['residual']};lr={metadata['lr']};"
        f"batch={metadata['batch_size']};epochs={metadata['max_epochs']};"
        f"patience={metadata['patience']};split=test;{EXPERIMENT}"
    )
    return {seed: f"seed={seed};{settings}" for seed in SEEDS}


def logged_scores(path: Path, window: int, notes):
    """Return completed trials only. Require a full seven-row result per trial."""
    if not path.exists():
        return {}
    seeds = {note: seed for seed, note in notes.items()}
    trials: dict[tuple[str, int], dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["model"] != "gru" or row["window"] != str(window) or row["features"] not in GROUPS:
                continue
            if row["note"] not in seeds:
                continue
            key = (row["features"], seeds[row["note"]])
            horizons = trials.setdefault(key, {})
            if row["horizon"] in horizons:
                raise ValueError(f"Duplicate horizon in #18 result for {key}")
            horizons[row["horizon"]] = float(row["rmse"])

    for key, horizons in trials.items():
        if set(horizons) != HORIZONS:
            raise ValueError(f"Incomplete #18 CSV result for {key}; restore its seven rows before resuming")
    return {key: horizons["avg"] for key, horizons in trials.items()}


def write_summary(scores, params, metadata, figures: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figures.mkdir(parents=True, exist_ok=True)
    control = np.array([scores["all", seed] for seed in SEEDS])
    changes = {}
    deviations = []
    lines = [
        "# GRU 特徵消融（Issue #18）",
        "",
        f"{metadata['site']}站、{params['window']} 小時視窗，使用 #16 的 GRU 最佳設定。"
        f"模型為 {params['layers']} 層、hidden {params['hidden']}、dropout {params['dropout']}、"
        f"殘差預測 {params['residual']}、LR {metadata['lr']}、batch {metadata['batch_size']}，"
        f"最多 {metadata['max_epochs']} epochs、patience {metadata['patience']}。",
        "六組均保留相同的資料切分與有效視窗，各用種子 42、43、44 從頭訓練。"
        "使用驗證 MSE 選 checkpoint，然後對各組各種子的測試集評估一次。",
        "",
        "| 特徵組 | 種子 42 | 種子 43 | 種子 44 | 平均 RMSE | 相對對照組 ΔRMSE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for features, (label, _) in GROUPS.items():
        values = np.array([scores[features, seed] for seed in SEEDS])
        paired = values - control
        changes[features] = paired.mean()
        deviations.append(paired.std(ddof=1))
        seed_cells = " | ".join(f"{value:.4f}" for value in values)
        lines.append(f"| {label} | {seed_cells} | {values.mean():.4f} | {paired.mean():+.4f} |")

    removal_groups = [name for name in GROUPS if name.startswith("no_")]
    biggest = max(removal_groups, key=changes.__getitem__)
    smallest = min(removal_groups, key=lambda name: abs(changes[name]))
    lines.extend([
        "",
        "RMSE 與 ΔRMSE 的單位為 μg/m³。ΔRMSE 先和同種子的全特徵對照配對取差，再取三種子平均。"
        "正值表示誤差增加。圖中的誤差線為三個配對差的樣本標準差。",
        "",
        "## 結論",
        "",
        f"僅保留 PM2.5 歷史時，ΔRMSE 為 {changes['pm25_only']:+.4f} μg/m³。"
        f"在逐組移除的實驗中，{GROUPS[biggest][0]}的 ΔRMSE 最高（{changes[biggest]:+.4f} μg/m³），"
        f"{GROUPS[smallest][0]}的 ΔRMSE 最接近零（{changes[smallest]:+.4f} μg/m³）。"
        "這些差異反映本次測站、模型與三個種子的結果。",
        "",
    ])
    (figures / "gru_ablation.md").write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8.4, 4.3), layout="constrained")
    ax.barh(
        [label for _, label in GROUPS.values()], list(changes.values()), xerr=deviations,
        color=["#aeb9c1" if name == "all" else "#2e6685" for name in GROUPS], capsize=4,
    )
    ax.invert_yaxis()
    ax.axvline(0, color="#525252", linewidth=1)
    ax.set(xlabel="Change in test RMSE (μg/m³)", title="GRU feature ablation · mean across three seeds")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(figures / "gru_ablation.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    config = Path(pull_model("gru", local_dir=str(args.models))) / "config.json"
    payload = json.loads(config.read_text(encoding="utf-8"))
    params, metadata = payload["params"], payload["metadata"]
    notes = trial_notes(params, metadata)
    scores = logged_scores(args.results, params["window"], notes)
    pending = [(features, seed) for features in GROUPS for seed in SEEDS if (features, seed) not in scores]
    if pending:
        load_dataset(window=params["window"], site=metadata["site"], data_dir=args.data_dir)
        scaler = load_scaler(args.data_dir / "processed" / SCALER_FILENAME)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            jobs = {
                pool.submit(run_trial, features, seed, params, metadata, args.data_dir, scaler): (features, seed)
                for features, seed in pending
            }
            for job in as_completed(jobs):
                features, seed = jobs[job]
                result = job.result()
                log_result(
                    result, model="gru", window=params["window"], features=features,
                    note=notes[seed], csv_path=args.results,
                )
                print(f"Recorded {features}, seed {seed}: RMSE {result['avg']['rmse']:.4f}", flush=True)

    scores = logged_scores(args.results, params["window"], notes)
    write_summary(scores, params, metadata, args.figures)


if __name__ == "__main__":
    main()

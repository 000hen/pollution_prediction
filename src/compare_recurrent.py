"""Generate the GRU/LSTM comparison for Issue #17.

Run with ``uv run python -m src.compare_recurrent``. Test scores come from the
official results CSV. The CPU timing runs use only training and validation data.
"""

import argparse
import csv
import platform
from pathlib import Path
from time import perf_counter

import matplotlib
import torch

from src.dataset import load_dataset
from src.evaluate import DEFAULT_RESULTS_PATH, NUM_HORIZONS
from src.models.gru import GRUModel
from src.models.lstm import LSTMModel
from src.training import train

matplotlib.use("Agg")
from matplotlib import pyplot as plt


MODELS = {"lstm": LSTMModel, "gru": GRUModel}
SITE = "板橋"
WINDOW = 24
FEATURES = "all"
SEED = 42
EPOCHS = 15
PATIENCE = 5
HORIZONS = [str(i) for i in range(1, NUM_HORIZONS + 1)] + ["avg"]
METRICS = {"mae": "MAE (μg/m³)", "rmse": "RMSE (μg/m³)", "r2": "R²"}


def read_final_results(path: Path) -> dict[str, dict[str, dict[str, str]]]:
    """Require exactly one complete test run per model for the comparison protocol."""
    results: dict[str, dict[str, dict[str, str]]] = {name: {} for name in MODELS}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            name = row["model"]
            if name not in results or row["window"] != str(WINDOW) or row["features"] != FEATURES:
                continue
            if f"seed={SEED}" not in row["note"].split(";") or not row["note"].endswith(";split=test"):
                continue
            horizon = row["horizon"]
            if horizon in results[name]:
                raise ValueError(f"Multiple final {name.upper()} results for horizon {horizon}")
            results[name][horizon] = row

    for name, rows in results.items():
        if set(rows) != set(HORIZONS) or len({row["note"] for row in rows.values()}) != 1:
            raise ValueError(f"Expected one complete final {name.upper()} test run in {path}")
    return results


def benchmark(results, data_dir: Path, threads: int) -> dict[str, tuple[int, float, int]]:
    """Return (parameters, seconds, epochs run) for each official configuration."""
    x_train, y_train, x_val, y_val, _, _ = load_dataset(
        window=WINDOW, features=FEATURES, site=SITE, data_dir=data_dir,
        auto_pull=False, save_fitted_scaler=False,
    )
    torch.set_num_threads(threads)
    timings = {}
    for name, model_type in MODELS.items():
        note = results[name]["avg"]["note"]
        settings = dict(field.split("=", 1) for field in note.split(";"))
        torch.manual_seed(SEED)
        model = model_type(
            window=WINDOW,
            num_features=x_train.shape[2],
            hidden=int(settings["hidden"]),
            layers=int(settings["layers"]),
            dropout=float(settings["dropout"]),
            residual=settings["residual"] == "True",
        )
        print(f"Benchmarking {name.upper()} on CPU ({threads} threads)", flush=True)
        started = perf_counter()
        history = train(
            model, x_train, y_train, x_val, y_val,
            lr=float(settings["lr"]), batch_size=int(settings["batch"]),
            epochs=EPOCHS, patience=PATIENCE, device="cpu", batch_validation=name == "gru",
        )
        timings[name] = (model.count_parameters(), perf_counter() - started, len(history["val"]))
    return timings


def write_table(results, timings, threads: int, path: Path) -> None:
    lines = [
        "# GRU 與 LSTM 比較（Issue #17）",
        "",
        "使用板橋站 2023–2025 年資料、24 小時視窗、全部 11 欄特徵與種子 42。",
        "測試指標取自 `results/results.csv` 的正式評估紀錄。MAE 與 RMSE 的單位為 μg/m³。",
        "",
        "| 時距 | LSTM MAE | GRU MAE | LSTM RMSE | GRU RMSE | LSTM R² | GRU R² |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in HORIZONS:
        label = "平均" if horizon == "avg" else f"{horizon}h"
        scores = [results[model][horizon][metric] for metric in METRICS for model in MODELS]
        lines.append(f"| {label} | " + " | ".join(scores) + " |")

    lines.extend([
        "",
        "## 參數量與訓練時間",
        "",
        f"在同一台 {platform.machine()} CPU、PyTorch {torch.__version__}、{threads} 個執行緒下，"
        f"各以最佳設定訓練一次，最多 {EPOCHS} 個 epochs，patience {PATIENCE}。"
        "計時包含訓練、每個 epoch 的驗證與還原最佳 checkpoint，資料載入與測試集推論在計時之外。",
        "",
        "| 模型 | 參數量 | 執行 epochs | 訓練與驗證總秒數 | 平均每 epoch 秒數 |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, (parameters, seconds, epochs) in timings.items():
        lines.append(
            f"| {name.upper()} | {parameters:,} | {epochs} | {seconds:.2f} | {seconds / epochs:.2f} |"
        )

    lstm_rmse = float(results["lstm"]["avg"]["rmse"])
    gru_rmse = float(results["gru"]["avg"]["rmse"])
    lstm_parameters, lstm_seconds, _ = timings["lstm"]
    gru_parameters, gru_seconds, _ = timings["gru"]
    lower = "GRU" if gru_rmse < lstm_rmse else "LSTM"
    rmse_difference = abs(lstm_rmse - gru_rmse)
    faster = "GRU" if gru_seconds < lstm_seconds else "LSTM"
    lines.extend([
        "",
        "## 結論",
        "",
        f"{lower} 的測試集平均 RMSE 較低，差距為 {rmse_difference:.4f} μg/m³。"
        f"GRU 的參數量是 LSTM 的 {100 * gru_parameters / lstm_parameters:.1f}%。"
        f"同機單次量測中，{faster} 的訓練與驗證總時間較短（GRU {gru_seconds:.2f} 秒、"
        f"LSTM {lstm_seconds:.2f} 秒）。"
        "兩個模型的 hidden size、批次大小及驗證方式有差異，且各只跑一個種子，"
        "因此這組結果僅適用於本次選定的設定。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_metrics(results, path: Path) -> None:
    steps = range(1, NUM_HORIZONS + 1)
    fig, axes = plt.subplots(1, len(METRICS), figsize=(10, 3.6), layout="constrained")
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        for name, color, marker in (("lstm", "#355C9A", "o"), ("gru", "#AB4C24", "s")):
            scores = [float(results[name][str(step)][metric]) for step in steps]
            ax.plot(steps, scores, label=name.upper(), color=color, marker=marker)
        ax.set(xlabel="Forecast horizon (hours)", ylabel=label, xticks=steps)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Banqiao test set · 24-hour input window")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    results = read_final_results(args.results)
    timings = benchmark(results, args.data_dir, args.threads)
    args.figures.mkdir(parents=True, exist_ok=True)
    write_table(results, timings, args.threads, args.figures / "gru_vs_lstm.md")
    plot_metrics(results, args.figures / "gru_vs_lstm.png")


if __name__ == "__main__":
    main()

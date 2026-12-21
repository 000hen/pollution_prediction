"""Comparison tables and figures written to results/figures (Issue #36).

``python -m src plots`` regenerates every figure that only needs results/results.csv.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src import config
from src.evaluate import DEFAULT_RESULTS_PATH, format_note, read_results

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = {"mae": "MAE (μg/m³)", "rmse": "RMSE (μg/m³)", "r2": "R²"}
BASELINES = ("persistence", "moving_avg")
COLORS = {"Persistence": "#f47230", "MLP": "#257de0", "LSTM": "#8e44ad", "GRU": "#AB4C24"}


def load(models: tuple[str, ...], path: Path = DEFAULT_RESULTS_PATH) -> pd.DataFrame:
    """Rows at W=24 without an experiment tag, with a display ``label``."""
    df = read_results(path)
    df = df[
        df["model"].isin(models) & (df["window"] == 24) & (df["experiment"].isna())
        & ((df["features"] == "all") | df["model"].isin(BASELINES))
    ].copy()
    for metric in METRICS:
        df[metric] = df[metric].astype(float)
    df["label"] = df["model"].map(config.LABELS)
    is_ma = df["model"] == "moving_avg"
    df.loc[is_ma, "label"] = "Moving avg " + df.loc[is_ma, "note"].str.extract(r"^n=(\d+)")[0] + "h"
    return df


def test_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Test split: one row per method, one column per horizon; duplicated test runs raise."""
    test = df[df["split"] == "test"]
    if test.duplicated(["label", "horizon"]).any():
        raise ValueError("results.csv 有重複的 test 結果，請先確認要用哪一筆")
    table = test.pivot(index="label", columns="horizon", values=metric)[config.HORIZONS + ["avg"]]
    return table.sort_values("avg", ascending=metric == "r2")


def best_baseline(df: pd.DataFrame, models: tuple[str, ...] = BASELINES) -> str:
    """Pick the baseline by val average RMSE, never by test."""
    rows = df[df["model"].isin(models) & (df["split"] == "val") & (df["horizon"] == "avg")]
    return rows.loc[rows["rmse"].idxmin(), "label"]


def metric_tables(df: pd.DataFrame) -> list[str]:
    lines = []
    for metric, title in METRICS.items():
        lines += ["", f"## {title}", "", "| 方法 | 1h | 2h | 3h | 4h | 5h | 6h | 平均 |", "|---" * 8 + "|"]
        lines += [
            f"| {label} | " + " | ".join(f"{v:.3f}" for v in row) + " |"
            for label, row in test_table(df, metric).iterrows()
        ]
    return lines


def plot_rmse(df: pd.DataFrame, labels: list[str], path: Path) -> None:
    table = test_table(df, "rmse")[config.HORIZONS]
    markers = ["s", "o", "D", "^"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = [int(h) for h in config.HORIZONS]
    for i, label in enumerate(labels):
        y = table.loc[label]
        color = COLORS.get(label, "#00b894")
        ax.plot(x, y, color=color, marker=markers[i % len(markers)], markersize=7, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.2, label=label)
        ax.annotate(f"{label} {y.iloc[-1]:.2f}", (x[-1], y.iloc[-1]), xytext=(9, 7 * (i % 3 - 1)),
                    textcoords="offset points", va="center", fontsize=9, color="#191919")
    ax.set_title("Test RMSE by forecast horizon (lower is better)", loc="left", color="#191919")
    ax.set_xlabel("Forecast horizon (hours)", color="#666666")
    ax.set_ylabel("RMSE (μg/m³)", color="#666666")
    ax.set_xlim(0.8, 7.6)
    ax.set_xticks(x)
    ax.tick_params(colors="#666666", length=0)
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(frameon=False, loc="upper left", labelcolor="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write(name: str, text: str) -> Path:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES / f"{name}.md"
    path.write_text(text, encoding="utf-8")
    print(text)
    return path


def compare_baseline_mlp(path: Path = DEFAULT_RESULTS_PATH) -> None:
    """Issue #12."""
    df = load((*BASELINES, "mlp"), path)
    write("compare_baseline_mlp", "\n".join(["# MLP 與 baseline 比較（test 集，W=24）", *metric_tables(df), ""]))
    plot_rmse(df, ["Persistence", "MLP", best_baseline(df, ("moving_avg",))],
              config.FIGURES / "compare_baseline_mlp.png")


def val_seed_table(df: pd.DataFrame) -> pd.DataFrame:
    """Val average RMSE across seeds for the configuration that was tested."""
    avg = df[df["horizon"] == "avg"]
    rows = {}
    for label in ("LSTM", "MLP"):
        runs = avg[avg["label"] == label]
        tested = runs.loc[runs["split"] == "test", "config"].iloc[0]
        variants = {label: tested}
        if label == "LSTM":
            variants["LSTM（關閉殘差）"] = tested.replace("residual=True", "residual=False")
        for name, wanted in variants.items():
            val = runs[(runs["split"] == "val") & (runs["config"] == wanted)].drop_duplicates("seed")
            if not val.empty:
                rows[name] = {"n": len(val), "mean": val["rmse"].mean(),
                              "min": val["rmse"].min(), "max": val["rmse"].max()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["n", "mean", "min", "max"])


def compare_mlp_lstm(path: Path = DEFAULT_RESULTS_PATH) -> None:
    """Issue #15."""
    df = load((*BASELINES, "mlp", "lstm"), path)
    rmse = test_table(df, "rmse")
    change = (rmse.loc["LSTM"] / rmse.loc["MLP"] - 1) * 100
    lines = [
        "# LSTM、MLP 與 baseline 比較（test 集，W=24）", *metric_tables(df), "",
        "## LSTM 相對 MLP 的 RMSE 變化（負值代表 LSTM 較好）", "",
        "| 1h | 2h | 3h | 4h | 5h | 6h | 平均 |", "|---" * 7 + "|",
        "| " + " | ".join(f"{v:+.1f}%" for v in change) + " |", "",
        "## val 集跨種子的平均 RMSE（μg/m³）", "",
        "| 方法 | 種子數 | 平均 | 最小 | 最大 |", "|---" * 5 + "|",
        *(
            f"| {name} | {row['n']:.0f} | {row['mean']:.3f} | {row['min']:.3f} | {row['max']:.3f} |"
            for name, row in val_seed_table(df).iterrows()
        ),
        "",
    ]
    write("compare_mlp_lstm", "\n".join(lines))
    plot_rmse(df, [best_baseline(df), "MLP", "LSTM"], config.FIGURES / "compare_mlp_lstm.png")


def compare_lstm_gru(timings: dict[str, tuple[int, float, int]], machine: str,
                     path: Path = DEFAULT_RESULTS_PATH) -> None:
    """Issue #17: final test metrics plus parameters and training time from ``experiments.benchmark``."""
    df = load(("lstm", "gru"), path)
    test = df[df["split"] == "test"].set_index(["model", "horizon"])
    rmse = {m: test.loc[(m, "avg"), "rmse"] for m in ("lstm", "gru")}
    lower = "GRU" if rmse["gru"] < rmse["lstm"] else "LSTM"
    faster = "GRU" if timings["gru"][1] < timings["lstm"][1] else "LSTM"
    epochs, patience = config.FINAL["lstm"]["epochs"], config.FINAL["lstm"]["patience"]
    lines = [
        "# GRU 與 LSTM 比較（Issue #17）", "",
        "使用板橋站 2023–2025 年資料、24 小時視窗、全部 11 欄特徵與種子 42。",
        "測試指標取自 `results/results.csv` 的正式評估紀錄。MAE 與 RMSE 的單位為 μg/m³。", "",
        "| 時距 | LSTM MAE | GRU MAE | LSTM RMSE | GRU RMSE | LSTM R² | GRU R² |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in [*config.HORIZONS, "avg"]:
        label = "平均" if horizon == "avg" else f"{horizon}h"
        scores = [f"{test.loc[(m, horizon), metric]:.4f}" for metric in METRICS for m in ("lstm", "gru")]
        lines.append(f"| {label} | " + " | ".join(scores) + " |")
    lines += [
        "", "## 參數量與訓練時間", "",
        f"在同一台 {machine}下，各以最佳設定訓練一次，最多 {epochs} 個 epochs，patience {patience}。"
        "計時包含訓練、每個 epoch 的驗證與還原最佳 checkpoint，資料載入與測試集推論在計時之外。", "",
        "| 模型 | 參數量 | 執行 epochs | 訓練與驗證總秒數 | 平均每 epoch 秒數 |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {name.upper()} | {p:,} | {n} | {seconds:.2f} | {seconds / n:.2f} |"
            for name, (p, seconds, n) in timings.items()
        ),
        "", "## 結論", "",
        f"{lower} 的測試集平均 RMSE 較低，差距為 {abs(rmse['lstm'] - rmse['gru']):.4f} μg/m³。"
        f"GRU 的參數量是 LSTM 的 {100 * timings['gru'][0] / timings['lstm'][0]:.1f}%。"
        f"同機單次量測中，{faster} 的訓練與驗證總時間較短（GRU {timings['gru'][1]:.2f} 秒、"
        f"LSTM {timings['lstm'][1]:.2f} 秒）。"
        "兩個模型的 hidden size、批次大小及驗證方式有差異，且各只跑一個種子，因此這組結果僅適用於本次選定的設定。",
        "",
    ]
    write("compare_lstm_gru", "\n".join(lines))

    fig, axes = plt.subplots(1, len(METRICS), figsize=(10, 3.6), layout="constrained")
    steps = [int(h) for h in config.HORIZONS]
    for ax, (metric, label) in zip(axes, METRICS.items()):
        for name in ("lstm", "gru"):
            ax.plot(steps, [test.loc[(name, h), metric] for h in config.HORIZONS],
                    label=name.upper(), color=COLORS[config.LABELS[name]], marker="o")
        ax.set(xlabel="Forecast horizon (hours)", ylabel=label, xticks=steps)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Banqiao test set · 24-hour input window")
    fig.savefig(config.FIGURES / "compare_lstm_gru.png", dpi=160)
    plt.close(fig)


def window_runs(name: str, path: Path = DEFAULT_RESULTS_PATH) -> pd.DataFrame:
    """Final-setting runs of ``name`` with every window, one row per (window, seed, split, horizon)."""
    df = read_results(path)
    final = format_note(0, config.FINAL[name], "val").split(";", 1)[1].rsplit(";", 1)[0]
    df = df[(df["model"] == name) & (df["features"] == "all") & df["experiment"].isna() & (df["config"] == final)]
    df = df.assign(rmse=df["rmse"].astype(float))
    return df.drop_duplicates(["window", "seed", "split", "horizon"])


def window(name: str, path: Path = DEFAULT_RESULTS_PATH) -> None:
    """Issue #8."""
    df = window_runs(name, path)
    val = df[df["split"] == "val"]
    val_table = val.pivot_table(index="window", columns="horizon", values="rmse", aggfunc="mean")
    val_table = val_table[config.HORIZONS + ["avg"]]
    spread = val[val["horizon"] == "avg"].groupby("window")["rmse"].agg(["count", "min", "max"])
    test = df[df["split"] == "test"].pivot(index="window", columns="horizon", values="rmse")
    test = test[config.HORIZONS + ["avg"]]

    p, label = config.FINAL[name], config.LABELS[name]
    header = ["| 視窗 | " + " | ".join(f"{h}h" for h in config.HORIZONS) + " | 平均 |", "|---" * 8 + "|"]

    def rows(table: pd.DataFrame) -> list[str]:
        return [f"| W={w} | " + " | ".join(f"{v:.3f}" for v in table.loc[w]) + " |" for w in table.index]

    lines = [
        f"# {label} 輸入視窗長度比較（#8）", "",
        f"固定最終設定（{p['layers']} 層、hidden {p['hidden']}、dropout {p['dropout']}、lr {p['lr']}、"
        f"batch {p['batch_size']}、殘差），只改視窗長度。單位 μg/m³，越低越好。", "",
        "## val 集 RMSE（種子 42、43、44 平均）", "", *header, *rows(val_table), "",
        "| 視窗 | 種子數 | 平均 | 最小 | 最大 |", "|---|---|---|---|---|",
        *(
            f"| W={w} | {int(spread.loc[w, 'count'])} | {val_table.loc[w, 'avg']:.3f} | "
            f"{spread.loc[w, 'min']:.3f} | {spread.loc[w, 'max']:.3f} |"
            for w in val_table.index
        ),
        "", f"依 val 平均 RMSE，最佳視窗為 W={val_table['avg'].idxmin()}。", "",
        "## test 集 RMSE（種子 42）", "", *header, *rows(test), "",
        "不同視窗的樣本數略有不同：視窗越短，因缺值被跳過的樣本越少，每個切分開頭也多出 W 之差的小時數。",
    ]
    write(f"window_{name}", "\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    x = [int(h) for h in config.HORIZONS]
    for ax, (title, table) in zip(axes, (("val (mean of 3 seeds)", val_table), ("test (seed 42)", test))):
        for w in table.index:
            ax.plot(x, table.loc[w, config.HORIZONS], marker="o", label=f"W={w}")
        ax.set(title=title, xlabel="horizon (h)", ylabel="RMSE (μg/m³)", xticks=x)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{label}: input window length")
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"window_{name}.png", dpi=150)
    plt.close(fig)


ABLATION_LABELS = {
    "all": ("全部特徵", "All features"),
    "pm25_only": ("僅 PM2.5 歷史", "PM2.5 only"),
    "no_wind": ("移除風速及風向", "Without wind"),
    "no_rh": ("移除濕度", "Without humidity"),
    "no_temp": ("移除溫度", "Without temperature"),
    "no_other_pollutants": ("移除其他污染物", "Without other pollutants"),
}


def ablation(name: str, path: Path = DEFAULT_RESULTS_PATH) -> None:
    """Issue #18: ΔRMSE against the all-feature run with the same seed, averaged over seeds."""
    df = read_results(path)
    df = df[(df["model"] == name) & (df["experiment"] == "ablation") & (df["horizon"] == "avg")]
    scores = df.assign(rmse=df["rmse"].astype(float)).pivot_table(
        index="features", columns="seed", values="rmse", aggfunc="first"
    )[list(config.SEEDS)]
    groups = [g for g in ABLATION_LABELS if g in scores.index]
    paired = scores.loc[groups] - scores.loc["all"]

    seed_header = " | ".join(f"種子 {s}" for s in config.SEEDS)
    lines = [
        f"# {config.LABELS[name]} 特徵消融（Issue #18）", "",
        "使用最終設定，六組均保留相同的資料切分與有效視窗，各用種子 42、43、44 從頭訓練，"
        "以驗證 MSE 選 checkpoint 後各評估一次測試集。", "",
        f"| 特徵組 | {seed_header} | 平均 RMSE | 相對對照組 ΔRMSE |", "|---|" + "---:|" * (len(config.SEEDS) + 2),
        *(
            f"| {ABLATION_LABELS[g][0]} | " + " | ".join(f"{v:.4f}" for v in scores.loc[g])
            + f" | {scores.loc[g].mean():.4f} | {paired.loc[g].mean():+.4f} |"
            for g in groups
        ),
        "", "RMSE 與 ΔRMSE 的單位為 μg/m³。ΔRMSE 先和同種子的全特徵對照配對取差，再取三種子平均，正值表示誤差增加。",
        "",
    ]
    write(f"ablation_{name}", "\n".join(lines))

    fig, ax = plt.subplots(figsize=(8.4, 4.3), layout="constrained")
    ax.barh([ABLATION_LABELS[g][1] for g in groups], paired.mean(axis=1), xerr=paired.std(axis=1, ddof=1),
            color=["#aeb9c1" if g == "all" else "#2e6685" for g in groups], capsize=4)
    ax.invert_yaxis()
    ax.axvline(0, color="#525252", linewidth=1)
    ax.set(xlabel="Change in test RMSE (μg/m³)", title=f"{config.LABELS[name]} feature ablation · mean across three seeds")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(config.FIGURES / f"ablation_{name}.png", dpi=160)
    plt.close(fig)


def loss(history: dict[str, list[float]], path: Path, name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history["train"]) + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, history["train"], label="train")
    ax.plot(epochs, history["val"], label="val")
    ax.set(xlabel="epoch", ylabel="MSE loss", title=f"{config.LABELS[name]} loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(path: Path = DEFAULT_RESULTS_PATH) -> None:
    compare_baseline_mlp(path)
    compare_mlp_lstm(path)
    df = read_results(path)
    for name in ("mlp", "lstm", "gru"):
        if not window_runs(name, path).query("window != 24").empty:
            window(name, path)
        if ((df["model"] == name) & (df["experiment"] == "ablation")).any():
            ablation(name, path)

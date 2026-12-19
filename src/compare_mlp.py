"""Compare the tuned MLP with the baselines on the test set (Issue #12).

Usage:
    uv run python -m src.compare_mlp

從 results/results.csv 讀取結果，輸出 results/figures/mlp_vs_baseline.png 與 .md 表格。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.evaluate import DEFAULT_RESULTS_PATH

OUT_DIR = Path("results/figures")
HORIZONS = ["1", "2", "3", "4", "5", "6"]
METRICS = {"mae": "MAE (μg/m³)", "rmse": "RMSE (μg/m³)", "r2": "R²"}


def load_results(path: Path = DEFAULT_RESULTS_PATH) -> pd.DataFrame:
    """讀取 W=24 的 baseline 與 MLP 結果，加上 split 與顯示名稱。"""
    df = pd.read_csv(path, dtype={"horizon": str})
    df = df[(df["window"] == 24) & df["model"].isin(["persistence", "moving_avg", "mlp"])].copy()
    df["split"] = df["note"].str.extract(r"split=(\w+)")[0]
    hours = df["note"].str.extract(r"^n=(\d+)")[0]
    df["label"] = df["model"].map({"persistence": "Persistence", "mlp": "MLP"})
    is_ma = df["model"] == "moving_avg"
    df.loc[is_ma, "label"] = "Moving avg " + hours[is_ma] + "h"
    return df


def test_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """test 集：每列一個方法、每欄一個 horizon；同一方法重複記錄時直接報錯。"""
    test = df[df["split"] == "test"]
    if test.duplicated(["label", "horizon"]).any():
        raise ValueError("results.csv 有重複的 test 結果，請先確認要用哪一筆")
    table = test.pivot(index="label", columns="horizon", values=metric)[HORIZONS + ["avg"]]
    return table.sort_values("avg", ascending=metric == "r2")


def best_moving_average(df: pd.DataFrame) -> str:
    """用 val 平均 RMSE 選移動平均的 N，不看 test。"""
    rows = df[(df["model"] == "moving_avg") & (df["split"] == "val") & (df["horizon"] == "avg")]
    return rows.loc[rows["rmse"].idxmin(), "label"]


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["# MLP 與 baseline 比較（test 集，W=24）", ""]
    for metric, title in METRICS.items():
        table = test_table(df, metric)
        lines += [f"## {title}", "", "| 方法 | 1h | 2h | 3h | 4h | 5h | 6h | 平均 |"]
        lines.append("|---" * 8 + "|")
        for label, row in table.iterrows():
            lines.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
        lines.append("")
    return "\n".join(lines)


def plot_rmse(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = test_table(df, "rmse")[HORIZONS]
    styles = {
        "MLP": ("#257de0", "o"),
        "Persistence": ("#f47230", "s"),
        best_moving_average(df): ("#00b894", "^"),
    }
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = [int(h) for h in HORIZONS]
    for label, (color, marker) in styles.items():
        y = table.loc[label]
        ax.plot(x, y, color=color, marker=marker, markersize=8, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        ax.annotate(f"{label} {y.iloc[-1]:.2f}", (x[-1], y.iloc[-1]), xytext=(9, 0),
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


def main() -> None:
    df = load_results()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mlp_vs_baseline.md").write_text(to_markdown(df), encoding="utf-8")
    plot_rmse(df, OUT_DIR / "mlp_vs_baseline.png")
    print(to_markdown(df))


if __name__ == "__main__":
    main()

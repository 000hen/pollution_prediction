"""Compare the tuned LSTM with the tuned MLP and the baselines on the test set (Issue #15).

Usage:
    uv run python -m src.compare_lstm

從 results/results.csv 讀取結果，輸出 results/figures/lstm_vs_mlp.png 與 .md 表格。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import compare_mlp
from src.compare_mlp import HORIZONS, OUT_DIR, test_table
from src.evaluate import DEFAULT_RESULTS_PATH


def load_results(path: Path = DEFAULT_RESULTS_PATH) -> pd.DataFrame:
    """沿用 #12 的 baseline 與 MLP 結果，再加上 LSTM。"""
    df = pd.read_csv(path, dtype={"horizon": str})
    lstm = df[(df["model"] == "lstm") & (df["window"] == 24) & (df["features"] == "all")].copy()
    lstm["split"] = lstm["note"].str.extract(r"split=(\w+)")[0]
    lstm["label"] = "LSTM"
    return pd.concat([compare_mlp.load_results(path), lstm], ignore_index=True)


def best_baseline(df: pd.DataFrame) -> str:
    """用 val 平均 RMSE 選圖中的 baseline，不看 test。"""
    is_baseline = df["model"].isin(["persistence", "moving_avg"])
    rows = df[is_baseline & (df["split"] == "val") & (df["horizon"] == "avg")]
    return rows.loc[rows["rmse"].idxmin(), "label"]


def val_seed_table(df: pd.DataFrame) -> pd.DataFrame:
    """val 集：最終設定（與 test 那筆相同）跨種子的平均 RMSE，另列 LSTM 關閉殘差的結果。"""
    # 去掉 seed 與 split 後就是設定本身；residual 另外處理
    df = df.assign(
        config=df["note"].str.replace(r"^seed=\d+;|;?split=\w+$", "", regex=True),
        seed=df["note"].str.extract(r"^seed=(\d+)")[0],
    )
    avg = df[df["horizon"] == "avg"]
    rows = {}
    for label in ("LSTM", "MLP"):
        runs = avg[avg["label"] == label]
        config = runs.loc[runs["split"] == "test", "config"].iloc[0]
        variants = {label: config}
        if label == "LSTM":
            variants["LSTM（關閉殘差）"] = config.replace("residual=True", "residual=False")
        for name, wanted in variants.items():
            val = runs[(runs["split"] == "val") & (runs["config"] == wanted)]
            val = val.drop_duplicates("seed")  # MLP 分階段調參時，種子 42 可能記錄兩次
            if not val.empty:
                rows[name] = {"n": len(val), "mean": val["rmse"].mean(),
                              "min": val["rmse"].min(), "max": val["rmse"].max()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["n", "mean", "min", "max"])


def to_markdown(df: pd.DataFrame) -> str:
    rmse = test_table(df, "rmse")
    change = (rmse.loc["LSTM"] / rmse.loc["MLP"] - 1) * 100
    tables = compare_mlp.to_markdown(df).split("\n", 1)[1]
    return "\n".join([
        "# LSTM、MLP 與 baseline 比較（test 集，W=24）" + "\n" + tables,
        "## LSTM 相對 MLP 的 RMSE 變化（負值代表 LSTM 較好）",
        "",
        "| 1h | 2h | 3h | 4h | 5h | 6h | 平均 |",
        "|---" * 7 + "|",
        "| " + " | ".join(f"{v:+.1f}%" for v in change) + " |",
        "",
        "## val 集跨種子的平均 RMSE（μg/m³）",
        "",
        "| 方法 | 種子數 | 平均 | 最小 | 最大 |",
        "|---" * 5 + "|",
        *(
            f"| {name} | {row['n']:.0f} | {row['mean']:.3f} | {row['min']:.3f} | {row['max']:.3f} |"
            for name, row in val_seed_table(df).iterrows()
        ),
        "",
    ])


def plot_rmse(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = test_table(df, "rmse")[HORIZONS]
    # LSTM 與 MLP 的線很接近，終點標籤上下錯開避免重疊
    styles = {
        best_baseline(df): ("#f47230", "s", 0),
        "MLP": ("#257de0", "o", 7),
        "LSTM": ("#8e44ad", "D", -7),
    }
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = [int(h) for h in HORIZONS]
    for label, (color, marker, offset) in styles.items():
        y = table.loc[label]
        ax.plot(x, y, color=color, marker=marker, markersize=7, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.2, label=label)
        ax.annotate(f"{label} {y.iloc[-1]:.2f}", (x[-1], y.iloc[-1]), xytext=(9, offset),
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
    (OUT_DIR / "lstm_vs_mlp.md").write_text(to_markdown(df), encoding="utf-8")
    plot_rmse(df, OUT_DIR / "lstm_vs_mlp.png")
    print(to_markdown(df))


if __name__ == "__main__":
    main()

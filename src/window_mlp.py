"""Compare MLP input windows W = 6 / 12 / 24 (Issue #8, MLP part).

Usage:
    uv run python -m src.window_mlp                # 補跑缺少的實驗，再輸出圖表
    uv run python -m src.window_mlp --report-only  # 只用 results.csv 既有結果輸出圖表

固定 #11 選出的最終設定，只改視窗長度。每個視窗在 val 上跑種子 42、43、44，
並以種子 42 在 test 上評估一次；W=24 沿用既有結果。已記錄的實驗會跳過，中斷後可直接重跑。
輸出 results/figures/mlp_window.png 與 mlp_window.md。
程式架構改寫自 LSTM 的 src/window_lstm.py（Yuuri0906，分支 feat/lstm-window），讓兩個模型的做法一致。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from src import train_mlp
from src.compare_mlp import HORIZONS, OUT_DIR
from src.evaluate import DEFAULT_RESULTS_PATH

matplotlib.use("Agg")

WINDOWS = (6, 12, 24)
SEEDS = (42, 43, 44)
# #11 選出的最終設定（與 models/mlp/config.json 相同）
FINAL = {"layers": 1, "hidden": 64, "dropout": 0.4, "lr": 0.0001, "batch-size": 64}
MAX_EPOCHS = 300  # 與 #11 調參相同
PATIENCE = 10


def note_for(seed: int, split: str) -> str:
    """train_mlp 寫進 results.csv 的 note，用來判斷實驗是否已跑過。"""
    return (
        f"seed={seed};layers={FINAL['layers']};hidden={FINAL['hidden']};"
        f"dropout={FINAL['dropout']};residual=True;lr={FINAL['lr']};"
        f"batch={FINAL['batch-size']};split={split}"
    )


def planned_runs() -> list[tuple[int, int, str]]:
    """所有要有的 (window, seed, split)：每個視窗 val 三種子、test 只用種子 42。"""
    return [(w, s, "val") for w in WINDOWS for s in SEEDS] + [(w, SEEDS[0], "test") for w in WINDOWS]


def load_results(path: Path = DEFAULT_RESULTS_PATH) -> pd.DataFrame:
    """讀取最終設定、全部特徵的 MLP 結果，加上 seed 與 split 欄位。"""
    if not path.exists():
        return pd.DataFrame(columns=["model", "window", "horizon", "rmse", "seed", "split"])
    df = pd.read_csv(path, dtype={"horizon": str})
    df = df[(df["model"] == "mlp") & (df["features"] == "all")].copy()
    parts = df["note"].str.extract(r"^seed=(\d+);(.*);split=(\w+)$")
    df["seed"] = pd.to_numeric(parts[0])
    df["split"] = parts[2]
    config = note_for(0, "x").split(";", 1)[1].rsplit(";", 1)[0]
    df = df[parts[1] == config]
    # 同一視窗、種子、split 重複記錄時只取第一筆
    return df.drop_duplicates(["window", "seed", "split", "horizon"])


def missing_runs(path: Path = DEFAULT_RESULTS_PATH) -> list[tuple[int, int, str]]:
    df = load_results(path)
    done = set(zip(df["window"], df["seed"], df["split"]))
    return [run for run in planned_runs() if run not in done]


def run_missing(path: Path = DEFAULT_RESULTS_PATH) -> None:
    for window, seed, split in missing_runs(path):
        print(f"\n=== W={window} seed={seed} split={split} ===", flush=True)
        argv = ["--window", str(window), "--seed", str(seed), "--split", split,
                "--epochs", str(MAX_EPOCHS), "--patience", str(PATIENCE)]
        for name, value in FINAL.items():
            argv += [f"--{name}", str(value)]
        train_mlp.main(argv)


def val_table(df: pd.DataFrame) -> pd.DataFrame:
    """val：每列一個視窗，各 horizon 為三種子平均 RMSE，另附平均的最小與最大值。"""
    val = df[df["split"] == "val"]
    table = val.pivot_table(index="window", columns="horizon", values="rmse", aggfunc="mean")
    table = table[HORIZONS + ["avg"]]
    avg = val[val["horizon"] == "avg"].groupby("window")["rmse"]
    table["n"] = avg.count()
    table["min"] = avg.min()
    table["max"] = avg.max()
    return table


def test_table(df: pd.DataFrame) -> pd.DataFrame:
    """test：每列一個視窗、每欄一個 horizon 的 RMSE（種子 42）。"""
    test = df[df["split"] == "test"]
    return test.pivot(index="window", columns="horizon", values="rmse")[HORIZONS + ["avg"]]


def _rows(table: pd.DataFrame, columns: list[str]) -> list[str]:
    return [
        f"| W={w} | " + " | ".join(f"{table.loc[w, c]:.3f}" for c in columns) + " |"
        for w in table.index
    ]


def to_markdown(df: pd.DataFrame) -> str:
    val, test = val_table(df), test_table(df)
    header = "| 視窗 | " + " | ".join(f"{h}h" for h in HORIZONS) + " | 平均 |"
    sep = "|---" * 8 + "|"
    best = val["avg"].idxmin()
    lines = [
        "# MLP 輸入視窗長度比較（#8）",
        "",
        "固定 #11 的最終設定（1 層、hidden 64、dropout 0.4、lr 0.0001、batch 64、殘差），"
        "只改視窗長度。單位 μg/m³，越低越好。",
        "",
        "## val 集 RMSE（種子 42、43、44 平均）",
        "",
        header,
        sep,
        *_rows(val, HORIZONS + ["avg"]),
        "",
        "| 視窗 | 種子數 | 平均 | 最小 | 最大 |",
        "|---|---|---|---|---|",
        *[
            f"| W={w} | {int(val.loc[w, 'n'])} | {val.loc[w, 'avg']:.3f} | "
            f"{val.loc[w, 'min']:.3f} | {val.loc[w, 'max']:.3f} |"
            for w in val.index
        ],
        "",
        f"依 val 平均 RMSE，最佳視窗為 W={best}。",
        "",
        "## test 集 RMSE（種子 42）",
        "",
        header,
        sep,
        *_rows(test, HORIZONS + ["avg"]),
        "",
        "不同視窗的樣本數略有不同：視窗越短，因缺值被跳過的樣本越少，"
        "每個切分開頭也多出 W 之差的小時數。",
    ]
    return "\n".join(lines) + "\n"


def plot_rmse(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    x = [int(h) for h in HORIZONS]
    for ax, (title, table) in zip(
        axes, (("val (mean of 3 seeds)", val_table(df)), ("test (seed 42)", test_table(df)))
    ):
        for w in table.index:
            ax.plot(x, table.loc[w, HORIZONS], marker="o", label=f"W={w}")
        ax.set_title(title)
        ax.set_xlabel("horizon (h)")
        ax.set_ylabel("RMSE (μg/m³)")
        ax.set_xticks(x)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("MLP: input window length")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare MLP window lengths (Issue #8)")
    parser.add_argument("--report-only", action="store_true", help="不訓練，只輸出圖表")
    args = parser.parse_args(argv)

    if not args.report_only:
        run_missing()
    df = load_results()
    text = to_markdown(df)
    (OUT_DIR / "mlp_window.md").write_text(text, encoding="utf-8")
    plot_rmse(df, OUT_DIR / "mlp_window.png")
    print(text)


if __name__ == "__main__":
    main()

"""Single entrypoint for every experiment (Issue #36).

    uv run python -m src train    --model lstm --split val
    uv run python -m src train    --model lstm --split test
    uv run python -m src train    --model moving_avg --n 3 --split test
    uv run python -m src tune     --model mlp
    uv run python -m src window   --model mlp
    uv run python -m src ablation --model gru
    uv run python -m src benchmark
    uv run python -m src plots
    uv run python -m src export
"""

from __future__ import annotations

import argparse

from src import config, experiments, export, plots

TRAINABLE = tuple(config.FINAL)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src", description="PM2.5 forecasting experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train one model or evaluate one baseline, then log the split")
    train.add_argument("--model", required=True, choices=(*experiments.BASELINES, *TRAINABLE))
    train.add_argument("--split", choices=("val", "test"), default="val")
    train.add_argument("--window", type=int)
    train.add_argument("--features", default="all")
    train.add_argument("--seed", type=int, default=config.SEED)
    train.add_argument("--n", type=int, default=3, help="hours averaged by moving_avg")
    train.add_argument("--layers", type=int)
    train.add_argument("--hidden", type=int)
    train.add_argument("--dropout", type=float)
    train.add_argument("--lr", type=float)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--epochs", type=int)
    train.add_argument("--patience", type=int)
    train.add_argument("--no-residual", dest="residual", action="store_false", default=None)
    train.add_argument("--fake", action="store_true", help="run on fake data without writing results.csv")

    for name, help_text in (
        ("tune", "search config.SEARCH on val only"),
        ("window", "compare W = 6 / 12 / 24 with the final setting"),
        ("ablation", "drop feature groups with three seeds"),
    ):
        commands.add_parser(name, help=help_text).add_argument("--model", required=True, choices=TRAINABLE)

    benchmark = commands.add_parser("benchmark", help="time LSTM and GRU on the same CPU")
    benchmark.add_argument("--threads", type=int, default=2)
    commands.add_parser("plots", help="regenerate comparison figures from results and final checkpoints")
    commands.add_parser("export", help="export the final MLP, LSTM and GRU to ui/ for the Cloudflare Worker")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = vars(build_parser().parse_args(argv))
    command = args.pop("command")
    if command == "train":
        experiments.train(args.pop("model"), **args)
    elif command == "benchmark":
        experiments.benchmark(args["threads"])
    elif command == "plots":
        plots.main()
    elif command == "export":
        export.export_ui_models()
    else:
        getattr(experiments, command)(args["model"])


if __name__ == "__main__":
    main()

"""Shared constants, final settings and search spaces for every experiment (Issue #36)."""

from pathlib import Path

HORIZONS = ["1", "2", "3", "4", "5", "6"]
FIGURES = Path("results/figures")
CHECKPOINTS = Path("results/checkpoints")
MODELS_DIR = Path("models")

SEED = 42
SEEDS = (42, 43, 44)
WINDOWS = (6, 12, 24)

LABELS = {"persistence": "Persistence", "mlp": "MLP", "lstm": "LSTM", "gru": "GRU"}

FINAL = {
    "mlp": {
        "window": 24, "layers": 1, "hidden": 64, "dropout": 0.4, "residual": True,
        "lr": 0.0001, "batch_size": 64, "epochs": 300, "patience": 10,
    },
    "lstm": {
        "window": 24, "layers": 2, "hidden": 128, "dropout": 0.2, "residual": True,
        "lr": 0.001, "batch_size": 128, "epochs": 15, "patience": 5,
    },
    "gru": {
        "window": 24, "layers": 2, "hidden": 32, "dropout": 0.2, "residual": True,
        "lr": 0.001, "batch_size": 64, "epochs": 15, "patience": 5,
    },
}

_RECURRENT_SEARCH = {
    "grid": {"layers": (1, 2), "hidden": (32, 64, 128), "dropout": (0.0, 0.2)},
    "then": {"lr": (0.001, 0.0003), "batch_size": (64, 128)},
}

SEARCH = {
    "mlp": {
        "grid": {
            "layers": (1, 2, 3),
            "hidden": (32, 64, 128),
            "lr": (0.001, 0.0003, 0.0001),
            "dropout": (0.0, 0.2, 0.4),
        },
        "reseed_top": 5,
    },
    "lstm": _RECURRENT_SEARCH,
    "gru": _RECURRENT_SEARCH,
}

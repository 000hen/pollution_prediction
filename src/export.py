"""Export the final MLP, LSTM and GRU as one NumPy archive for the Cloudflare Worker in ``ui/``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import config, plots
from src.dataset import load_scaler, resolve_feature_columns
from src.evaluate import DEFAULT_RESULTS_PATH
from src.hub import pull_data, pull_model
from src.models import MODELS

UI_MODELS_PATH = Path("ui/src/models.npz")


def export_ui_models(path: Path = UI_MODELS_PATH, results_path: Path = DEFAULT_RESULTS_PATH) -> Path:
    """Bundle weights, train-fitted scaler and per-horizon test RMSE of every model into ``path``."""
    pull_data()
    scaler = load_scaler()
    features = resolve_feature_columns("all")
    rmse = plots.test_table(plots.load(tuple(MODELS), results_path), "rmse")
    arrays: dict[str, np.ndarray] = {}
    for name, model_class in MODELS.items():
        model = model_class.load(pull_model(name, str(config.MODELS_DIR)))
        window = config.FINAL[name]["window"]
        if not model.residual or (model.window, model.num_features) != (window, len(features)):
            raise ValueError(f"The Worker cannot run this {name} configuration: {model.get_config()}")
        arrays[f"{name}/rmse"] = rmse.loc[config.LABELS[name], config.HORIZONS].to_numpy(dtype=np.float64)
        for key, tensor in model.state_dict().items():
            arrays[f"{name}/{key}"] = tensor.numpy()
    np.savez(
        path,
        window=window,
        features=np.array(features),
        mean=scaler.mean_,
        scale=scaler.scale_,
        **arrays,
    )
    print(path)
    return path

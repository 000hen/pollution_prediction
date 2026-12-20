import csv

import numpy as np
import pandas as pd

from src.dataset import FEATURE_SETS, load_dataset
from src.models.gru import GRUModel
from src.train_gru import main


def test_gru_sweep_tests_only_validation_winner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    data = pd.DataFrame(
        np.random.default_rng(42).uniform(1, 30, size=(100, 11)),
        columns=FEATURE_SETS["all"],
    )
    data.insert(0, "time", pd.date_range("2023-01-01", periods=len(data), freq="h"))
    data.to_csv(processed / "板橋_clean.csv", index=False)
    args = [
        "--window", "6", "--features", "pm25_only", "--hidden", "4", "8",
        "--epochs", "1", "--batch-size", "8", "--no-pull",
        "--lr", "0.001", "0.0003", "--staged-search",
    ]

    main(args)
    results = tmp_path / "results" / "results.csv"
    with results.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 21
    assert all("split=val" in row["note"] for row in rows)
    model_dir = tmp_path / "models" / "gru"
    assert not model_dir.exists()

    main([*args, "--test"])
    with results.open(newline="") as fh:
        rows = list(csv.DictReader(fh))[21:]
    val_rows = [row for row in rows if "split=val" in row["note"] and row["horizon"] == "avg"]
    test_rows = [row for row in rows if "split=test" in row["note"]]
    assert len(val_rows) == 3
    architecture_trials = [row for row in val_rows if "lr=0.001;" in row["note"]]
    architecture_winner = min(architecture_trials, key=lambda row: float(row["rmse"]))
    assert len(architecture_trials) == 2
    assert val_rows[-1]["note"].split(";lr=")[0] == architecture_winner["note"].split(";lr=")[0]
    assert len(test_rows) == 7
    winner = min(val_rows, key=lambda row: float(row["rmse"]))
    assert {row["note"].removesuffix(";split=test") for row in test_rows} == {
        winner["note"].removesuffix(";split=val")
    }

    model = GRUModel.load(model_dir)
    assert f"hidden={model.hidden};" in winner["note"]
    _, _, _, _, x_test, y_test = load_dataset(window=6, features="pm25_only", auto_pull=False)
    prediction = model.predict(x_test)
    assert prediction.shape == y_test.shape
    assert prediction.dtype == np.float32

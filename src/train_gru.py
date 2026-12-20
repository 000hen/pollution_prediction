"""Train and tune GRU forecasts on the shared chronological dataset (Issue #16)."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.dataset import (
    DEFAULT_WINDOW,
    FEATURE_SETS,
    SCALER_FILENAME,
    TARGET_COLUMN,
    inverse_transform_pm25,
    load_dataset,
    load_scaler,
)
from src.evaluate import evaluate, evaluate_and_log, format_metrics, log_result
from src.models.gru import GRUModel
from src.training import train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and tune GRU for PM2.5 forecasting")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--features", choices=FEATURE_SETS, default="all")
    parser.add_argument("--site", default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--no-pull", action="store_true", help="Use existing local data only")
    parser.add_argument("--hidden", type=int, nargs="+", default=[64])
    parser.add_argument("--layers", type=int, nargs="+", default=[1])
    parser.add_argument("--dropout", type=float, nargs="+", default=[0.0])
    parser.add_argument("--lr", type=float, nargs="+", default=[1e-3])
    parser.add_argument("--batch-size", type=int, nargs="+", default=[64])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument(
        "--staged-search", action="store_true",
        help="Search architectures at the first lr/batch size, then tune the winning architecture",
    )
    parser.add_argument("--test", action="store_true", help="Evaluate and save only the val winner")
    args = parser.parse_args(argv)
    sizes = [args.window, args.epochs, args.patience, *args.hidden, *args.layers, *args.batch_size]
    if min(sizes) < 1:
        parser.error("window, epochs, patience, hidden, layers and batch-size must be positive")
    if any(not 0 <= value < 1 for value in args.dropout):
        parser.error("dropout must be in [0, 1)")
    if any(not np.isfinite(value) or value <= 0 for value in args.lr):
        parser.error("lr must be finite and positive")
    residual = not args.no_residual
    feature_columns = FEATURE_SETS[args.features]
    if residual and feature_columns[0] != TARGET_COLUMN:
        parser.error("residual forecasting requires PM2.5 as the first feature")

    x_train, y_train, x_val, y_val, x_test, y_test = load_dataset(
        window=args.window,
        features=args.features,
        site=args.site,
        data_dir=args.data_dir,
        auto_pull=not args.no_pull,
    )
    if args.test and not len(x_test):
        raise ValueError("The test split must contain usable windows")
    scaler = load_scaler(args.data_dir / "processed" / SCALER_FILENAME)
    val_targets = inverse_transform_pm25(y_val, scaler)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    architectures = [
        (layers, dropout, hidden)
        for layers in args.layers
        for dropout in (args.dropout if layers > 1 else [0.0])
        for hidden in args.hidden
    ]
    optimizers = list(product(args.lr, args.batch_size))
    initial_optimizers = optimizers[:1] if args.staged_search else optimizers
    candidates = list(product(architectures, initial_optimizers))
    stage_one_size = len(candidates)
    best_rmse = float("inf")
    for index, (architecture, optimizer) in enumerate(candidates, start=1):
        layers, dropout, hidden = architecture
        lr, batch_size = optimizer
        torch.manual_seed(args.seed)
        model = GRUModel(
            window=args.window,
            num_features=len(feature_columns),
            hidden=hidden,
            layers=layers,
            dropout=dropout,
            residual=residual,
        ).to(device)
        settings = (
            f"seed={args.seed};layers={layers};hidden={hidden};dropout={dropout};"
            f"residual={residual};lr={lr};batch={batch_size}"
        )
        print(settings, flush=True)
        started = perf_counter()
        history = train(
            model, x_train, y_train, x_val, y_val, lr=lr, batch_size=batch_size,
            epochs=args.epochs, patience=args.patience, device=device,
        )
        train_seconds = perf_counter() - started
        note = (
            f"{settings};parameters={model.count_parameters()};"
            f"train_seconds={train_seconds:.3f};device={device.type}"
        )
        metrics = evaluate_and_log(
            val_targets, inverse_transform_pm25(model.predict(x_val), scaler),
            model=model.name, window=args.window, features=args.features,
            note=f"{note};split=val",
        )
        val_rmse = metrics["avg"]["rmse"]
        print(f"val mean RMSE: {val_rmse:.4f} μg/m³", flush=True)
        if val_rmse < best_rmse:
            best_model, best_rmse, best_note = model, val_rmse, note
            best_architecture = architecture
            best_metadata = {
                "features": args.features,
                "feature_columns": list(feature_columns),
                "site": args.site,
                "seed": args.seed,
                "lr": lr,
                "batch_size": batch_size,
                "max_epochs": args.epochs,
                "epochs": len(history["val"]),
                "best_epoch": int(np.argmin(history["val"])) + 1,
                "patience": args.patience,
                "val_rmse": val_rmse,
                "parameters": model.count_parameters(),
                "train_seconds": train_seconds,
                "device": device.type,
            }
        if args.staged_search and index == stage_one_size:
            candidates.extend(product([best_architecture], optimizers[1:]))

    print(f"Best validation RMSE: {best_rmse:.4f} μg/m³ ({best_note})")
    if args.test:
        metrics = evaluate(
            inverse_transform_pm25(y_test, scaler),
            inverse_transform_pm25(best_model.predict(x_test), scaler),
        )
        out_dir = best_model.save(Path("models") / best_model.name, metadata=best_metadata)
        log_result(
            metrics,
            model=best_model.name, window=args.window, features=args.features,
            note=f"{best_note};split=test",
        )
        print(format_metrics(metrics))
        print(f"Model saved to {out_dir}")


if __name__ == "__main__":
    main()

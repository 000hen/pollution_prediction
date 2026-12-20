"""Model-independent MSE/Adam training with validation-based early stopping."""

import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import BaseTorchModel


def train(
    model: BaseTorchModel,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    lr: float,
    batch_size: int,
    epochs: int,
    patience: int,
    device: torch.device | str,
    batch_validation: bool = True,
) -> dict[str, list[float]]:
    """Train in chronological order and restore the weights with the lowest val MSE."""
    if not len(x_train) or not len(x_val):
        raise ValueError("Training and validation splits must both contain usable windows")

    train_data = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=False)
    val_data = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))
    if batch_validation:
        val_batches = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    else:
        # Keep LSTM's full-split validation and its existing RNG sequence.
        val_batches = (tuple(tensor.to(device) for tensor in val_data.tensors),)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history: dict[str, list[float]] = {"train": [], "val": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_total += loss.item() * len(xb)
        train_loss = train_total / len(train_data)

        model.eval()
        with torch.no_grad():
            val_total = 0.0
            for xb, yb in val_batches:
                loss = loss_fn(model(xb.to(device)), yb.to(device))
                val_total += loss.item() * len(xb)
        val_loss = val_total / len(val_data)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}", flush=True)

        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping at epoch {epoch}", flush=True)
                break

    if best_state is None:
        raise ValueError("Training must run for at least one epoch")
    model.load_state_dict(best_state)
    return history

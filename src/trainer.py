# === Member 5: Training Loop & Regularization ===
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.mlp import count_params


@dataclass(frozen=True)
class TrainOutput:
    model: nn.Module
    history: list[dict[str, float | int]]
    best_epoch: int
    stopped_epoch: int
    params: int


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device_label() -> str:
    """Return human-readable active compute device label."""
    return f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    task: str,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float | None]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    correct = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            target = yb.long() if task == "classification" else yb.float().reshape(-1, 1)
            if optimizer is not None:
                optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, target)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(xb)
            total += len(xb)
            if task == "classification":
                correct += (out.argmax(dim=1) == target).sum().item()

    avg_loss = total_loss / max(total, 1)
    acc = correct / total if task == "classification" and total else None
    return avg_loss, acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    task: str,
    epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    early_stopping: bool = False,
    patience: int = 5,
) -> TrainOutput:
    """Train a PyTorch model with Adam, L2 weight decay, and optional Early Stopping."""
    device = get_device()
    model = model.to(device)
    criterion: nn.Module = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, task, device, optimizer)
        va_loss, va_acc = _run_epoch(model, val_loader, criterion, task, device)
        row: dict[str, float | int] = {"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss}
        if task == "classification" and tr_acc is not None and va_acc is not None:
            row["train_acc"] = tr_acc
            row["val_acc"] = va_acc
        history.append(row)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if early_stopping and bad_epochs >= patience:
                break

    if early_stopping:
        model.load_state_dict(best_state)
        reported_epoch = best_epoch
    else:
        reported_epoch = len(history)

    return TrainOutput(
        model=model.cpu(),
        history=history,
        best_epoch=reported_epoch,
        stopped_epoch=len(history),
        params=count_params(model),
    )

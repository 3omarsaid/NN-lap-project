from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Iterator, Literal

import torch
from torch import nn
from torch.utils.data import DataLoader

Task = Literal["regression", "binary", "multiclass"]


def get_default_device() -> str:
    """Use CUDA GPU when available, otherwise run cleanly on CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_device_label() -> str:
    """Return human-readable active compute device label for the UI."""
    if torch.cuda.is_available():
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    return "CPU"


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    train_accuracy: float | None = None
    val_accuracy: float | None = None


@dataclass(frozen=True)
class TrainingResult:
    history: list[dict[str, float | int | None]]
    best_epoch: int
    stopped_epoch: int


class Trainer:
    """Headless PyTorch training loop with optional L2 (via optimizer) and Early Stopping."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        task: Task,
        device: str | torch.device | None = None,
        early_stopping: bool = False,
        patience: int = 10,
        min_delta: float = 0.0,
    ) -> None:
        resolved_device = device if device is not None else get_default_device()
        self.device = torch.device(resolved_device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.task = task
        self.early_stopping = early_stopping
        self.patience = patience
        self.min_delta = min_delta
        self.last_result: TrainingResult | None = None

    def fit_iter(
        self, train_loader: DataLoader, val_loader: DataLoader, epochs: int
    ) -> Iterator[EpochMetrics]:
        history: list[dict[str, float | int | None]] = []
        best_loss = float("inf")
        best_epoch = 0
        best_state = copy.deepcopy(self.model.state_dict())
        without_improvement = 0

        for epoch in range(1, epochs + 1):
            train_loss, train_accuracy = self._run_epoch(train_loader, training=True)
            val_loss, val_accuracy = self._run_epoch(val_loader, training=False)
            metrics = EpochMetrics(epoch, train_loss, val_loss, train_accuracy, val_accuracy)
            history.append(asdict(metrics))

            if val_loss < best_loss - self.min_delta:
                best_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                without_improvement = 0
            else:
                without_improvement += 1

            yield metrics
            if self.early_stopping and without_improvement >= self.patience:
                break

        # Restore the best validation checkpoint ONLY when early stopping is enabled.
        # Otherwise (e.g., Baseline Overfit arm), keep the final epoch weights intact.
        if self.early_stopping:
            self.model.load_state_dict(best_state)
        self.last_result = TrainingResult(history, best_epoch, len(history))

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int) -> TrainingResult:
        for _ in self.fit_iter(train_loader, val_loader, epochs):
            pass
        assert self.last_result is not None
        return self.last_result

    def evaluate(self, loader: DataLoader) -> tuple[float, torch.Tensor, torch.Tensor]:
        self.model.eval()
        total_loss = 0.0
        sample_count = 0
        predictions: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                output = self.model(x_batch)
                loss = self.criterion(output, self._loss_target(y_batch))
                total_loss += loss.item() * len(x_batch)
                sample_count += len(x_batch)
                predictions.append(output.detach().cpu())
                targets.append(y_batch.detach().cpu())
        return total_loss / max(sample_count, 1), torch.cat(predictions), torch.cat(targets)

    def _run_epoch(self, loader: DataLoader, training: bool) -> tuple[float, float | None]:
        self.model.train(training)
        total_loss = 0.0
        total = 0
        correct = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for x_batch, y_batch in loader:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                if training:
                    self.optimizer.zero_grad()
                output = self.model(x_batch)
                loss = self.criterion(output, self._loss_target(y_batch))
                if training:
                    loss.backward()
                    self.optimizer.step()
                total_loss += loss.item() * len(x_batch)
                total += len(x_batch)
                if self.task != "regression":
                    predicted = (
                        (output.reshape(-1) >= 0).long()
                        if self.task == "binary"
                        else output.argmax(dim=1)
                    )
                    correct += (predicted == y_batch.reshape(-1).long()).sum().item()
        accuracy = correct / total if self.task != "regression" and total else None
        return total_loss / max(total, 1), accuracy

    def _loss_target(self, target: torch.Tensor) -> torch.Tensor:
        if self.task == "multiclass":
            return target.reshape(-1).long()
        return target.float().reshape(-1, 1)

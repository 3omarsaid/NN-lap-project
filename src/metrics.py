# === Member 6: Evaluation Metrics & Fit Diagnostics ===
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader

from src.trainer import TrainOutput


def diagnose_fit(
    train_loss: float,
    val_loss: float,
    task: str,
    train_acc: float | None = None,
    val_acc: float | None = None,
    r2: float | None = None,
) -> tuple[str, str]:
    """Classify training outcome as Overfitting, Underfitting, or Good Generalization."""
    if task == "classification":
        acc_gap = (train_acc - val_acc) if (train_acc is not None and val_acc is not None) else 0.0
        if acc_gap >= 0.10 or val_loss > max(train_loss, 1e-6) * 1.35:
            return (
                "Overfitting",
                "Train exceeds validation; try Dropout, L2, Augmentation, or Early Stopping.",
            )
        if val_acc is not None and train_acc is not None and val_acc < 0.60 and train_acc < 0.65:
            return (
                "Underfitting",
                "Both train and val accuracy are low; try more epochs, layers, or tuning LR.",
            )
        return (
            "Good Generalization",
            "Train and validation performance are closely aligned.",
        )

    if val_loss > max(train_loss, 1e-6) * 1.35:
        return (
            "Overfitting",
            "Validation loss is much higher than train loss; try Dropout, L2, or Early Stopping.",
        )
    if r2 is not None and r2 < 0.20:
        return (
            "Underfitting",
            "Low R² score; try more epochs, wider hidden layers, or a higher learning rate.",
        )
    return ("Good Generalization", "Train and validation losses are closely aligned.")


def evaluate_model(
    train_output: TrainOutput,
    test_loader: DataLoader,
    task: str,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a trained model on test_loader and return metrics matching its active weights."""
    model = train_output.model
    model.eval()
    criterion: nn.Module = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()

    preds_list, truth_list = [], []
    test_loss_sum = 0.0
    test_total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            target = yb.long() if task == "classification" else yb.float().reshape(-1, 1)
            out = model(xb)
            test_loss_sum += criterion(out, target).item() * len(xb)
            test_total += len(xb)
            preds_list.append(out.numpy())
            truth_list.append(yb.numpy())

    preds = np.concatenate(preds_list)
    truth = np.concatenate(truth_list)
    summary_row = train_output.history[train_output.best_epoch - 1]
    tr_loss = float(summary_row["train_loss"])
    va_loss = float(summary_row["val_loss"])
    metrics: dict[str, Any] = {
        "train_loss": tr_loss,
        "val_loss": va_loss,
        "test_loss": float(test_loss_sum / max(test_total, 1)),
    }

    if task == "classification":
        y_pred = preds.argmax(axis=1)
        num_classes = preds.shape[1]
        label_ids = list(range(num_classes))
        labels = (
            class_names
            if class_names and len(class_names) == num_classes
            else [str(i) for i in label_ids]
        )
        report = classification_report(
            truth, y_pred, labels=label_ids, target_names=labels, output_dict=True, zero_division=0
        )
        per_class = [
            {
                "Class": name,
                "Precision": round(float(report[name]["precision"]), 4),
                "Recall": round(float(report[name]["recall"]), 4),
                "F1": round(float(report[name]["f1-score"]), 4),
                "Support": int(report[name]["support"]),
            }
            for name in labels
        ]
        tr_acc = float(summary_row["train_acc"])
        va_acc = float(summary_row["val_acc"])
        fit_status, fit_note = diagnose_fit(tr_loss, va_loss, task, tr_acc, va_acc)
        metrics.update(
            {
                "train_acc": tr_acc,
                "val_acc": va_acc,
                "accuracy": float(accuracy_score(truth, y_pred)),
                "precision": float(
                    precision_score(truth, y_pred, average="weighted", zero_division=0)
                ),
                "recall": float(recall_score(truth, y_pred, average="weighted", zero_division=0)),
                "f1": float(f1_score(truth, y_pred, average="weighted", zero_division=0)),
                "confusion_matrix": confusion_matrix(truth, y_pred, labels=label_ids),
                "per_class": per_class,
                "fit_status": fit_status,
                "fit_note": fit_note,
            }
        )
    else:
        y_pred = preds.reshape(-1)
        mse = float(mean_squared_error(truth, y_pred))
        r2 = float(r2_score(truth, y_pred))
        fit_status, fit_note = diagnose_fit(tr_loss, va_loss, task, r2=r2)
        metrics.update(
            {
                "mse": mse,
                "rmse": float(np.sqrt(mse)),
                "mae": float(mean_absolute_error(truth, y_pred)),
                "r2": r2,
                "fit_status": fit_status,
                "fit_note": fit_note,
            }
        )

    return {
        "model": model,
        "history": train_output.history,
        "metrics": metrics,
        "best_epoch": train_output.best_epoch,
        "stopped_epoch": train_output.stopped_epoch,
        "params": train_output.params,
    }

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def classification_metrics(
    logits: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray
) -> dict:
    scores = np.asarray(logits)
    truth = np.asarray(targets).reshape(-1)
    binary_scores = scores.ndim == 1 or scores.shape[-1] == 1
    if binary_scores:
        predicted = (scores.reshape(-1) >= 0).astype(int)
    else:
        predicted = scores.argmax(axis=1)
    average = "binary" if len(np.unique(truth)) == 2 else "weighted"
    result = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, average=average, zero_division=0)),
        "recall": float(recall_score(truth, predicted, average=average, zero_division=0)),
        "f1": float(f1_score(truth, predicted, average=average, zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, predicted).tolist(),
    }
    if binary_scores:
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(scores.reshape(-1), -30, 30)))
        result["pr_auc"] = float(average_precision_score(truth, probabilities))
    return result


def regression_metrics(
    predictions: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray
) -> dict:
    predicted = np.asarray(predictions).reshape(-1)
    truth = np.asarray(targets).reshape(-1)
    return {
        "mse": float(mean_squared_error(truth, predicted)),
        "r2": float(r2_score(truth, predicted)),
    }

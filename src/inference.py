# === Member 7: Single-Sample Inference & Confidence Analysis ===
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn


def top_k_probs(probs: dict[str, float], k: int = 3) -> list[tuple[str, float]]:
    """Return the top-k (class_name, probability) pairs sorted descending."""
    return sorted(probs.items(), key=lambda item: item[1], reverse=True)[:k]


def predict_tabular_sample(
    model: nn.Module,
    x_row: np.ndarray,
    task: str,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run inference on a single preprocessed tabular feature row."""
    model.eval()
    tensor = torch.tensor(x_row, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)
    if task == "classification":
        probs_arr = torch.softmax(out[0], dim=0).numpy()
        idx = int(probs_arr.argmax())
        labels = class_names or [str(i) for i in range(len(probs_arr))]
        probs = {labels[i]: float(probs_arr[i]) for i in range(len(probs_arr))}
        return {
            "prediction": labels[idx],
            "pred_idx": idx,
            "confidence": float(probs_arr[idx]),
            "probs": probs,
            "top_k": top_k_probs(probs),
        }
    return {"prediction": float(out.item())}


def predict_image(
    model: nn.Module,
    image: Image.Image,
    transform: Any,
    class_names: list[str],
) -> dict[str, Any]:
    """Run inference on a single PIL image using the evaluation transform."""
    model.eval()
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)
    probs_arr = torch.softmax(out[0], dim=0).numpy()
    idx = int(probs_arr.argmax())
    probs = {class_names[i]: float(probs_arr[i]) for i in range(len(probs_arr))}
    return {
        "prediction": class_names[idx],
        "pred_idx": idx,
        "confidence": float(probs_arr[idx]),
        "probs": probs,
        "top_k": top_k_probs(probs),
    }


def compare_prediction(
    pred: dict[str, Any],
    true_value: Any,
    task: str,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compare a single-sample prediction against its ground-truth label or value."""
    if task == "classification":
        if isinstance(true_value, (int, np.integer)) and class_names:
            true_label = class_names[int(true_value)]
        else:
            true_label = str(true_value)
        return {
            "true_label": true_label,
            "predicted": pred["prediction"],
            "confidence": pred["confidence"],
            "is_correct": pred["prediction"] == true_label,
        }
    truth = float(true_value)
    predicted = float(pred["prediction"])
    return {"true_value": truth, "predicted": predicted, "abs_error": abs(predicted - truth)}

from __future__ import annotations


def diagnose(metrics: dict, modality: str = "tabular", model_type: str = "mlp") -> list[str]:
    messages: list[str] = []
    train_loss = metrics.get("train_loss")
    val_loss = metrics.get("val_loss")
    train_acc = metrics.get("train_accuracy")
    val_acc = metrics.get("val_accuracy")

    if (
        train_loss is not None
        and val_loss is not None
        and train_loss <= 0.05
        and val_loss > train_loss + 0.35
    ):
        messages.append("Severe overfitting: enable Dropout (p=0.4) or L2 weight decay (0.01).")
    if train_acc is not None and val_acc is not None and train_acc < 0.65 and val_acc < 0.65:
        messages.append("Underfitting: increase hidden width or number of training epochs.")
    if modality == "vision" and model_type == "mlp" and val_acc is not None and val_acc < 0.80:
        messages.append(
            "Spatial locality deficiency: a CNN preserves local image structure "
            "with fewer parameters."
        )
    if metrics.get("accuracy", 0) > 0.90 and metrics.get("recall", 1) < 0.30:
        messages.append(
            "Class imbalance trap: inspect F1 and the confusion matrix instead of accuracy alone."
        )
    return messages


def verdict_label(metrics: dict) -> str:
    """Return a concise generalization status label for comparison tables."""
    train_loss = metrics.get("train_loss")
    val_loss = metrics.get("val_loss")
    if train_loss is not None and val_loss is not None:
        gap = float(val_loss) - float(train_loss)
        if gap > 0.75:
            return "Severe Overfitting"
        if gap > 0.25:
            return "Mild Overfitting"
    train_acc = metrics.get("train_accuracy")
    val_acc = metrics.get("val_accuracy")
    if (
        train_acc is not None
        and val_acc is not None
        and float(train_acc) < 0.65
        and float(val_acc) < 0.65
    ):
        return "Underfitting"
    if "r2" in metrics and float(metrics["r2"]) < 0.30:
        return "Underfitting"
    return "Well-Generalized"

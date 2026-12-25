from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image
from torch import nn

from src.inference import compare_prediction, predict_image, predict_tabular_sample
from src.tabular_data import TabularBundle
from src.vision_data import VisionBundle

# === Member 5: Secondary GUI — Training Curves ===


def render_training_curves(history: list[dict[str, float | int]], task: str) -> None:
    """Render minimal train vs. validation curves."""
    hist_df = pd.DataFrame(history).set_index("epoch")
    if task == "classification":
        c_loss, c_acc = st.columns(2)
        c_loss.subheader("Loss Curve (Train vs. Val)")
        c_loss.line_chart(hist_df[["train_loss", "val_loss"]])
        c_acc.subheader("Accuracy Curve (Train vs. Val)")
        c_acc.line_chart(hist_df[["train_acc", "val_acc"]])
    else:
        st.subheader("Loss Curve (Train vs. Val)")
        st.line_chart(hist_df[["train_loss", "val_loss"]])


# === Member 6: Secondary GUI — Evaluation Metrics & Diagnostics ===


def render_evaluation_panel(
    result: dict[str, Any], task: str, class_names: list[str] | None = None
) -> None:
    """Render evaluation metrics, fit diagnosis, confusion matrix, and per-class report."""
    metrics = result["metrics"]
    m1, m2, m3, m4 = st.columns(4)
    m5, m6, m7, m8 = st.columns(4)
    if task == "classification":
        m1.metric("Test Accuracy", f"{metrics['accuracy']:.2%}")
        m2.metric("Precision (weighted)", f"{metrics['precision']:.3f}")
        m3.metric("Recall (weighted)", f"{metrics['recall']:.3f}")
        m4.metric("F1-Score (weighted)", f"{metrics['f1']:.3f}")
        m5.metric("Train Acc", f"{metrics['train_acc']:.2%}")
        m6.metric("Val Acc", f"{metrics['val_acc']:.2%}")
        m7.metric("Test Loss", f"{metrics['test_loss']:.4f}")
        m8.metric("Params / Epochs", f"{result['params']:,} / {result['stopped_epoch']}")
    else:
        m1.metric("Test R²", f"{metrics['r2']:.3f}")
        m2.metric("Test RMSE", f"{metrics['rmse']:.4f}")
        m3.metric("Test MAE", f"{metrics['mae']:.4f}")
        m4.metric("Test MSE", f"{metrics['mse']:.4f}")
        m5.metric("Train Loss", f"{metrics['train_loss']:.4f}")
        m6.metric("Val Loss", f"{metrics['val_loss']:.4f}")
        m7.metric("Test Loss", f"{metrics['test_loss']:.4f}")
        m8.metric("Params / Epochs", f"{result['params']:,} / {result['stopped_epoch']}")

    status = metrics["fit_status"]
    note = f"**{status}:** {metrics['fit_note']}"
    if status == "Good Generalization":
        st.success(note)
    elif status == "Overfitting":
        st.warning(note)
    else:
        st.info(note)

    if task == "classification":
        labels = class_names or [str(i) for i in range(len(metrics["confusion_matrix"]))]
        c_cm, c_cls = st.columns(2)
        c_cm.subheader("Confusion Matrix")
        cm_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=[f"Actual: {lbl}" for lbl in labels],
            columns=[f"Pred: {lbl}" for lbl in labels],
        )
        c_cm.dataframe(cm_df, width="stretch")
        c_cls.subheader("Per-Class Metrics")
        c_cls.dataframe(pd.DataFrame(metrics["per_class"]), hide_index=True, width="stretch")


# === Member 7: Secondary GUI — Single-Sample Inference Testers ===


def render_tabular_tester(bundle: TabularBundle, model: nn.Module) -> None:
    """Test any single row from the held-out tabular test split."""
    st.subheader("Test a Row from Test Data")
    max_idx = len(bundle.test_raw_df) - 1
    if max_idx > 0:
        idx = st.slider("Select test row index", 0, max_idx, 0, key="tab_test_idx")
    else:
        idx = 0
        st.caption("Showing the only row in the test split (index 0).")
    st.dataframe(bundle.test_raw_df.iloc[[idx]], width="stretch")

    pred = predict_tabular_sample(model, bundle.test_x[idx], bundle.task, bundle.class_names)
    cmp = compare_prediction(pred, bundle.test_y[idx], bundle.task, bundle.class_names)
    p1, p2, p3 = st.columns(3)
    if bundle.task == "classification":
        p1.metric("True Class", cmp["true_label"])
        p2.metric("Predicted Class", cmp["predicted"])
        p3.metric("Confidence", f"{cmp['confidence']:.2%}")
        st.success("Correct prediction!") if cmp["is_correct"] else st.error("Incorrect.")
        st.bar_chart(pd.Series(pred["probs"], name="Probability"))
    else:
        p1.metric("True Value", f"{cmp['true_value']:.4f}")
        p2.metric("Predicted Value", f"{cmp['predicted']:.4f}")
        p3.metric("Absolute Error", f"{cmp['abs_error']:.4f}")


def render_vision_tester(bundle: VisionBundle, model: nn.Module) -> None:
    """Test any image from the held-out vision test split or upload a new image."""
    st.subheader("Test an Image (Test Set or Upload)")
    c_pick, c_up = st.columns(2)
    max_idx = len(bundle.test_paths) - 1
    if max_idx > 0:
        idx = c_pick.slider("Select test image index", 0, max_idx, 0, key="vis_test_idx")
    else:
        idx = 0
        c_pick.caption("Showing the only image in the test split (index 0).")
    uploaded = c_up.file_uploader(
        "Or upload your own image", type=["png", "jpg", "jpeg", "webp"], key="vis_upload"
    )

    if uploaded is not None:
        img = Image.open(uploaded)
        true_idx: int | None = None
        caption = f"Uploaded: {uploaded.name}"
    else:
        img_path = bundle.test_paths[idx]
        img = Image.open(img_path)
        true_idx = bundle.test_labels[idx]
        caption = f"Test #{idx}: {img_path.name}"

    pred = predict_image(model, img, bundle.eval_transform, bundle.class_names)
    c_img, c_res = st.columns([1, 2])
    c_img.image(img, caption=caption, width=220)
    with c_res:
        p1, p2, p3 = st.columns(3)
        if true_idx is not None:
            cmp = compare_prediction(pred, true_idx, "classification", bundle.class_names)
            p1.metric("True Class", cmp["true_label"])
            p2.metric("Predicted Class", cmp["predicted"])
            p3.metric("Confidence", f"{cmp['confidence']:.2%}")
            st.success("Correct prediction!") if cmp["is_correct"] else st.error("Incorrect.")
        else:
            p1.metric("True Class", "Unknown (Upload)")
            p2.metric("Predicted Class", pred["prediction"])
            p3.metric("Confidence", f"{pred['confidence']:.2%}")
        st.bar_chart(pd.Series(pred["probs"], name="Probability"))

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.components import render_evaluation_panel, render_training_curves, render_vision_tester
from src.cnn import CNN
from src.metrics import evaluate_model
from src.mlp import MLP
from src.trainer import train_model
from src.vision_data import (
    extract_vision_zip,
    inspect_vision_folder,
    list_vision_datasets,
    load_vision_bundle,
)

# === Member 2: Secondary GUI — Vision Data Picker & Augmentation Config ===


def _render_vision_data_config() -> tuple[Path, str, dict[str, Any]] | None:
    folders = list_vision_datasets()
    c_src, c_up = st.columns(2)
    selected = c_src.selectbox(
        "Dataset (data/vision)", folders, format_func=lambda p: p.name, key="vis_folder"
    )
    uploaded_zip = c_up.file_uploader("Or upload image dataset (.zip)", type="zip", key="vis_zip")

    if uploaded_zip is not None:
        try:
            folder_path = extract_vision_zip(uploaded_zip.getvalue())
            ds_name = uploaded_zip.name
        except Exception as exc:
            st.error(f"Could not extract zip archive: {exc}")
            return None
    elif selected is not None:
        folder_path, ds_name = selected, selected.name
    else:
        st.info("Add class-organized image folders inside data/vision/ or upload a .zip.")
        return None

    try:
        info = inspect_vision_folder(folder_path)
    except ValueError as exc:
        st.error(str(exc))
        return None

    counts_text = ", ".join(f"{k}: {v}" for k, v in info["class_counts"].items())
    st.caption(
        f"Detected `{ds_name}` — **{info['total_images']} images** across "
        f"**{len(info['class_counts'])} classes** ({counts_text})"
    )
    d1, d2, d3, d4 = st.columns(4)
    image_size = int(d1.selectbox("Image size", [32, 64], key="vis_size"))
    batch_size = int(d2.selectbox("Batch size", [16, 32], index=1, key="vis_bs"))
    split_lbl = d3.selectbox(
        "Split (Train / Val / Test)", ["70 / 15 / 15", "80 / 10 / 10"], key="vis_split"
    )
    augmentation = d4.selectbox(
        "Data Augmentation", ["None", "Horizontal Flip", "Flip + Rotation"], key="vis_aug"
    )
    cfg = {
        "image_size": image_size,
        "batch_size": batch_size,
        "augmentation": augmentation,
        "val_test_ratio": 0.30 if split_lbl == "70 / 15 / 15" else 0.20,
    }
    return folder_path, ds_name, cfg


# === Member 4: Secondary GUI — CNN/MLP Controls, Layer Summary & Run ===


def render_vision_view() -> None:
    picked = _render_vision_data_config()
    if picked is None:
        return
    folder_path, ds_name, cfg = picked

    st.markdown("**Model & Training (CNN vs. Flattened MLP)**")
    c1, c2, c3, c4 = st.columns(4)
    arch = c1.selectbox("Model", ["CNN", "MLP (Flattened)"], key="vis_arch")
    epochs = int(c2.number_input("Epochs", 1, 50, 10, key="vis_epochs"))
    lr = float(c3.number_input("Learning rate", 1e-5, 1.0, 0.001, format="%.5f", key="vis_lr"))
    weight_decay = float(c4.selectbox("L2 Weight Decay", [0.0, 1e-4, 1e-3, 1e-2], key="vis_wd"))
    c5, c6 = st.columns(2)
    dropout = float(c5.slider("Dropout", 0.0, 0.6, 0.2, 0.05, key="vis_dropout"))
    early_stopping = c6.checkbox("Early Stopping (patience=5)", value=False, key="vis_es")

    if st.button("Train & Evaluate", type="primary", key="vis_run"):
        try:
            with st.spinner(f"Training {arch}..."):
                bundle = load_vision_bundle(folder_path, **cfg)
                img_size = bundle.image_size
                if arch == "CNN":
                    model: CNN | MLP = CNN(bundle.num_classes, bundle.in_channels, dropout=dropout)
                else:
                    model = MLP(
                        bundle.in_channels * img_size * img_size,
                        [128, 64],
                        bundle.num_classes,
                        dropout=dropout,
                        flatten=True,
                    )
                train_out = train_model(
                    model,
                    bundle.train_loader,
                    bundle.val_loader,
                    task="classification",
                    epochs=epochs,
                    lr=lr,
                    weight_decay=weight_decay,
                    early_stopping=early_stopping,
                )
                result = evaluate_model(
                    train_out, bundle.test_loader, "classification", bundle.class_names
                )
        except ValueError as exc:
            st.error(f"Configuration error: {exc}")
            return
        st.session_state["vis_state"] = {
            "bundle": bundle,
            "result": result,
            "name": ds_name,
            "arch": arch,
        }
        st.session_state["vis_test_idx"] = 0

    state = st.session_state.get("vis_state")
    if state is None:
        return

    bundle, result = state["bundle"], state["result"]
    sc = bundle.split_counts
    st.divider()
    st.caption(
        f"Dataset: `{state['name']}` | Model: `{state['arch']}` | "
        f"Image size: `{bundle.image_size}x{bundle.image_size}` | "
        f"Augmentation: `{bundle.augmentation}` | "
        f"Split: `{sc['train']} train / {sc['val']} val / {sc['test']} test`"
    )
    render_evaluation_panel(result, "classification", bundle.class_names)
    render_training_curves(result["history"], "classification")
    with st.expander(f"{state['arch']} Layer Summary"):
        model_obj = result["model"]
        if isinstance(model_obj, CNN):
            rows = model_obj.layer_summary(bundle.image_size)
        else:
            rows = model_obj.layer_summary(
                (bundle.in_channels, bundle.image_size, bundle.image_size)
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.divider()
    render_vision_tester(bundle, result["model"])

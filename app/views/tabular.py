from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.components import render_evaluation_panel, render_tabular_tester, render_training_curves
from src.metrics import evaluate_model
from src.mlp import MLP
from src.tabular_data import (
    list_tabular_datasets,
    prepare_tabular_bundle,
    read_tabular_df,
    suggest_drop_cols,
    suggest_target_col,
    suggest_task,
)
from src.trainer import train_model

# === Member 1: Secondary GUI — Tabular Data Picker & Config ===


def _render_tabular_data_config() -> tuple[pd.DataFrame, str, dict[str, Any]] | None:
    files = list_tabular_datasets()
    c_src, c_up = st.columns(2)
    selected = c_src.selectbox(
        "Dataset (data/tabular)", files, format_func=lambda p: p.name, key="tab_file"
    )
    uploaded = c_up.file_uploader("Or upload CSV", type="csv", key="tab_upload")

    if uploaded is not None:
        raw_source: str | bytes = uploaded.getvalue()
        ds_name, ds_key = uploaded.name, f"up_{uploaded.name}_{uploaded.size}"
    elif selected is not None:
        raw_source, ds_name, ds_key = str(selected), selected.name, f"file_{selected.name}"
    else:
        st.info("Add a CSV to data/tabular/ or upload one above.")
        return None

    try:
        df = read_tabular_df(raw_source)
    except Exception as exc:
        st.error(f"Could not read CSV '{ds_name}': {exc}")
        return None
    if df.empty or df.shape[1] < 2:
        st.error("Dataset must have at least 1 row and 2 columns.")
        return None

    st.caption(f"Loaded `{ds_name}` — **{df.shape[0]} rows × {df.shape[1]} columns**")
    with st.expander("Preview Dataset (first 5 rows)"):
        st.dataframe(df.head(), width="stretch")

    cols = list(df.columns)
    default_target = suggest_target_col(df)
    d1, d2, d3 = st.columns(3)
    target_col = d1.selectbox(
        "Target column", cols, index=cols.index(default_target), key=f"tab_target_{ds_key}"
    )
    task_opts = ["classification", "regression"]
    task = d2.selectbox(
        "Task",
        task_opts,
        index=task_opts.index(suggest_task(df[target_col])),
        key=f"tab_task_{ds_key}_{target_col}",
    )
    candidates = [c for c in cols if c != target_col]
    drop_cols = d3.multiselect(
        "Drop columns (IDs / free text)",
        candidates,
        default=suggest_drop_cols(df, target_col),
        key=f"tab_drop_{ds_key}_{target_col}",
    )
    d4, d5 = st.columns(2)
    split_lbl = d4.selectbox("Split (Train / Val / Test)", ["70 / 15 / 15", "80 / 10 / 10"])
    batch_size = int(d5.selectbox("Batch size", [16, 32, 64], index=1, key="tab_bs"))
    cfg = {
        "target_col": target_col,
        "task": task,
        "drop_cols": drop_cols,
        "val_test_ratio": 0.30 if split_lbl == "70 / 15 / 15" else 0.20,
        "batch_size": batch_size,
    }
    return df, ds_name, cfg


# === Member 3: Secondary GUI — MLP Controls, Layer Summary & Run ===


def render_tabular_view() -> None:
    picked = _render_tabular_data_config()
    if picked is None:
        return
    df, ds_name, cfg = picked

    st.markdown("**Model & Training (MLP + Regularization)**")
    c1, c2, c3, c4 = st.columns(4)
    hidden_text = c1.text_input("Hidden layers", "64, 32", key="tab_hidden")
    activation = c2.selectbox("Activation", ["relu", "leaky_relu", "tanh", "gelu"], key="tab_act")
    epochs = int(c3.number_input("Epochs", 1, 200, 30, key="tab_epochs"))
    lr = float(c4.number_input("Learning rate", 1e-5, 1.0, 0.001, format="%.5f", key="tab_lr"))

    c5, c6, c7 = st.columns(3)
    dropout = float(c5.slider("Dropout", 0.0, 0.6, 0.0, 0.05, key="tab_dropout"))
    weight_decay = float(c6.selectbox("L2 Weight Decay", [0.0, 1e-4, 1e-3, 1e-2], key="tab_wd"))
    early_stopping = c7.checkbox("Early Stopping (patience=5)", value=False, key="tab_es")

    if st.button("Train & Evaluate", type="primary", key="tab_run"):
        try:
            hidden = [int(x.strip()) for x in hidden_text.split(",") if x.strip()]
            if not hidden or any(h <= 0 for h in hidden):
                raise ValueError("Enter positive integer layer sizes separated by commas.")
            with st.spinner("Preparing data and training MLP..."):
                bundle = prepare_tabular_bundle(df, **cfg)
                model = MLP(bundle.input_dim, hidden, bundle.output_dim, activation, dropout)
                train_out = train_model(
                    model,
                    bundle.train_loader,
                    bundle.val_loader,
                    task=bundle.task,
                    epochs=epochs,
                    lr=lr,
                    weight_decay=weight_decay,
                    early_stopping=early_stopping,
                )
                result = evaluate_model(
                    train_out, bundle.test_loader, bundle.task, bundle.class_names
                )
        except ValueError as exc:
            st.error(f"Configuration error: {exc}")
            return
        st.session_state["tab_state"] = {"bundle": bundle, "result": result, "name": ds_name}
        st.session_state["tab_test_idx"] = 0

    state = st.session_state.get("tab_state")
    if state is None:
        return

    bundle, result = state["bundle"], state["result"]
    sc = bundle.split_counts
    dropped = ", ".join(bundle.dropped_cols) if bundle.dropped_cols else "None"
    st.divider()
    st.caption(
        f"Dataset: `{state['name']}` | Task: `{bundle.task}` | Target: `{bundle.target_col}` | "
        f"Dropped: `{dropped}` | Features: `{bundle.input_dim}` | "
        f"Split: `{sc['train']} train / {sc['val']} val / {sc['test']} test`"
    )
    render_evaluation_panel(result, bundle.task, bundle.class_names)
    render_training_curves(result["history"], bundle.task)
    with st.expander("MLP Layer Summary"):
        st.dataframe(
            pd.DataFrame(result["model"].layer_summary((bundle.input_dim,))),
            hide_index=True,
            width="stretch",
        )
    st.divider()
    render_tabular_tester(bundle, result["model"])

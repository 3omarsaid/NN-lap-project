from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.datasets import inspect_vision_folder, list_vision_datasets, load_vision_data
from src.evaluation import verdict_label
from src.experiments import (
    SAVED_MODELS_DIR,
    BenchmarkResult,
    BenchmarkService,
    ModelStore,
    slugify_id,
)
from src.visualization import feature_maps_figure, history_figure, prediction_grid

# === Member 2: Vision Folder Picker & Result Grid ===


def _pick_vision_folder() -> Path | None:
    mode = st.segmented_control(
        "Dataset source",
        ["Folder datasets", "Custom folder path"],
        default="Folder datasets",
        required=True,
        key="vis_src",
    )
    if mode == "Folder datasets":
        folders = list_vision_datasets()
        if not folders:
            st.warning("No image class folders found in `data/vision/`.")
            return None
        return st.selectbox(
            "Image dataset (`data/vision/`)",
            folders,
            format_func=lambda p: p.name,
            key="vis_folder",
        )

    raw_path = st.text_input("Local folder path (<root>/<class>/*.png)", key="vis_custom_path")
    if not raw_path.strip():
        st.info("Enter a directory containing one subfolder per class.")
        return None
    return Path(raw_path.strip())


def _render_vision_result(result: BenchmarkResult, label: str) -> None:
    m = result.metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Accuracy", f"{m.get('accuracy', 0):.4f}")
    c2.metric("F1 Score", f"{m.get('f1', 0):.4f}")
    c3.metric("Val Loss", f"{m['val_loss']:.4f}")
    c4.metric("Parameters", f"{m['parameters']:,}")
    c5.metric("Status", verdict_label(m))

    for msg in m.get("diagnostics", []):
        st.warning(msg)

    if result.samples is not None and len(result.samples) > 0:
        stats = result.normalization_stats or {}
        st.plotly_chart(
            prediction_grid(
                result.samples,
                result.targets,
                result.predictions,
                result.class_names or [],
                stats.get("mean"),
                stats.get("std"),
            ),
            width="stretch",
            key=f"vis_grid_{label}",
        )
    if result.layer_summary:
        with st.expander(f"{label} layer summary"):
            st.dataframe(pd.DataFrame(result.layer_summary), width="stretch", hide_index=True)


# === Member 4: Vision Configs, Training & Live Image Tester ===


def render_vision_view() -> None:
    folder = _pick_vision_folder()
    if folder is None:
        return
    try:
        info = inspect_vision_folder(folder)
    except Exception as exc:
        st.error(f"Could not inspect folder: {exc}")
        return

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dataset", info.name)
        c2.metric("Classes", len(info.class_names))
        c3.metric("Total Images", f"{len(info.samples):,}")
        ch_lbl = "Grayscale (1ch)" if info.in_channels == 1 else "RGB (3ch)"
        c4.metric("Shape", f"{info.image_size[0]}×{info.image_size[1]} {ch_lbl}")
        st.caption("Classes: " + ", ".join(f"`{k}` ({v})" for k, v in info.class_counts.items()))

    run_mode = st.segmented_control(
        "Run mode",
        ["Compare MLP vs. CNN", "Single CNN", "Single MLP"],
        default="Compare MLP vs. CNN",
        required=True,
        key="vis_mode",
    )
    c1, c2, c3, c4 = st.columns(4)
    epochs = c1.slider("Epochs", 3, 25, 10, key="vis_epochs")
    max_samples = c2.slider(
        "Max images", 120, 2400, min(800, len(info.samples)), step=80, key="vis_max"
    )
    batch_size = c3.select_slider("Batch size", [16, 32, 64, 128], value=64, key="vis_bs")
    lr = c4.select_slider("Learning rate", [0.0005, 0.001, 0.003, 0.005], value=0.001, key="vis_lr")

    c5, c6, c7, c8 = st.columns(4)
    dropout = c5.slider("Dropout", 0.0, 0.5, 0.15, 0.05, key="vis_do")
    weight_decay = c6.select_slider(
        "L2 Weight Decay", [0.0, 1e-4, 1e-3, 1e-2], value=0.0, key="vis_wd"
    )
    base_ch = c7.select_slider(
        "CNN Base Filters", [8, 16, 32], value=16, key="vis_ch", disabled=(run_mode == "Single MLP")
    )
    mlp_str = c8.text_input(
        "MLP Hidden", "128, 64", key="vis_mlp_h", disabled=(run_mode == "Single CNN")
    )
    mlp_hidden = [int(x.strip()) for x in mlp_str.split(",") if x.strip().isdigit()] or [128, 64]

    cb1, cb2 = st.columns(2)
    augment = cb1.checkbox("Train Augmentation", value=False, key="vis_aug")
    early_stop = cb2.checkbox("Early Stopping (patience=5)", value=False, key="vis_es")

    def _vis_key(model_label: str) -> str:
        arch = f"ch={base_ch}" if model_label == "CNN" else f"h={mlp_hidden}"
        aug_tag = " aug" if augment else ""
        es_tag = " es" if early_stop else ""
        return (
            f"{info.name} | {model_label} | ep={epochs} lr={lr} "
            f"do={dropout} wd={weight_decay} {arch}{aug_tag}{es_tag}"
        )

    if st.button(
        "Train Vision Model(s)",
        type="primary",
        icon=":material/rocket_launch:",
        key="vis_train_btn",
    ):
        svc = BenchmarkService()
        store = ModelStore(SAVED_MODELS_DIR)
        exps = st.session_state.setdefault("experiments", {})
        if run_mode == "Compare MLP vs. CNN":
            pair = svc.compare_vision(
                folder,
                augment=augment,
                batch_size=batch_size,
                max_samples=max_samples,
                epochs=epochs,
                learning_rate=lr,
                dropout=dropout,
                weight_decay=weight_decay,
                early_stopping=early_stop,
                base_channels=base_ch,
                mlp_hidden=mlp_hidden,
            )
            for m_name, res in pair.items():
                vis_key = _vis_key(m_name)
                res.config["display_name"] = vis_key
                exps[vis_key] = res
                store.save(slugify_id(vis_key), res.config, res.history, res.metrics, res.model)
            st.session_state["last_vision"] = pair
            st.toast(f"Saved {len(pair)} vision experiments to disk.")
        else:
            m_key = "cnn" if run_mode == "Single CNN" else "mlp"
            loaders = load_vision_data(
                folder, batch_size=batch_size, max_samples=max_samples, augment=augment
            )
            res = svc.run_vision_model(
                m_key,
                loaders,
                dataset_label=info.name,
                epochs=epochs,
                learning_rate=lr,
                dropout=dropout,
                weight_decay=weight_decay,
                early_stopping=early_stop,
                base_channels=base_ch,
                mlp_hidden=mlp_hidden,
            )
            vis_key = _vis_key(m_key.upper())
            res.config["display_name"] = vis_key
            exps[vis_key] = res
            store.save(slugify_id(vis_key), res.config, res.history, res.metrics, res.model)
            st.session_state["last_vision"] = {m_key.upper(): res}
            st.toast(f"Saved experiment: {vis_key}")

    last = st.session_state.get("last_vision")
    if last:
        if len(last) > 1:
            mlp_p = last["MLP"].metrics["parameters"]
            cnn_p = max(1, last["CNN"].metrics["parameters"])
            st.info(
                f"CNN uses **{mlp_p / cnn_p:.1f}× fewer parameters** than flattened MLP "
                f"(`{cnn_p:,}` vs `{mlp_p:,}`)."
            )
        st.plotly_chart(
            history_figure({k: v.history for k, v in last.items()}, "val_accuracy"),
            width="stretch",
            key="vis_hist",
        )
        tabs = st.tabs(list(last.keys()))
        for tab, (lbl, res) in zip(tabs, last.items()):
            with tab:
                _render_vision_result(res, lbl)

        test_model_key = "CNN" if "CNN" in last else next(iter(last))
        with st.expander("Test trained model on an uploaded image", expanded=True):
            up_img = st.file_uploader(
                "Upload an image (PNG/JPG)", type=["png", "jpg", "jpeg"], key="vis_test_up"
            )
            if up_img is not None:
                img = Image.open(up_img)
                out = BenchmarkService.predict_single_image(last[test_model_key], img)
                col_i, col_p = st.columns([1, 2])
                col_i.image(img, caption=f"Prediction: {out['predicted_class']}", width=160)
                col_p.json(out["probabilities"])
                if "feature_maps" in out:
                    for idx, (block_title, fmap_tensor) in enumerate(out["feature_maps"].items()):
                        st.plotly_chart(
                            feature_maps_figure(fmap_tensor, title=block_title),
                            width="stretch",
                            key=f"vis_fmaps_{test_model_key}_{idx}",
                        )

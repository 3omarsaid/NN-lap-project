from __future__ import annotations

import pandas as pd
import streamlit as st

from src.datasets import TabularData, list_tabular_datasets, load_tabular_csv
from src.evaluation import verdict_label
from src.experiments import (
    SAVED_MODELS_DIR,
    BenchmarkResult,
    BenchmarkService,
    ModelStore,
    slugify_id,
)
from src.visualization import confusion_matrix_figure, feature_correlation_figure, history_figure

# === Member 1: Tabular Dataset Picker & Preview ===


def _pick_tabular_data() -> TabularData | None:
    src_mode = st.segmented_control(
        "Dataset source",
        ["Folder CSVs", "Upload CSV"],
        default="Folder CSVs",
        required=True,
        key="tab_src",
    )
    if src_mode == "Folder CSVs":
        files = list_tabular_datasets()
        if not files:
            st.warning("No CSV files found in `data/tabular/`.")
            return None
        chosen = st.selectbox(
            "CSV file (`data/tabular/`)", files, format_func=lambda p: p.stem, key="tab_csv"
        )
        raw_df = pd.read_csv(chosen)
        name = chosen.stem
    else:
        up = st.file_uploader("Upload any tabular CSV", type="csv", key="tab_upload")
        if up is None:
            st.info("Upload any `.csv` file to auto-detect features and train an MLP.")
            return None
        raw_df = pd.read_csv(up)
        name = up.name.removesuffix(".csv")

    c1, c2 = st.columns(2)
    default_idx = len(raw_df.columns) - 1
    for i, col in enumerate(raw_df.columns):
        if col.lower() in {"target", "label", "class", "y", "mpg", "species", "charges"}:
            default_idx = i
            break
    target_col = c1.selectbox(
        "Target column", list(raw_df.columns), index=default_idx, key=f"tgt_{name}"
    )
    task = c2.selectbox("Task type", ["auto", "classification", "regression"], key=f"task_{name}")
    return load_tabular_csv(raw_df, target_col=target_col, task=task, name=name)


# === Member 3: Tabular Results & Sample Tester ===


def _render_result(result: BenchmarkResult, label: str) -> None:
    m = result.metrics
    is_reg = result.config.get("task") == "regression"
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(
        "Test R²" if is_reg else "Test Accuracy", f"{m.get('r2' if is_reg else 'accuracy', 0):.4f}"
    )
    c2.metric("MSE" if is_reg else "F1 Score", f"{m.get('mse' if is_reg else 'f1', 0):.4f}")
    c3.metric("Train / Val Loss", f"{m['train_loss']:.3f} / {m['val_loss']:.3f}")
    c4.metric("Gen Gap", f"{m['generalization_gap']:.4f}")
    c5.metric("Parameters", f"{m['parameters']:,}")
    c6.metric("Status", verdict_label(m))

    for msg in m.get("diagnostics", []):
        st.warning(msg)

    left, right = st.columns(2)
    left.plotly_chart(
        history_figure({label: result.history}, metric="val_loss"),
        width="stretch",
        key=f"tab_hist_{label}",
    )
    if is_reg:
        df_cmp = pd.DataFrame(
            {
                "True": result.targets.numpy().ravel(),
                "Predicted": result.predictions.numpy().ravel(),
            }
        )
        right.scatter_chart(df_cmp, x="True", y="Predicted")
    else:
        right.plotly_chart(
            confusion_matrix_figure(m["confusion_matrix"], result.class_names or []),
            width="stretch",
            key=f"tab_cm_{label}",
        )

    if result.layer_summary:
        with st.expander("Model layers & parameters"):
            st.dataframe(pd.DataFrame(result.layer_summary), width="stretch", hide_index=True)


def _render_sample_tester(result: BenchmarkResult) -> None:
    if result.raw_test_df is None or result.raw_test_df.empty:
        return
    with st.expander("Test trained model on a held-out sample", expanded=True):
        idx = st.number_input(
            "Test row index", 0, len(result.raw_test_df) - 1, 0, key="tab_row_idx"
        )
        row = result.raw_test_df.iloc[int(idx)].to_dict()
        edited = {}
        cols = st.columns(min(4, max(1, len(row))))
        for i, (k, v) in enumerate(row.items()):
            col = cols[i % len(cols)]
            if isinstance(v, (int, float)) and not pd.isna(v):
                edited[k] = col.number_input(k, value=float(v), key=f"inp_{k}_{idx}")
            else:
                edited[k] = col.text_input(
                    k, value="" if pd.isna(v) else str(v), key=f"inp_{k}_{idx}"
                )
        if st.button("Predict sample", icon=":material/play_arrow:", key="tab_predict_btn"):
            out = BenchmarkService.predict_single_tabular(result, edited)
            if out["task"] == "regression":
                actual = float(result.targets[int(idx)].item())
                st.success(f"Predicted: **{out['prediction']:.3f}** | Actual: **{actual:.3f}**")
            else:
                actual_idx = int(result.targets[int(idx)].item())
                actual_lbl = (result.class_names or [str(actual_idx)])[actual_idx]
                st.success(f"Predicted: **{out['predicted_class']}** | Actual: **{actual_lbl}**")
                st.json(out["probabilities"])


# === Member 5: Tabular Training Controls & Execution ===


def render_tabular_view() -> None:
    data = _pick_tabular_data()
    if data is None:
        return

    with st.container(border=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Dataset", data.name)
        m2.metric("Detected Task", data.task.title())
        m3.metric("Samples", f"{len(data.y):,}")
        m4.metric("Features / Missing", f"{len(data.feature_names or [])} / {data.missing_values}")
        with st.expander("Preview data & feature correlations"):
            st.dataframe(data.x.head(8), width="stretch")
            st.plotly_chart(
                feature_correlation_figure(data.x, data.y, data.task),
                width="stretch",
                key=f"tab_corr_{data.name}",
            )

    mode = st.segmented_control(
        "Experiment mode",
        ["Single MLP", "4-Way Overfitting Suite"],
        default="Single MLP",
        required=True,
        key="tab_mode",
    )
    c1, c2, c3, c4 = st.columns(4)
    hidden_str = c1.text_input("Hidden layers", "64, 32", key="tab_hidden")
    epochs = c2.slider("Epochs", 10, 200, 60, key="tab_epochs")
    dropout = c3.slider(
        "Dropout", 0.0, 0.7, 0.0, 0.05, key="tab_do", disabled=(mode != "Single MLP")
    )
    weight_decay = c4.select_slider(
        "L2 Weight Decay", [0.0, 1e-4, 1e-3, 1e-2], key="tab_wd", disabled=(mode != "Single MLP")
    )

    c5, c6, c7 = st.columns(3)
    activation = c5.selectbox("Activation", ["relu", "tanh", "gelu"], key="tab_act")
    lr = c6.select_slider(
        "Learning rate", [0.001, 0.003, 0.005, 0.01, 0.03], value=0.005, key="tab_lr"
    )
    early_stop = c7.checkbox(
        "Early Stopping (patience=10)", value=False, key="tab_es", disabled=(mode != "Single MLP")
    )
    hidden = [int(x.strip()) for x in hidden_str.split(",") if x.strip().isdigit()] or [64, 32]

    if st.button(
        "Train Tabular Model(s)",
        type="primary",
        icon=":material/rocket_launch:",
        key="tab_train_btn",
    ):
        svc = BenchmarkService()
        store = ModelStore(SAVED_MODELS_DIR)
        exps = st.session_state.setdefault("experiments", {})
        if mode == "Single MLP":
            res = svc.run_tabular(
                data,
                hidden_layers=hidden,
                activation=activation,
                dropout=dropout,
                weight_decay=weight_decay,
                early_stopping=early_stop,
                epochs=epochs,
                learning_rate=lr,
            )
            key = f"{data.name} | MLP {hidden} | do={dropout} wd={weight_decay} es={early_stop}"
            res.config["display_name"] = key
            exps[key] = res
            store.save(slugify_id(key), res.config, res.history, res.metrics, res.model)
            st.session_state["last_tabular"] = {key: res}
            st.toast(f"Saved experiment: {key}")
        else:
            suite = svc.run_overfitting_suite(data, epochs=epochs, hidden_layers=hidden)
            for arm_name, res in suite.items():
                arm_key = f"{data.name} | {arm_name}"
                res.config["display_name"] = arm_key
                exps[arm_key] = res
                store.save(slugify_id(arm_key), res.config, res.history, res.metrics, res.model)
            st.session_state["last_tabular"] = suite
            st.toast(f"Saved {len(suite)} suite experiments to disk.")

    last = st.session_state.get("last_tabular")
    if last:
        if len(last) == 1:
            lbl, res = next(iter(last.items()))
            _render_result(res, lbl)
            _render_sample_tester(res)
        else:
            st.plotly_chart(
                history_figure({k: v.history for k, v in last.items()}, "val_loss"),
                width="stretch",
                key="tab_suite_hist",
            )
            tabs = st.tabs(list(last.keys()))
            for tab, (lbl, res) in zip(tabs, last.items()):
                with tab:
                    _render_result(res, lbl)

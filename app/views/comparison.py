from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from src.evaluation import verdict_label
from src.experiments import (
    SAVED_MODELS_DIR,
    BenchmarkResult,
    BenchmarkService,
    ModelStore,
    select_best_experiment,
    slugify_id,
)
from src.visualization import comparison_bar_figure, history_figure


def _collect_runs(store: ModelStore) -> dict[str, dict[str, Any]]:
    """Combine live session runs with saved runs on disk, deduplicated by id."""
    live: dict[str, BenchmarkResult] = st.session_state.get("experiments", {})
    runs: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()

    for key, res in live.items():
        mid = slugify_id(key)
        seen_ids.add(mid)
        runs[key] = {
            "source": "Live",
            "model_id": mid,
            "config": res.config,
            "history": res.history,
            "metrics": res.metrics,
            "result": res,
        }

    for mid in store.list_models():
        if mid in seen_ids:
            continue
        meta = store.load_metadata(mid)
        label = str(meta["config"].get("display_name") or mid)
        runs[label] = {
            "source": "Saved",
            "model_id": mid,
            "config": meta["config"],
            "history": meta["history"],
            "metrics": meta["metrics"],
            "result": None,
        }
    return runs


def _render_reuse_tester(selected_key: str, res: BenchmarkResult | None) -> None:
    st.markdown(f"**Test / Reuse Selected Model:** `{selected_key}`")
    if res is None:
        st.info(
            "Loaded from disk (`artifacts/saved_models/`). You can download its `.pt` checkpoint "
            "or re-train it in the current session to run live sample inference."
        )
        return
    if res.config.get("modality") == "vision":
        up = st.file_uploader("Upload test image", type=["png", "jpg", "jpeg"], key="cmp_vis_up")
        if up is not None:
            img = Image.open(up)
            out = BenchmarkService.predict_single_image(res, img)
            st.success(f"Predicted class: **{out['predicted_class']}**")
            st.json(out["probabilities"])
    elif res.raw_test_df is not None and not res.raw_test_df.empty:
        idx = st.number_input(
            "Held-out test row index", 0, len(res.raw_test_df) - 1, 0, key="cmp_row_idx"
        )
        row = res.raw_test_df.iloc[int(idx)].to_dict()
        st.caption(f"Sample features: {row}")
        if st.button(
            "Run inference with this model", icon=":material/play_arrow:", key="cmp_run_inf"
        ):
            out = BenchmarkService.predict_single_tabular(res, row)
            if out["task"] == "regression":
                actual_val = float(res.targets[int(idx)])
                st.success(f"Predicted: **{out['prediction']:.3f}** | Actual: **{actual_val:.3f}**")
            else:
                actual = (res.class_names or [str(int(res.targets[int(idx)]))])[
                    int(res.targets[int(idx)])
                ]
                st.success(f"Predicted: **{out['predicted_class']}** | Actual: **{actual}**")
                st.json(out["probabilities"])


def render_comparison_view() -> None:
    st.subheader("Compare Runs, Pick the Best Model & Export", anchor=False)
    store = ModelStore(SAVED_MODELS_DIR)
    runs = _collect_runs(store)

    if not runs:
        st.info(
            "Train at least one Tabular or Vision experiment first. "
            "Every run is saved automatically and appears here for comparison."
        )
    else:
        datasets = sorted({str(r["config"].get("dataset", "unknown")) for r in runs.values()})
        chosen_ds = st.selectbox("Filter by dataset (fair comparison)", datasets, key="cmp_ds")
        ds_runs = {k: r for k, r in runs.items() if str(r["config"].get("dataset")) == chosen_ds}

        best_key, _, reason = select_best_experiment(ds_runs)
        with st.container(border=True):
            st.markdown(f"### 🏆 Best Model: `{best_key}`")
            st.caption(reason)

        rows = []
        for k, r in ds_runs.items():
            cfg, m = r["config"], r["metrics"]
            rows.append(
                {
                    "Experiment": k,
                    "Source": r["source"],
                    "Model": str(cfg.get("model_type", "mlp")).upper(),
                    "Dropout": cfg.get("dropout", 0.0),
                    "L2": cfg.get("weight_decay", 0.0),
                    "Early Stop": cfg.get("early_stopping", False),
                    "Params": m.get("parameters"),
                    "Train Loss": round(float(m.get("train_loss", 0.0)), 4),
                    "Val Loss": round(float(m.get("val_loss", 0.0)), 4),
                    "Gen Gap": round(float(m.get("generalization_gap", 0.0)), 4),
                    "Test Score": round(float(m.get("accuracy", m.get("r2", 0.0))), 4),
                    "F1": round(float(m["f1"]), 4) if "f1" in m else None,
                    "Status": verdict_label(m),
                }
            )
        df = (
            pd.DataFrame(rows)
            .set_index("Experiment")
            .sort_values(by=["Test Score", "Val Loss"], ascending=[False, True])
        )
        st.dataframe(df, width="stretch")

        c_bar, c_curve = st.columns(2)
        c_bar.plotly_chart(comparison_bar_figure(df), width="stretch", key=f"cmp_bar_{chosen_ds}")
        curve_metric = c_curve.selectbox(
            "Learning curve metric",
            ["val_loss", "train_loss", "val_accuracy", "train_accuracy"],
            key="cmp_metric",
        )
        c_curve.plotly_chart(
            history_figure({k: ds_runs[k]["history"] for k in df.index}, metric=curve_metric),
            width="stretch",
            key=f"cmp_curve_{chosen_ds}_{curve_metric}",
        )

        st.divider()
        keys = list(df.index)
        default_idx = keys.index(best_key) if best_key in keys else 0
        chosen_key = st.selectbox(
            "Select model to reuse or export", keys, index=default_idx, key="cmp_pick"
        )
        chosen = ds_runs[chosen_key]
        safe_id = chosen["model_id"]

        c_act, c_test = st.columns([1, 1])
        with c_act, st.container(border=True):
            st.markdown("**Export & Manage Saved Model**")
            if chosen["result"] is not None:
                model_obj = chosen["result"].model
            else:
                model_obj, _, _, _ = store.load_model(safe_id)

            ckpt_bytes = ModelStore.export_checkpoint_bytes(
                model_obj, chosen["config"], chosen["metrics"]
            )
            st.download_button(
                "Download Final Model (.pt)",
                ckpt_bytes,
                file_name=f"{safe_id}.pt",
                mime="application/octet-stream",
                icon=":material/download:",
            )
            if st.button("Delete saved experiment", icon=":material/delete:", key="cmp_del_btn"):
                store.delete(safe_id)
                st.session_state.get("experiments", {}).pop(chosen_key, None)
                st.rerun()

            with st.expander("How to load this `.pt` model in Python"):
                st.code(
                    "import torch\n"
                    "from src.experiments import ModelStore\n\n"
                    f"ckpt = torch.load('{safe_id}.pt', map_location='cpu', weights_only=True)\n"
                    "model = ModelStore.build_model(ckpt['config'])\n"
                    "model.load_state_dict(ckpt['state_dict'])\n"
                    "model.eval()",
                    language="python",
                )

        with c_test, st.container(border=True):
            _render_reuse_tester(chosen_key, chosen["result"])

    st.divider()
    with st.expander("Upload a `.pt` checkpoint to inspect"):
        up_pt = st.file_uploader("Upload `.pt` checkpoint", type="pt", key="cmp_pt_upload")
        if up_pt is not None:
            _, cfg, mets = ModelStore.load_checkpoint_bytes(up_pt.getvalue())
            m_lbl = cfg.get("model_type", "model").upper()
            d_lbl = cfg.get("dataset", "dataset")
            st.success(f"Loaded `{m_lbl}` for `{d_lbl}`")
            st.json({"config": cfg, "metrics": mets})

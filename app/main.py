from __future__ import annotations

import streamlit as st

from app.views.comparison import render_comparison_view
from app.views.tabular import render_tabular_view
from app.views.vision import render_vision_view
from src.training import get_device_label

st.set_page_config(
    page_title="NeuroBenchmark Lab — PyTorch Deep Learning Workbench",
    page_icon=":material/neurology:",
    layout="wide",
)

device_label = get_device_label()

with st.sidebar:
    st.header("NeuroBenchmark Lab", anchor=False)
    st.caption("PyTorch architecture & generalization lab")
    st.badge(
        f"Compute: {device_label}",
        icon=":material/memory:",
        color="green" if "CUDA" in device_label else "blue",
    )
    st.markdown(
        "- **Tabular & Overfitting:** Generic CSV loader + MLP + Dropout, L2 & Early Stopping.\n"
        "- **Vision (MLP vs. CNN):** Generic image-folder loader + spatial feature maps.\n"
        "- **Compare & Export:** Rank models on the same dataset, "
        "test the winner, and export `.pt`."
    )

st.title(":material/neurology: NeuroBenchmark Lab", anchor=False)
st.caption(f"Generic PyTorch Deep Learning Lab | Compute: {device_label}")

tab_tabular, tab_vision, tab_compare = st.tabs(
    [
        ":material/table_chart: Tabular & Overfitting",
        ":material/image_search: Vision: MLP vs. CNN",
        ":material/compare_arrows: Compare & Export Best Model",
    ]
)
with tab_tabular:
    render_tabular_view()
with tab_vision:
    render_vision_view()
with tab_compare:
    render_comparison_view()

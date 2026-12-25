# === Member 7: Secondary GUI — App Shell & Layout ===
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.views.tabular import render_tabular_view  # noqa: E402
from app.views.vision import render_vision_view  # noqa: E402
from src.trainer import get_device_label  # noqa: E402

st.set_page_config(page_title="Deep Learning PoC", layout="wide")
st.title("Deep Learning PoC")
st.caption(f"7-member balanced PyTorch workbench | Compute: {get_device_label()}")

tab_tabular, tab_vision = st.tabs(["Tabular (MLP & Regularization)", "Vision (CNN vs MLP)"])
with tab_tabular:
    render_tabular_view()
with tab_vision:
    render_vision_view()

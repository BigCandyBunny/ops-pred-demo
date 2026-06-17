"""Page: Case A — Predictive Failure Agent (O&G wells).

Thin page wrapper — owns set_page_config, then delegates to the view's render().
A path bootstrap lets this run both via the multipage home (``app.py``) and directly
(``uv run streamlit run pages/1_Case_A_O&G_Wells.py``).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Case A — Predictive Failure Agent (O&G)", layout="wide")

from apps.case_a import render  # noqa: E402

render()

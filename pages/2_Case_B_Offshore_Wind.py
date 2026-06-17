"""Page: Case B — Offshore-wind energy system.

Thin page wrapper — owns set_page_config, then delegates to the view's render().
A path bootstrap lets this run both via the multipage home (``app.py``) and directly
(``uv run streamlit run pages/2_Case_B_Offshore_Wind.py``).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Case B — Offshore-wind Energy System", layout="wide")

from apps.case_b import render  # noqa: E402

render()

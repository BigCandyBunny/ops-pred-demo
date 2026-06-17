"""Trusted Operational AI & Predictive Maintenance — workshop home (multipage entry).

The landing page. The two case demos are Streamlit *pages* (see ``pages/``) and appear
in the left sidebar; pick one to run it. Each page is a thin view over the
UI-agnostic core in ``src/ops_pred`` — swapping Streamlit for Dash later is a re-skin,
not a rewrite.

    uv run streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Trusted Operational AI & PdM — Workshop", layout="wide")

st.title("Trusted Operational AI & Predictive Maintenance")
st.caption(
    "Two case apps that put an AI agent **in the operational loop** — perceive → "
    "reason → act — and make every step *trustworthy*: calibrated confidence, "
    "explanations, drift monitoring, a staged human-oversight gate, a tamper-evident "
    "audit trail, and a governance map to EU AI Act / NIS2 / IEC 62443 / IEC 61400 / "
    "grid code."
)

st.info("**Pick a case from the sidebar** (Pages) to launch its demo.", icon="👈")

left, right = st.columns(2)
with left:
    st.subheader("🛢 Case A — Predictive Failure Agent (O&G wells)")
    st.markdown(
        "Event detection on the Petrobras **3W** dataset: classify the dynamical "
        "regime of a windowed sensor stream, surface *why* and *how sure*, and gate a "
        "human-approved CMMS work order. A before/after ROI panel quantifies "
        "reactive-vs-predictive maintenance.\n\n"
        "- **Perceive** — windowed sensor features (mean/std/**slope**)\n"
        "- **Reason** — calibrated fault probability + SHAP + PSI drift\n"
        "- **Act** — staged autonomy gate → audited work order"
    )
with right:
    st.subheader("🌬 Case B — Offshore-wind energy system")
    st.markdown(
        "The **full system**: per-component pre-failure classification + **conformal "
        "RUL** on wind SCADA, a failure-handling agent (derate / curtail / work order), "
        "and a higher-fidelity **battery + grid co-simulation** under a gated "
        "energy-management controller — where **PdM risk steers the dispatch**.\n\n"
        "- **Perceive** — power-curve residual + thermal-vs-ambient deltas\n"
        "- **Reason** — which component, how long (RUL band), why, in-distribution?\n"
        "- **Act** — protective control + energy-management dispatch, gated & audited"
    )

st.divider()
st.subheader("The shared trust spine")
st.markdown(
    "Both cases reuse one trust layer (`src/ops_pred/trust/`): a **staged autonomy "
    "ladder** (Observe → Recommend → Approve → Auto-bounded → Auto), **calibrated "
    "uncertainty** (temperature scaling) and **conformal prediction intervals**, "
    "**SHAP** explanations, **PSI** drift monitoring, a **hash-chained** audit trail, "
    "and a **governance** conformance map. The three audience tabs in each demo read "
    "the same result at three altitudes — *engineer · domain expert · decision-maker*."
)

st.divider()
st.caption(
    "Runs with **synthetic** data out of the box (no download); drop real data into "
    "`data/raw/` (3W) or `data/raw_wind/` (EDP) to switch. See `docs/` for the "
    "demo narratives and slide outlines. Honest by design: metrics' scope is labelled, "
    "the audit chain is tamper-evident (not non-repudiating), and conformal coverage "
    "caveats are surfaced rather than hidden."
)

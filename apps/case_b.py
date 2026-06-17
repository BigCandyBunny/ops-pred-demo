"""Case B — Offshore-wind energy system: thin Streamlit view.

A re-skinnable view over the UI-agnostic core. All analytics/figures come from
``ops_pred.case_b_wind``; this file only wires widgets to the pipeline and renders
Plotly figures via :func:`render`, which the multipage home (``app.py`` -> Pages)
calls. The caller owns ``st.set_page_config``. Launch the workshop with:

    uv run streamlit run app.py
"""
import pandas as pd
import streamlit as st

from ops_pred.case_b_wind.data import DATA_ROOT_WIND, data_source
from ops_pred.case_b_wind.pipeline import build_case_b
from ops_pred.trust.autonomy import AutonomyLevel, Guardrails


@st.cache_data(show_spinner="Loading SCADA, training PdM models, running co-simulation…")
def _pipeline(window, step, autonomy_name, min_conf, max_sev, max_cost, allow_irrev,
              risk_threshold, export_demand, seed):
    guardrails = Guardrails(
        min_confidence=min_conf, max_auto_severity=max_sev,
        max_auto_cost_eur=max_cost, allow_irreversible_auto=allow_irrev,
    )
    return build_case_b(
        root=DATA_ROOT_WIND, window=window, step=step,
        autonomy_level=AutonomyLevel[autonomy_name], guardrails=guardrails,
        risk_threshold=risk_threshold, export_demand_kw=export_demand, seed=seed,
    )


def render():
    """Render the full Case B view (sidebar + audience/system tabs). No set_page_config."""
    # ----------------------------------------------------------------- sidebar
    st.sidebar.title("Configuration")
    src = data_source(DATA_ROOT_WIND)
    st.sidebar.caption(
        f"Data source: **{src}**" +
        ("" if src == "real" else " — drop EDP parquet into `data/raw_wind/` for real data")
    )

    st.sidebar.subheader("Autonomy & guardrails")
    autonomy_name = st.sidebar.selectbox(
        "Autonomy level", [lvl.name for lvl in AutonomyLevel], index=AutonomyLevel.AUTO_BOUNDED
    )
    min_conf = st.sidebar.slider("Min confidence to auto-act", 0.0, 1.0, 0.70, 0.05)
    max_sev = st.sidebar.slider("Max auto severity", 1, 5, 3)
    max_cost = st.sidebar.number_input("Max auto cost (€)", 0.0, 1e7, 5_000.0, 500.0)
    allow_irrev = st.sidebar.checkbox("Allow irreversible auto-actions", value=False)
    risk_threshold = st.sidebar.slider("Fault-risk action threshold", 0.0, 1.0, 0.50, 0.05)

    st.sidebar.subheader("Dispatch")
    export_demand = st.sidebar.number_input("Export demand (kW)", 0.0, 3000.0, 1_200.0, 100.0)

    st.sidebar.subheader("Feature window")
    window = st.sidebar.slider("Window (samples)", 6, 48, 18, 2)
    step = st.sidebar.slider("Step (stride)", 1, 12, 6, 1)

    # ----------------------------------------------------------------- pipeline
    try:
        res = _pipeline(window, step, autonomy_name, min_conf, max_sev, max_cost,
                        allow_irrev, risk_threshold, export_demand, 0)
    except ValueError as exc:
        st.error(f"Cannot build the demo from the loaded data: {exc}")
        st.stop()

    st.title("Offshore-wind Energy System — Trusted Operational AI")
    st.caption(
        "PdM + failure-handling + battery/grid co-simulation on wind SCADA: perceive → "
        "reason → act, with calibrated per-component risk, conformal RUL, drift "
        "monitoring, a staged autonomy gate, and a tamper-evident audit trail. "
        f"Held-out turbine: **{res.rep_turbine}**."
    )

    # headline metrics: best-component AUC, RUL coverage, energy delivered
    metric_scope = "held-out" if res.metrics_are_held_out else "in-sample"
    c1, c2, c3 = st.columns(3)
    if res.classifier_metrics:
        best_auc = max(m.auc for m in res.classifier_metrics.values())
        c1.metric(f"Best component AUC ({metric_scope})", f"{best_auc:.3f}")
    else:
        c1.metric("Best component AUC", "n/a")
    c2.metric("RUL band coverage", f"{res.rul_metrics.coverage:.0%}",
              f"MAE {res.rul_metrics.mae:.0f} h")
    c3.metric("Energy delivered onshore", f"{res.energy['delivered'] / 1000:.1f} MWh",
              f"curtailed {res.energy['curtailed'] / 1000:.1f} MWh")
    if not res.classifier_metrics:
        st.warning(
            f"Held-out turbine **{res.rep_turbine}** has no logged failures, so there are "
            "no per-component metrics to show. With real data, choose a turbine that has "
            "failures in its logbook."
        )
    elif not res.metrics_are_held_out:
        st.info(
            "Only one turbine in this dataset has logged failures, so no turbine-disjoint "
            "held-out split was possible — the metrics below are **in-sample** (optimistic)."
        )

    engineer, expert, system = st.tabs(
        ["🛠 Engineer", "🔬 Domain expert", "📊 Decision-maker / System"]
    )

    with engineer:
        st.subheader("Power curve (pre-failure underperformance)")
        st.plotly_chart(res.figures["power_curve"], width="stretch")
        st.subheader(f"Most informative feature: `{res.top_feature}`")
        st.plotly_chart(res.figures["degradation_trend"], width="stretch")

    with expert:
        st.subheader("Why the model fired (SHAP drivers)")
        st.plotly_chart(res.figures["shap_drivers"], width="stretch")
        st.subheader("Remaining useful life (point + conformal band)")
        st.plotly_chart(res.figures["rul_band"], width="stretch")
        st.caption(
            "Conformal coverage is guaranteed for exchangeable data; under turbine-level "
            "distribution shift it degrades — surfaced, not hidden."
        )
        st.subheader("Per-component held-out metrics")
        st.dataframe(
            pd.DataFrame(
                [(c.name, round(m.auc, 3), round(m.accuracy, 3), round(m.ece, 3), m.n)
                 for c, m in res.classifier_metrics.items()],
                columns=["component", "AUC", "accuracy", "ECE", "n"],
            ),
            width="stretch", hide_index=True,
        )
        st.subheader("Input drift (PSI)")
        st.dataframe(
            pd.DataFrame(
                [(r.feature, round(r.psi, 4), r.band.name) for r in res.drift_reports],
                columns=["signal", "PSI", "band"],
            ),
            width="stretch", hide_index=True,
        )

    with system:
        st.subheader("Autonomy gate timeline (PdM-risk-driven dispatch)")
        st.plotly_chart(res.figures["gate_timeline"], width="stretch")
        if res.n_decisions < res.n_windows_total:
            st.caption(
                f"Showing {res.n_decisions} of {res.n_windows_total} windows "
                "(evenly sampled across the held-out turbine)."
            )

        left, right = st.columns(2)
        with left:
            st.subheader("Dispatch (store / export / curtail)")
            st.plotly_chart(res.figures["dispatch_timeline"], width="stretch")
        with right:
            st.subheader("Battery state of charge")
            st.plotly_chart(res.figures["soc_trajectory"], width="stretch")

        st.subheader("Energy yield breakdown")
        st.plotly_chart(res.figures["energy_yield_panel"], width="stretch")

        st.subheader("Governance — conformance coverage")
        gov = res.governance
        n_reqs = len(gov.covered) + len(gov.uncovered)
        st.progress(
            gov.coverage_ratio,
            text=(f"{gov.coverage_ratio:.0%} of {n_reqs} mapped requirements across "
                  f"{len(gov.by_framework)} frameworks covered"),
        )
        st.caption(
            "Scope = the frameworks this wind system operates under (EU AI Act, NIS2, "
            "IEC 62443, IEC 61400, grid code). IEC 62443 **SR 2.12 (non-repudiation)** is "
            "deliberately *not* claimed: the audit chain is unkeyed/tamper-evident, not "
            "signed — so it is excluded from the registry rather than counted as covered."
        )
        st.dataframe(
            pd.DataFrame(
                [(fw.value, cov, total) for fw, (cov, total) in gov.by_framework.items()],
                columns=["framework", "covered", "total"],
            ),
            width="stretch", hide_index=True,
        )
        st.dataframe(
            pd.DataFrame(
                [(r.framework.value, r.clause, r.title) for r in gov.covered],
                columns=["framework", "clause", "requirement"],
            ),
            width="stretch", hide_index=True,
        )

        st.subheader("Audit trail (PdM actions + EMS dispatch, one chain)")
        verified = res.audit.verify().ok
        st.write(f"{len(res.audit)} entries — chain integrity: "
                 + ("✅ intact" if verified else "❌ broken"))
        st.dataframe(
            pd.DataFrame([
                {"seq": e.seq, "actor": e.actor, "action": e.payload.get("action"),
                 "gate": e.payload.get("gate"),
                 "executed": e.payload.get("executed"),
                 "requires_human": e.payload.get("requires_human")}
                for e in res.audit.entries[-14:]
            ]),
            width="stretch", hide_index=True,
        )


if __name__ == "__main__":
    st.set_page_config(page_title="Offshore-wind Energy System — Trusted AI", layout="wide")
    render()

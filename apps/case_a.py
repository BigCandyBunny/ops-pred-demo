"""Case A — Predictive Failure Agent (O&G wells): thin Streamlit view.

A re-skinnable view over the UI-agnostic core. All analytics/figures come from
``ops_pred.case_a_wells``; this file only wires widgets to the pipeline and renders
Plotly figures via :func:`render`, which the multipage home (``app.py`` -> Pages)
calls. The caller owns ``st.set_page_config``. Launch the workshop with:

    uv run streamlit run app.py
"""
import pandas as pd
import streamlit as st

from ops_pred.case_a_wells import figures as figs
from ops_pred.case_a_wells.data import DATA_ROOT, data_source
from ops_pred.case_a_wells.pipeline import build_case_a
from ops_pred.case_a_wells.replay import classify_decision, frame_at
from ops_pred.case_a_wells.roi import RoiAssumptions, roi_from_assumptions, roi_summary
from ops_pred.trust.autonomy import AutonomyLevel, Guardrails

_BUCKET_ICON = {"executed": "🟢", "escalated": "🟠", "observed": "⚪"}


def _draw_replay_frame(res, frame):
    """Render one replay tick: live tallies, the growing gate timeline, the latest call."""
    d = frame.current
    bucket = classify_decision(d)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Decision", f"{frame.index}/{frame.total}")
    m2.metric("P(fault)", f"{d.prediction.probability:.2f}")
    m3.metric("Gate", d.gate.decision.value if d.gate else "observe_only")
    m4.metric("Exec / Escalate / Observe",
              f"{frame.n_executed} / {frame.n_escalated} / {frame.n_observed}")
    st.progress(frame.index / frame.total)
    st.plotly_chart(figs.gate_timeline(frame.shown), width='stretch', key="ca_replay_gate")
    st.markdown(f"{_BUCKET_ICON[bucket]} **{bucket.upper()}** — {d.summary}")


def _replay_view(res):
    """Animated 'streaming' playback — reveal the gated agent's decisions one per tick."""
    n = len(res.decisions)
    st.subheader("Streaming replay — the agent deciding, one window at a time")
    if n == 0:
        st.info("No decisions to replay for the current settings.")
        return
    st.caption(
        f"Plays the same finite run back live: {n} decision windows across the instance, "
        "one gated decision per tick. Change autonomy, guardrails, or the threshold in the "
        "sidebar, then watch the gate outcomes shift."
    )

    ss = st.session_state
    ss.setdefault("ca_replay_frame", 1)
    ss.setdefault("ca_replay_playing", False)
    ss.ca_replay_frame = min(ss.ca_replay_frame, n)  # the run may have shrunk

    c1, c2, c3, c4 = st.columns([1, 1, 1, 3])
    if c1.button("▶ Play"):
        ss.ca_replay_frame = 1 if ss.ca_replay_frame >= n else ss.ca_replay_frame
        ss.ca_replay_playing = True
    if c2.button("⏸ Pause"):
        ss.ca_replay_playing = False
    if c3.button("⏮ Restart"):
        ss.ca_replay_frame, ss.ca_replay_playing = 1, False
    speed = c4.slider("Speed (decisions / sec)", 1, 20, 6)

    run_every = (1.0 / speed) if ss.ca_replay_playing else None

    @st.fragment(run_every=run_every)
    def _tick():
        frame = frame_at(res.decisions, st.session_state.ca_replay_frame)
        _draw_replay_frame(res, frame)
        if st.session_state.ca_replay_playing:
            if frame.is_last:
                st.session_state.ca_replay_playing = False
                st.rerun()  # settle: full rerun clears the fragment timer
            else:
                st.session_state.ca_replay_frame += 1

    _tick()


@st.cache_data(show_spinner="Loading data, training model, running agent…")
def _pipeline(window, step, autonomy_name, min_conf, max_sev, max_cost,
              allow_irrev, threshold, seed):
    guardrails = Guardrails(
        min_confidence=min_conf, max_auto_severity=max_sev,
        max_auto_cost_eur=max_cost, allow_irreversible_auto=allow_irrev,
    )
    return build_case_a(
        root=DATA_ROOT, window=window, step=step,
        autonomy_level=AutonomyLevel[autonomy_name], guardrails=guardrails,
        fault_threshold=threshold, seed=seed,
    )


def render():
    """Render the full Case A view (sidebar + audience tabs). No set_page_config."""
    # ----------------------------------------------------------------- sidebar
    st.sidebar.title("Configuration")
    src = data_source(DATA_ROOT)
    st.sidebar.caption(
        f"Data source: **{src}**" +
        ("" if src == "real" else " — drop 3W parquet into `data/raw/` to use real data")
    )

    st.sidebar.subheader("Autonomy & guardrails")
    autonomy_name = st.sidebar.selectbox(
        "Autonomy level", [lvl.name for lvl in AutonomyLevel], index=AutonomyLevel.AUTO_BOUNDED
    )
    min_conf = st.sidebar.slider("Min confidence to auto-act", 0.0, 1.0, 0.70, 0.05)
    max_sev = st.sidebar.slider("Max auto severity", 1, 5, 3)
    max_cost = st.sidebar.number_input("Max auto cost (€)", 0.0, 1e7, 5_000.0, 500.0)
    allow_irrev = st.sidebar.checkbox("Allow irreversible auto-actions", value=False)
    threshold = st.sidebar.slider("Fault decision threshold", 0.0, 1.0, 0.50, 0.05)

    st.sidebar.subheader("Feature window")
    window = st.sidebar.slider("Window (samples)", 5, 60, 30, 5)
    step = st.sidebar.slider("Step (stride)", 1, 20, 10, 1)

    st.sidebar.subheader("ROI assumptions")
    events = st.sidebar.number_input("Unplanned events / year", 0.0, 100.0, 6.0, 1.0)
    react_h = st.sidebar.number_input("Reactive downtime / event (h)", 0.0, 500.0, 48.0, 1.0)
    pred_h = st.sidebar.number_input("Planned downtime / event (h)", 0.0, 500.0, 8.0, 1.0)
    det_rate = st.sidebar.slider("Predictive detection rate", 0.0, 1.0, 0.80, 0.05)
    cost_h = st.sidebar.number_input("Downtime cost (€/h)", 0.0, 1e6, 50_000.0, 1_000.0)
    fa_year = st.sidebar.number_input("False alarms / year", 0.0, 200.0, 12.0, 1.0)
    fa_cost = st.sidebar.number_input("False-alarm cost (€)", 0.0, 1e6, 5_000.0, 500.0)

    assumptions = RoiAssumptions(
        events_per_year=events, reactive_downtime_h_per_event=react_h,
        predictive_downtime_h_per_event=pred_h, detection_rate=det_rate,
        downtime_cost_eur_per_hour=cost_h, false_alarms_per_year=fa_year,
        false_alarm_cost_eur=fa_cost,
    )

    # ----------------------------------------------------------------- pipeline
    try:
        res = _pipeline(window, step, autonomy_name, min_conf, max_sev, max_cost,
                        allow_irrev, threshold, 0)
    except ValueError as exc:
        st.error(f"Cannot build the demo from the loaded data: {exc}")
        st.stop()

    st.title("Predictive Failure Agent — O&G wells")
    st.caption(
        "Trusted Operational AI on the 3W dataset: perceive → reason → act, with "
        "calibrated confidence, explanations, drift monitoring, a staged autonomy "
        "gate, and a tamper-evident audit trail."
    )
    m = res.metrics
    c1, c2, c3 = st.columns(3)
    c1.metric("Model AUC", f"{m.auc:.3f}")
    c2.metric("Accuracy", f"{m.accuracy:.3f}")
    c3.metric("Calibration error (ECE)", f"{m.ece:.3f}")

    replay, engineer, expert, decision = st.tabs(
        ["▶ Live replay", "🛠 Engineer", "🔬 Domain expert", "📊 Decision-maker"]
    )

    with replay:
        _replay_view(res)

    with engineer:
        st.subheader("Sensor stream")
        st.plotly_chart(res.figures["sensor_stream"], width='stretch')
        st.subheader(f"Most informative feature: `{res.top_feature}`")
        st.plotly_chart(res.figures["feature_trend"], width='stretch')

    with expert:
        st.subheader("Why the model fired (SHAP drivers)")
        st.plotly_chart(res.figures["shap_drivers"], width='stretch')
        left, right = st.columns(2)
        with left:
            st.subheader("Calibration")
            st.plotly_chart(res.figures["reliability"], width='stretch')
        with right:
            st.subheader("Input drift (PSI)")
            st.plotly_chart(res.figures["drift_bars"], width='stretch')
        st.dataframe(
            pd.DataFrame(
                [(r.feature, round(r.psi, 4), r.band.name) for r in res.drift_reports],
                columns=["feature", "PSI", "band"],
            ),
            width='stretch', hide_index=True,
        )

    with decision:
        st.subheader("Autonomy gate timeline")
        st.plotly_chart(res.figures["gate_timeline"], width='stretch')
        if res.n_decisions < res.n_windows_total:
            st.caption(
                f"Showing {res.n_decisions} of {res.n_windows_total} decision windows "
                "(evenly sampled across the instance)."
            )

        st.subheader("Before / after: reactive vs predictive")
        base, pred = roi_from_assumptions(assumptions)
        summary = roi_summary(base, pred)
        s1, s2, s3 = st.columns(3)
        s1.metric("Annual savings", f"€{summary['annual_savings_eur']:,.0f}",
                  f"{summary['savings_pct']:.0f}%")
        s2.metric("Downtime avoided", f"{summary['downtime_avoided_hours']:,.0f} h")
        s3.metric("False-alarm change", f"{summary['false_alarm_delta']:+.2f}")
        st.plotly_chart(figs.roi_panel(base, pred), width='stretch')
        st.caption("Illustrative what-if; tune the assumptions in the sidebar.")

        st.subheader("Governance — conformance coverage")
        gov = res.governance
        n_reqs = len(gov.covered) + len(gov.uncovered)
        st.progress(
            gov.coverage_ratio,
            text=(f"{gov.coverage_ratio:.0%} of {n_reqs} mapped requirements across "
                  f"{len(gov.by_framework)} frameworks covered"),
        )
        st.caption(
            "Scope = the frameworks this O&G well system operates under (EU AI Act, NIS2, "
            "IEC 62443); wind/grid-code clauses are out of scope. IEC 62443 SR 2.12 "
            "(non-repudiation) is deliberately not claimed (unkeyed audit chain)."
        )
        st.dataframe(
            pd.DataFrame(
                [(r.framework.value, r.clause, r.title) for r in gov.covered],
                columns=["framework", "clause", "requirement"],
            ),
            width='stretch', hide_index=True,
        )

        st.subheader("Audit trail")
        verified = res.audit.verify().ok
        st.write(f"{len(res.audit)} entries — chain integrity: "
                 + ("✅ intact" if verified else "❌ broken"))
        st.dataframe(
            pd.DataFrame([
                {"seq": e.seq, "gate": e.payload.get("gate"),
                 "P(fault)": e.payload.get("probability"),
                 "executed": e.payload.get("executed"),
                 "top_driver": e.payload.get("top_driver")}
                for e in res.audit.entries[-12:]
            ]),
            width='stretch', hide_index=True,
        )


if __name__ == "__main__":
    st.set_page_config(page_title="Predictive Failure Agent — O&G", layout="wide")
    render()

"""Plotly figure layer — UI-agnostic visuals for the three workshop audiences.

Per the architecture principle, all figures are built in the core and returned as
plotly.graph_objects.Figure objects; the Streamlit/Dash UI is a thin re-skin. We
can't assert pixels, so we assert structure (figure type, trace counts/types, axis
titles, shaded fault regions) and unit-test the two pure helpers (fault_regions,
roi_summary).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from ops_pred.case_a_wells.schema import LABEL_COL, SENSORS, TIMESTAMP
from ops_pred.case_a_wells.synthetic import synthetic_instance
from ops_pred.case_a_wells.features import make_features
from ops_pred.case_a_wells.agent import AgentDecision
from ops_pred.case_a_wells.model import Prediction
from ops_pred.case_a_wells.figures import (
    RoiMetrics,
    drift_bars,
    fault_regions,
    feature_trend,
    gate_timeline,
    reliability_curve,
    roi_panel,
    roi_summary,
    sensor_stream,
    shap_drivers,
)
from ops_pred.trust.autonomy import AutonomyLevel, Decision, GateResult
from ops_pred.trust.drift import DriftBand, monitor
from ops_pred.trust.explain import explain_prediction


# ------------------------------------------------------ pure helper: regions
def test_fault_regions_groups_contiguous_nonzero_runs():
    labels = [0, 0, 3, 3, 3, 103, 103, 0]
    assert fault_regions(labels) == [(2, 4, 3), (5, 6, 103)]


def test_fault_regions_empty_when_all_normal():
    assert fault_regions([0, 0, 0]) == []


# --------------------------------------------------------- pure helper: ROI
def test_roi_summary_computes_savings_and_pct():
    base = RoiMetrics(downtime_hours=200.0, false_alarm_rate=0.30, annual_cost_eur=1_000_000.0)
    pred = RoiMetrics(downtime_hours=60.0, false_alarm_rate=0.10, annual_cost_eur=400_000.0)
    s = roi_summary(base, pred)
    assert s["downtime_avoided_hours"] == pytest.approx(140.0)
    assert s["annual_savings_eur"] == pytest.approx(600_000.0)
    assert s["savings_pct"] == pytest.approx(60.0)
    assert s["false_alarm_delta"] == pytest.approx(-0.20)


def test_roi_summary_handles_zero_baseline_cost():
    s = roi_summary(RoiMetrics(0, 0, 0), RoiMetrics(0, 0, 0))
    assert s["savings_pct"] == 0.0


# ------------------------------------------------------ engineer: sensor stream
def test_sensor_stream_has_a_trace_per_sensor_and_shades_faults():
    df = synthetic_instance(n_normal=50, n_transient=20, n_fault=50, seed=1)
    sensors = ("P-MON-CKP", "QGL")
    fig = sensor_stream(df, sensors=sensors)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == len(sensors)
    assert all(isinstance(t, go.Scatter) for t in fig.data)
    # one shaded region per contiguous fault/transient run (here: transient, fault)
    assert len(fig.layout.shapes) == len(fault_regions(df[LABEL_COL].tolist()))


def test_feature_trend_single_trace_named_for_feature():
    df = synthetic_instance(n_normal=60, n_transient=20, n_fault=60, seed=1)
    feats = make_features(df, window=10, step=2)
    fig = feature_trend(feats, "QGL__std")
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert "QGL__std" in fig.layout.yaxis.title.text


# --------------------------------------------------- domain expert: SHAP, calib
def test_shap_drivers_is_a_horizontal_bar_of_top_n():
    names = list(SENSORS)
    expl = explain_prediction([0.4, -0.9, 0.1, 0.3, -0.2, 0.05, 0.0, 0.6], names, base_value=0.0)
    fig = shap_drivers(expl, top_n=3)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    bar = fig.data[0]
    assert isinstance(bar, go.Bar)
    assert bar.orientation == "h"
    assert len(bar.x) == 3  # capped at top_n


def test_reliability_curve_plots_bins_and_diagonal():
    rng = np.random.default_rng(0)
    conf = rng.random(200)
    out = (rng.random(200) < conf).astype(int)
    fig = reliability_curve(conf, out, n_bins=10)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2  # reliability series + y=x reference


def test_drift_bars_one_bar_per_feature():
    rng = np.random.default_rng(0)
    ref = {"vibration": rng.normal(0, 1, 1000), "temp": rng.normal(50, 5, 1000)}
    cur = {"vibration": rng.normal(0, 1, 1000), "temp": rng.normal(70, 5, 1000)}
    reports = monitor(ref, cur)
    fig = drift_bars(reports)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert len(fig.data[0].x) == len(reports)
    # threshold lines at 0.1 and 0.25
    assert len(fig.layout.shapes) >= 2


# ----------------------------------------------------- decision-maker: gates, ROI
def _decision(prob, executed, gate_decision, seq):
    pred = Prediction(label=int(prob >= 0.5), probability=prob,
                      raw_probability=prob, margin=0.0)
    gate = GateResult(gate_decision, AutonomyLevel.AUTO_BOUNDED, (), not executed)
    return AgentDecision(
        well_id="A-12", prediction=pred, fault_predicted=prob >= 0.5,
        action=None, gate=gate, drift_band=DriftBand.STABLE,
        top_drivers=(), requires_human=not executed, executed=executed,
        audit_seq=seq, summary="",
    )


def test_gate_timeline_plots_every_decision():
    decisions = [
        _decision(0.1, False, Decision.OBSERVE_ONLY, 0),
        _decision(0.97, True, Decision.EXECUTE, 1),
        _decision(0.88, False, Decision.REQUIRE_APPROVAL, 2),
    ]
    fig = gate_timeline(decisions)
    assert isinstance(fig, go.Figure)
    total_points = sum(len(t.x) for t in fig.data)
    assert total_points == len(decisions)


def test_roi_panel_compares_baseline_and_predictive():
    base = RoiMetrics(200.0, 0.30, 1_000_000.0)
    pred = RoiMetrics(60.0, 0.10, 400_000.0)
    fig = roi_panel(base, pred)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2  # baseline vs predictive
    names = {t.name for t in fig.data}
    assert any("aseline" in n or "eactive" in n for n in names)

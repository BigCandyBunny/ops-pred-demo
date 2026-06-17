"""Case A assembly pipeline — wires the core into one render-ready result.

build_case_a runs data -> features -> model -> agent -> figures and returns a
CaseAResult the Streamlit app simply displays. This is the seam that lets us
smoke-test the whole Case A flow without a browser.
"""
import plotly.graph_objects as go

from ops_pred.case_a_wells.pipeline import CaseAResult, build_case_a
from ops_pred.case_a_wells.roi import RoiAssumptions, RoiMetrics
from ops_pred.trust.governance import ComplianceReport

FIGURE_KEYS = {
    "sensor_stream", "feature_trend", "shap_drivers",
    "reliability", "drift_bars", "gate_timeline", "roi_panel",
}


def test_build_case_a_falls_back_to_synthetic_and_assembles_everything():
    res = build_case_a(root="data/raw/__absent__", seed=0)
    assert isinstance(res, CaseAResult)
    assert res.data_source == "synthetic"


def test_all_seven_figures_are_plotly_objects():
    res = build_case_a(root="data/raw/__absent__", seed=0)
    assert set(res.figures) == FIGURE_KEYS
    assert all(isinstance(f, go.Figure) for f in res.figures.values())


def test_model_separates_classes_in_pipeline():
    res = build_case_a(root="data/raw/__absent__", seed=0)
    assert res.metrics.auc > 0.8


def test_governance_is_fully_covered_by_wired_mechanisms():
    res = build_case_a(root="data/raw/__absent__", seed=0)
    assert isinstance(res.governance, ComplianceReport)
    assert res.governance.coverage_ratio == 1.0  # all trust mechanisms in play


def test_pipeline_produces_gated_decisions_and_drift():
    res = build_case_a(root="data/raw/__absent__", seed=0)
    assert len(res.decisions) > 0
    assert len(res.drift_reports) > 0
    assert res.top_feature in res.feature_names


def test_pipeline_surfaces_decision_window_counts():
    res = build_case_a(root="data/raw/__absent__", seed=0, max_decisions=40)
    assert res.n_decisions == len(res.decisions)
    assert res.n_decisions <= 40
    assert res.n_windows_total >= res.n_decisions  # truncation is visible


def test_roi_flows_through_with_custom_assumptions():
    res = build_case_a(root="data/raw/__absent__", seed=0,
                       assumptions=RoiAssumptions(detection_rate=0.9))
    assert isinstance(res.roi_baseline, RoiMetrics)
    assert res.roi["annual_savings_eur"] > 0

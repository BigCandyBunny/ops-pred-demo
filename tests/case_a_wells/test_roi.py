"""Reactive-vs-predictive ROI model — the decision-maker's before/after numbers.

A transparent what-if: run-to-failure (reactive) vs. predictive maintenance that
catches a fraction of events early (shorter planned downtime) at the cost of some
false alarms. All arithmetic, so it is unit-tested directly; the Streamlit sidebar
just feeds it assumptions.
"""
import pytest

from ops_pred.case_a_wells.roi import (
    RoiAssumptions,
    RoiMetrics,
    roi_from_assumptions,
    roi_summary,
)


def test_default_assumptions_produce_expected_baseline():
    base, _ = roi_from_assumptions(RoiAssumptions())
    # 6 events * 48 h = 288 h; * EUR50k/h = EUR14.4M
    assert base.downtime_hours == pytest.approx(288.0)
    assert base.annual_cost_eur == pytest.approx(14_400_000.0)
    assert base.false_alarm_rate == pytest.approx(0.0)


def test_default_assumptions_produce_expected_predictive():
    _, pred = roi_from_assumptions(RoiAssumptions())
    # caught 4.8 @ 8h + missed 1.2 @ 48h = 96 h
    assert pred.downtime_hours == pytest.approx(96.0)
    # cost = 96h * 50k + 12 false alarms * 5k = 4.86M
    assert pred.annual_cost_eur == pytest.approx(4_860_000.0)
    # false-alarm rate = 12 / (4.8 caught + 12) = 0.714...
    assert pred.false_alarm_rate == pytest.approx(12 / 16.8)


def test_perfect_detection_eliminates_missed_downtime():
    _, pred = roi_from_assumptions(RoiAssumptions(detection_rate=1.0))
    assert pred.downtime_hours == pytest.approx(6 * 8.0)  # all events caught early


def test_summary_reports_savings_from_assumptions():
    base, pred = roi_from_assumptions(RoiAssumptions())
    s = roi_summary(base, pred)
    assert s["annual_savings_eur"] == pytest.approx(14_400_000.0 - 4_860_000.0)
    assert s["downtime_avoided_hours"] == pytest.approx(288.0 - 96.0)
    assert s["savings_pct"] == pytest.approx((14_400_000 - 4_860_000) / 14_400_000 * 100)


def test_invalid_detection_rate_rejected():
    with pytest.raises(ValueError):
        roi_from_assumptions(RoiAssumptions(detection_rate=1.5))


def test_negative_assumption_rejected():
    with pytest.raises(ValueError):
        roi_from_assumptions(RoiAssumptions(events_per_year=-1))


def test_roi_metrics_is_reused_dataclass():
    base, pred = roi_from_assumptions(RoiAssumptions())
    assert isinstance(base, RoiMetrics) and isinstance(pred, RoiMetrics)

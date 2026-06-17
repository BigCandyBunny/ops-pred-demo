"""Reactive-vs-predictive ROI model — the decision-maker's before/after numbers.

A deliberately transparent what-if. The reactive baseline is run-to-failure: every
unplanned event incurs its full downtime. Predictive maintenance catches a fraction
(``detection_rate``) of events early — those incur a shorter planned downtime — at
the cost of a number of false alarms that each carry an investigation cost. The
Streamlit sidebar feeds these assumptions; everything here is plain arithmetic.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RoiMetrics:
    downtime_hours: float
    false_alarm_rate: float
    annual_cost_eur: float


@dataclass(frozen=True)
class RoiAssumptions:
    events_per_year: float = 6.0
    reactive_downtime_h_per_event: float = 48.0
    predictive_downtime_h_per_event: float = 8.0
    detection_rate: float = 0.8
    downtime_cost_eur_per_hour: float = 50_000.0
    false_alarms_per_year: float = 12.0
    false_alarm_cost_eur: float = 5_000.0


def roi_from_assumptions(a):
    """Derive (reactive baseline, predictive) :class:`RoiMetrics` from assumptions."""
    if not 0.0 <= a.detection_rate <= 1.0:
        raise ValueError(f"detection_rate must be in [0, 1], got {a.detection_rate}")
    for name in ("events_per_year", "reactive_downtime_h_per_event",
                 "predictive_downtime_h_per_event", "downtime_cost_eur_per_hour",
                 "false_alarms_per_year", "false_alarm_cost_eur"):
        if getattr(a, name) < 0:
            raise ValueError(f"{name} must be >= 0")

    reactive_hours = a.events_per_year * a.reactive_downtime_h_per_event
    baseline = RoiMetrics(
        downtime_hours=reactive_hours,
        false_alarm_rate=0.0,
        annual_cost_eur=reactive_hours * a.downtime_cost_eur_per_hour,
    )

    caught = a.events_per_year * a.detection_rate
    missed = a.events_per_year - caught
    pred_hours = (caught * a.predictive_downtime_h_per_event
                  + missed * a.reactive_downtime_h_per_event)
    alarms = caught + a.false_alarms_per_year
    far = (a.false_alarms_per_year / alarms) if alarms > 0 else 0.0
    pred_cost = (pred_hours * a.downtime_cost_eur_per_hour
                 + a.false_alarms_per_year * a.false_alarm_cost_eur)
    predictive = RoiMetrics(pred_hours, far, pred_cost)

    return baseline, predictive


def roi_summary(baseline, predictive):
    """Reactive-vs-predictive deltas: avoided downtime, false-alarm change, savings."""
    savings = baseline.annual_cost_eur - predictive.annual_cost_eur
    pct = (savings / baseline.annual_cost_eur * 100.0) if baseline.annual_cost_eur else 0.0
    return {
        "downtime_avoided_hours": baseline.downtime_hours - predictive.downtime_hours,
        "false_alarm_delta": predictive.false_alarm_rate - baseline.false_alarm_rate,
        "annual_savings_eur": savings,
        "savings_pct": pct,
    }

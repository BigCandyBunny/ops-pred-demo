"""Failure-handling agent — perceive -> reason -> act, fully gated & audited (Case B).

Where the PdM models and the trust layer converge for wind: a per-component fault
risk + RUL conformal interval + SHAP drivers (reason) become a guard-railed,
human-gated operational action (act), with input-drift escalation and a hash-chained
audit entry for every decision. The action is chosen by *urgency* from the RUL
interval's lower bound (soonest plausible failure):

  far out  -> create_work_order   (schedule maintenance)
  closer   -> derate_turbine      (relieve thermal/mechanical load)
  imminent -> curtail_turbine     (protective stop)

A protective stop's high production cost naturally trips the auto-cost guardrail, so
the most disruptive action requires a human — an emergent trust property. The tests
assert the *trust behaviours*, not model accuracy.
"""
import numpy as np
import pytest

from ops_pred.case_b_wind.schema import Component, SIGNALS
from ops_pred.case_b_wind.synthetic import synthetic_farm
from ops_pred.case_b_wind.data import filter_operational, label_scada
from ops_pred.case_b_wind.features import (
    make_features,
    rul_mask,
    rul_target,
    split_xy,
)
from ops_pred.case_b_wind.model import PreFailureClassifier, RULRegressor
from ops_pred.case_b_wind.agent import (
    FailureHandlingAgent,
    TurbineDecision,
    severity_from_risk,
)
from ops_pred.trust.audit import AuditTrail
from ops_pred.trust.autonomy import AutonomyLevel, Decision, Guardrails
from ops_pred.trust.drift import DriftBand
from ops_pred.trust.uncertainty import Interval

PERMISSIVE = Guardrails(min_confidence=0.4, max_auto_severity=5,
                        max_auto_cost_eur=1e12, allow_irreversible_auto=True)


def _farm_features(seed=1):
    failures = [
        ("T01", Component.GEARBOX, 14),
        ("T02", Component.GENERATOR_BEARING, 14),
        ("T03", Component.GEARBOX, 14),
        ("T04", Component.GENERATOR_BEARING, 14),
    ]
    scada, log = synthetic_farm(turbines=("T01", "T02", "T03", "T04"),
                                days=20, seed=seed, failures=failures)
    scada = filter_operational(scada)
    labelled = label_scada(scada, log, horizon_hours=48.0)
    return make_features(labelled, window=18, step=6)


@pytest.fixture(scope="module")
def setup():
    feat = _farm_features(seed=1)
    clf = PreFailureClassifier(random_state=0).fit(feat)
    mask = rul_mask(feat)
    Xr, _ = split_xy(feat[mask])
    reg = RULRegressor(alpha=0.1, random_state=0).fit(Xr, rul_target(feat[mask]))
    X, _ = split_xy(feat)
    risk = np.asarray(clf.fault_risk(X))
    fault_row = X.iloc[[int(risk.argmax())]]
    normal_row = X.iloc[[int(risk.argmin())]]
    return clf, reg, X, fault_row, normal_row


def _agent(setup, **kw):
    clf, reg, *_ = setup
    return FailureHandlingAgent(clf, reg, turbine_id="T07", **kw)


# --------------------------------------------------------- severity (pure helper)
def test_severity_from_risk_bands():
    assert severity_from_risk(0.10) == 1
    assert severity_from_risk(0.55) == 2
    assert severity_from_risk(0.75) == 3
    assert severity_from_risk(0.90) == 4
    assert severity_from_risk(0.99) == 5


# ---------------------------------------------- action ladder (deterministic policy)
def test_recommend_action_escalates_by_rul_lower_bound(setup):
    agent = _agent(setup, curtail_hours=12.0, derate_hours=48.0)
    comp = Component.GEARBOX
    imminent = agent._recommend_action(0.9, comp, 8.0, Interval(2.0, 14.0))
    closer = agent._recommend_action(0.9, comp, 30.0, Interval(20.0, 40.0))
    far = agent._recommend_action(0.9, comp, 120.0, Interval(96.0, 144.0))
    assert imminent.kind == "curtail_turbine"
    assert closer.kind == "derate_turbine"
    assert far.kind == "create_work_order"
    # protective stop is the most severe and costliest
    assert imminent.severity >= 4
    assert imminent.est_cost_eur > closer.est_cost_eur > far.est_cost_eur


def test_recommend_action_names_component_and_turbine(setup):
    agent = _agent(setup)
    a = agent._recommend_action(0.9, Component.GENERATOR_BEARING, 30.0, Interval(20.0, 40.0))
    assert "T07" in a.summary
    assert "GENERATOR_BEARING" in a.summary


# ---------------------------------------------------------------- normal branch
def test_low_risk_window_proposes_no_action_but_is_audited(setup):
    _, _, _, _, normal_row = setup
    audit = AuditTrail()
    agent = _agent(setup, audit=audit, guardrails=PERMISSIVE)
    d = agent.step(normal_row)
    assert isinstance(d, TurbineDecision)
    assert d.fault_predicted is False
    assert d.action is None and d.gate is None
    assert d.requires_human is False and d.executed is False
    assert d.audit_seq == 0 and len(audit) == 1


# ----------------------------------------------------------------- fault + gate
def test_fault_auto_executes_within_guardrails(setup):
    _, _, _, fault_row, _ = setup
    audit = AuditTrail()
    agent = _agent(setup, autonomy_level=AutonomyLevel.AUTO_BOUNDED,
                   guardrails=PERMISSIVE, audit=audit)
    d = agent.step(fault_row)
    assert d.fault_predicted is True
    assert d.action is not None
    assert d.action.kind in {"curtail_turbine", "derate_turbine", "create_work_order"}
    assert d.component in (Component.GEARBOX, Component.GENERATOR_BEARING)
    assert d.gate.decision is Decision.EXECUTE
    assert d.executed is True and d.requires_human is False


def test_fault_at_recommend_level_defers_to_human(setup):
    _, _, _, fault_row, _ = setup
    agent = _agent(setup, autonomy_level=AutonomyLevel.RECOMMEND, guardrails=PERMISSIVE)
    d = agent.step(fault_row)
    assert d.gate.decision is Decision.RECOMMEND
    assert d.requires_human is True and d.executed is False


def test_costly_protective_stop_needs_human_under_default_guardrails(setup):
    # A curtailment's production cost exceeds the auto-cost ceiling, so even a
    # confident, low-severity-looking action must clear a human.
    agent = _agent(setup, autonomy_level=AutonomyLevel.AUTO_BOUNDED,
                   guardrails=Guardrails())  # default max_auto_cost_eur = 5000
    action = agent._recommend_action(0.9, Component.GEARBOX, 6.0, Interval(1.0, 11.0))
    gate = agent._gate(action, DriftBand.STABLE)
    assert action.kind == "curtail_turbine"
    assert gate.decision is Decision.REQUIRE_APPROVAL
    assert gate.requires_human is True
    assert any("cost" in r.lower() for r in gate.reasons)


# ------------------------------------------------------------- drift escalation
def test_significant_drift_blocks_autonomous_execution(setup):
    _, _, _, fault_row, _ = setup
    agent = _agent(setup, autonomy_level=AutonomyLevel.AUTO_BOUNDED, guardrails=PERMISSIVE)
    assert agent.step(fault_row, drift_band=DriftBand.STABLE).executed is True
    d = agent.step(fault_row, drift_band=DriftBand.SIGNIFICANT)
    assert d.executed is False
    assert d.requires_human is True
    assert d.gate.decision is Decision.REQUIRE_APPROVAL
    assert any("drift" in r.lower() for r in d.gate.reasons)


# ------------------------------------------------------- explainability + RUL band
def test_fault_decision_carries_drivers_component_and_rul_interval(setup):
    _, _, _, fault_row, _ = setup
    agent = _agent(setup, guardrails=PERMISSIVE, n_drivers=4)
    d = agent.step(fault_row)
    assert len(d.top_drivers) == 4
    name, val = d.top_drivers[0]
    assert isinstance(name, str) and isinstance(val, float)
    assert isinstance(d.rul_interval, Interval)
    assert d.rul_interval.low < d.rul_interval.high
    assert d.rul_interval.contains(d.rul_point)


# ------------------------------------------------------------- audit integrity
def test_every_decision_is_chained_into_the_audit_trail(setup):
    _, _, X, _, _ = setup
    audit = AuditTrail()
    agent = _agent(setup, guardrails=PERMISSIVE, audit=audit)
    decisions = agent.run(X.head(8))
    assert len(decisions) == 8
    assert len(audit) == 8
    assert audit.verify().ok is True
    assert [d.audit_seq for d in decisions] == list(range(8))

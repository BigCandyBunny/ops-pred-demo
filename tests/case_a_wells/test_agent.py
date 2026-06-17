"""Predictive-failure agent — the perceive -> reason -> act loop, fully gated & audited.

This is where the model and all six trust mechanisms converge: a calibrated
prediction + SHAP drivers (reason) become a guard-railed, human-gated CMMS work
order (act), with input-drift escalation and a hash-chained audit entry for every
decision. The tests assert the *trust behaviours*, not model accuracy.
"""
import numpy as np
import pytest

from ops_pred.case_a_wells.features import binary_target, make_features, split_xy
from ops_pred.case_a_wells.synthetic import synthetic_instance
from ops_pred.case_a_wells.schema import SENSORS, EventClass
from ops_pred.case_a_wells.model import FailurePredictor
from ops_pred.case_a_wells.agent import (
    AgentDecision,
    PredictiveMaintenanceAgent,
    severity_from_probability,
)
from ops_pred.trust.audit import AuditTrail
from ops_pred.trust.autonomy import AutonomyLevel, Decision, Guardrails
from ops_pred.trust.drift import DriftBand

PERMISSIVE = Guardrails(min_confidence=0.5, max_auto_severity=5,
                        max_auto_cost_eur=1e12, allow_irreversible_auto=True)


def _ds(seed):
    df = synthetic_instance(n_normal=400, n_transient=80, n_fault=400, seed=seed)
    X, y = split_xy(make_features(df, window=30, step=5))
    return X, binary_target(y)


@pytest.fixture(scope="module")
def setup():
    Xtr, ytr = _ds(1)
    model = FailurePredictor(random_state=0).fit(Xtr, ytr)
    Xte, _ = _ds(2)
    proba = np.asarray(model.predict_proba(Xte))
    normal_row = Xte.iloc[[int(np.argmin(proba))]]
    fault_row = Xte.iloc[[int(np.argmax(proba))]]
    return model, normal_row, fault_row, Xte


# ----------------------------------------------------- severity (pure helper)
def test_severity_from_probability_bands():
    assert severity_from_probability(0.10) == 1
    assert severity_from_probability(0.55) == 2
    assert severity_from_probability(0.75) == 3
    assert severity_from_probability(0.90) == 4
    assert severity_from_probability(0.99) == 5


# -------------------------------------------------------------- normal branch
def test_normal_window_proposes_no_action_but_is_audited(setup):
    model, normal_row, _, _ = setup
    audit = AuditTrail()
    agent = PredictiveMaintenanceAgent(model, audit=audit, guardrails=PERMISSIVE)
    d = agent.step(normal_row)
    assert isinstance(d, AgentDecision)
    assert d.fault_predicted is False
    assert d.action is None and d.gate is None
    assert d.requires_human is False and d.executed is False
    assert d.audit_seq == 0 and len(audit) == 1  # still logged


# --------------------------------------------------------------- fault + gate
def test_fault_auto_executes_within_guardrails(setup):
    model, _, fault_row, _ = setup
    audit = AuditTrail()
    agent = PredictiveMaintenanceAgent(
        model, autonomy_level=AutonomyLevel.AUTO_BOUNDED,
        guardrails=PERMISSIVE, audit=audit, well_id="A-12",
    )
    d = agent.step(fault_row)
    assert d.fault_predicted is True
    assert d.action is not None and d.action.kind == "create_work_order"
    assert "A-12" in d.action.summary
    assert d.gate.decision is Decision.EXECUTE
    assert d.executed is True and d.requires_human is False


def test_fault_at_recommend_level_defers_to_human(setup):
    model, _, fault_row, _ = setup
    agent = PredictiveMaintenanceAgent(
        model, autonomy_level=AutonomyLevel.RECOMMEND, guardrails=PERMISSIVE,
    )
    d = agent.step(fault_row)
    assert d.gate.decision is Decision.RECOMMEND
    assert d.requires_human is True and d.executed is False


def test_guardrail_breach_escalates_to_approval(setup):
    # A high-severity fault must clear a human when it exceeds the auto ceiling.
    model, _, fault_row, _ = setup
    strict = Guardrails(min_confidence=0.5, max_auto_severity=1,
                        max_auto_cost_eur=1e12, allow_irreversible_auto=True)
    agent = PredictiveMaintenanceAgent(
        model, autonomy_level=AutonomyLevel.AUTO_BOUNDED, guardrails=strict,
    )
    d = agent.step(fault_row)
    assert d.action.severity > strict.max_auto_severity  # the agent fed severity in
    assert d.gate.decision is Decision.REQUIRE_APPROVAL
    assert d.requires_human is True and d.executed is False
    assert any("severity" in r for r in d.gate.reasons)


# ----------------------------------------------------------- drift escalation
def test_significant_drift_blocks_autonomous_execution(setup):
    model, _, fault_row, _ = setup
    agent = PredictiveMaintenanceAgent(
        model, autonomy_level=AutonomyLevel.AUTO_BOUNDED, guardrails=PERMISSIVE,
    )
    # would EXECUTE under STABLE drift...
    assert agent.step(fault_row, drift_band=DriftBand.STABLE).executed is True
    # ...but SIGNIFICANT input drift forces human approval (out-of-distribution)
    d = agent.step(fault_row, drift_band=DriftBand.SIGNIFICANT)
    assert d.executed is False
    assert d.requires_human is True
    assert d.gate.decision is Decision.REQUIRE_APPROVAL
    assert any("drift" in r.lower() for r in d.gate.reasons)


def test_assess_drift_flags_distribution_shift(setup):
    model, _, _, _ = setup
    ref_df = synthetic_instance(n_normal=800, n_transient=0, n_fault=0,
                                fault=EventClass.SEVERE_SLUGGING, seed=20)
    # n_fault=0 still requires a faulty class arg; build a normal-only reference
    reference = {s: ref_df[s].to_numpy() for s in SENSORS}
    agent = PredictiveMaintenanceAgent(model, drift_reference=reference)
    fault_df = synthetic_instance(n_normal=0, n_transient=0, n_fault=800,
                                  fault=EventClass.SEVERE_SLUGGING, seed=21)
    reports, worst = agent.assess_drift(fault_df)
    assert len(reports) == len(SENSORS)
    assert worst >= DriftBand.MODERATE


# ------------------------------------------------------------- explainability
def test_decision_carries_top_drivers(setup):
    model, _, fault_row, _ = setup
    agent = PredictiveMaintenanceAgent(model, guardrails=PERMISSIVE, n_drivers=3)
    d = agent.step(fault_row)
    assert len(d.top_drivers) == 3
    name, val = d.top_drivers[0]
    assert isinstance(name, str) and isinstance(val, float)


# ------------------------------------------------------------- audit integrity
def test_every_decision_is_chained_into_the_audit_trail(setup):
    model, _, _, Xte = setup
    audit = AuditTrail()
    agent = PredictiveMaintenanceAgent(model, guardrails=PERMISSIVE, audit=audit)
    decisions = agent.run(Xte.head(8))
    assert len(decisions) == 8
    assert len(audit) == 8
    assert audit.verify().ok is True
    assert [d.audit_seq for d in decisions] == list(range(8))

"""Staged autonomy ladder — the EU-AI-Act-aligned gate on any agentic action.

The gate decides, for a proposed action at a configured autonomy level and under a
set of guardrails, whether the agent may OBSERVE / RECOMMEND / REQUIRE_APPROVAL /
EXECUTE / BLOCK — and whether a human must be in the loop.
"""
import pytest

from ops_pred.trust.autonomy import (
    AutonomyLevel,
    Decision,
    ProposedAction,
    Guardrails,
    evaluate,
)


def _action(**kw):
    base = dict(kind="create_work_order", confidence=0.95, severity=2,
                reversible=True, est_cost_eur=500.0, summary="WO for well A-12")
    base.update(kw)
    return ProposedAction(**base)


def test_observe_level_never_acts():
    r = evaluate(_action(), AutonomyLevel.OBSERVE, Guardrails())
    assert r.decision is Decision.OBSERVE_ONLY
    assert r.requires_human is False  # nothing proposed to a human


def test_recommend_level_defers_to_human():
    r = evaluate(_action(), AutonomyLevel.RECOMMEND, Guardrails())
    assert r.decision is Decision.RECOMMEND
    assert r.requires_human is True


def test_approve_level_requires_human_signoff():
    r = evaluate(_action(), AutonomyLevel.APPROVE, Guardrails())
    assert r.decision is Decision.REQUIRE_APPROVAL
    assert r.requires_human is True


def test_auto_bounded_executes_when_inside_guardrails():
    r = evaluate(_action(confidence=0.95, severity=2, reversible=True, est_cost_eur=500.0),
                 AutonomyLevel.AUTO_BOUNDED, Guardrails())
    assert r.decision is Decision.EXECUTE
    assert r.requires_human is False


def test_auto_bounded_escalates_on_low_confidence():
    r = evaluate(_action(confidence=0.40), AutonomyLevel.AUTO_BOUNDED,
                 Guardrails(min_confidence=0.7))
    assert r.decision is Decision.REQUIRE_APPROVAL
    assert r.requires_human is True
    assert any("confidence" in reason for reason in r.reasons)


def test_auto_bounded_escalates_on_high_severity():
    r = evaluate(_action(severity=5), AutonomyLevel.AUTO_BOUNDED,
                 Guardrails(max_auto_severity=3))
    assert r.decision is Decision.REQUIRE_APPROVAL
    assert any("severity" in reason for reason in r.reasons)


def test_auto_bounded_escalates_on_irreversible_action():
    r = evaluate(_action(reversible=False), AutonomyLevel.AUTO_BOUNDED,
                 Guardrails(allow_irreversible_auto=False))
    assert r.decision is Decision.REQUIRE_APPROVAL
    assert any("reversible" in reason for reason in r.reasons)


def test_auto_bounded_escalates_on_cost_ceiling():
    r = evaluate(_action(est_cost_eur=20_000.0), AutonomyLevel.AUTO_BOUNDED,
                 Guardrails(max_auto_cost_eur=5_000.0))
    assert r.decision is Decision.REQUIRE_APPROVAL
    assert any("cost" in reason for reason in r.reasons)


def test_multiple_violations_all_reported():
    r = evaluate(_action(confidence=0.4, severity=5, est_cost_eur=99_999.0),
                 AutonomyLevel.AUTO_BOUNDED, Guardrails())
    assert r.decision is Decision.REQUIRE_APPROVAL
    assert len(r.reasons) >= 3


def test_invalid_confidence_rejected():
    with pytest.raises(ValueError):
        ProposedAction(kind="x", confidence=1.4, severity=2)

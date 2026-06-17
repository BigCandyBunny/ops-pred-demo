"""Staged autonomy ladder — the EU-AI-Act-aligned gate on any agentic action.

The gate maps a proposed action, a configured autonomy level, and a set of
guardrails to a decision: OBSERVE_ONLY / RECOMMEND / REQUIRE_APPROVAL / EXECUTE /
BLOCKED, plus whether a human must be in the loop.

Ladder semantics:
  OBSERVE       — watch only; nothing is ever proposed or done.
  RECOMMEND     — surface a recommendation; a human decides.
  APPROVE       — stage the action; a human must explicitly sign off.
  AUTO_BOUNDED  — execute autonomously *iff* the action sits inside every
                  guardrail; otherwise escalate to human approval with reasons.
  AUTO          — execute autonomously (top of the ladder; still audit-logged).

This is the human-oversight + traceability spine the rest of the trust layer
hangs off of.
"""
from dataclasses import dataclass
from enum import Enum, IntEnum


class AutonomyLevel(IntEnum):
    OBSERVE = 0
    RECOMMEND = 1
    APPROVE = 2
    AUTO_BOUNDED = 3
    AUTO = 4


class Decision(Enum):
    OBSERVE_ONLY = "observe_only"
    RECOMMEND = "recommend"
    REQUIRE_APPROVAL = "require_approval"
    EXECUTE = "execute"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class ProposedAction:
    kind: str
    confidence: float
    severity: int
    reversible: bool = True
    est_cost_eur: float = 0.0
    summary: str = ""

    def __post_init__(self):
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"confidence must be in [0, 1], got {self.confidence!r}"
            )
        if self.severity < 0:
            raise ValueError(f"severity must be >= 0, got {self.severity!r}")
        if self.est_cost_eur < 0:
            raise ValueError(
                f"est_cost_eur must be >= 0, got {self.est_cost_eur!r}"
            )


@dataclass(frozen=True)
class Guardrails:
    min_confidence: float = 0.7
    max_auto_severity: int = 3
    allow_irreversible_auto: bool = False
    max_auto_cost_eur: float = 5_000.0


@dataclass(frozen=True)
class GateResult:
    decision: Decision
    level: AutonomyLevel
    reasons: tuple
    requires_human: bool


def _guardrail_violations(action, guardrails):
    """Return a tuple of human-readable reasons the action breaches guardrails."""
    reasons = []
    if action.confidence < guardrails.min_confidence:
        reasons.append(
            f"confidence {action.confidence:.2f} below auto threshold "
            f"{guardrails.min_confidence:.2f}"
        )
    if action.severity > guardrails.max_auto_severity:
        reasons.append(
            f"severity {action.severity} exceeds max auto severity "
            f"{guardrails.max_auto_severity}"
        )
    if not action.reversible and not guardrails.allow_irreversible_auto:
        reasons.append("action is irreversible and irreversible auto is disallowed")
    if action.est_cost_eur > guardrails.max_auto_cost_eur:
        reasons.append(
            f"cost €{action.est_cost_eur:,.0f} exceeds auto ceiling "
            f"€{guardrails.max_auto_cost_eur:,.0f}"
        )
    return tuple(reasons)


def evaluate(action, level, guardrails):
    """Gate a proposed action at the given autonomy level under the guardrails."""
    if level == AutonomyLevel.OBSERVE:
        return GateResult(Decision.OBSERVE_ONLY, level, (), requires_human=False)

    if level == AutonomyLevel.RECOMMEND:
        return GateResult(Decision.RECOMMEND, level, (), requires_human=True)

    if level == AutonomyLevel.APPROVE:
        return GateResult(Decision.REQUIRE_APPROVAL, level, (), requires_human=True)

    if level == AutonomyLevel.AUTO_BOUNDED:
        reasons = _guardrail_violations(action, guardrails)
        if reasons:
            return GateResult(
                Decision.REQUIRE_APPROVAL, level, reasons, requires_human=True
            )
        return GateResult(Decision.EXECUTE, level, (), requires_human=False)

    if level == AutonomyLevel.AUTO:
        return GateResult(Decision.EXECUTE, level, (), requires_human=False)

    raise ValueError(f"unknown autonomy level: {level!r}")

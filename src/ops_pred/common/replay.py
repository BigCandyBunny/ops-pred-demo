"""Replay/streaming frame logic — pure data over any gated decision stream.

Both case apps animate their gated agent decision-by-decision (a "streaming" view
of the same finite run). The per-frame state — which decisions are visible so far,
the running gate tallies, and the newest decision — is computed here as plain data
so it is unit-testable; the Streamlit UI is a thin driver over :func:`frame_at`.

Decision-type-agnostic: it reads only ``.executed`` and ``.requires_human``, which
both Case A (``AgentDecision``) and Case B (``EMSDecision``) expose. The per-case
y-axis value (fault probability vs PdM risk) lives in the UI driver, not here.
"""
from dataclasses import dataclass


def classify_decision(decision):
    """Bucket a decision by gate outcome: ``executed`` | ``escalated`` | ``observed``.

    Mirrors the gate-timeline colouring: an auto-executed action wins over the
    human flag, a held-for-approval action is escalated, everything else observed.
    """
    if decision.executed:
        return "executed"
    if decision.requires_human:
        return "escalated"
    return "observed"


@dataclass(frozen=True)
class ReplayFrame:
    index: int          # 1-based count of decisions revealed so far
    total: int          # total decisions in the replay
    current: object     # the newest decision revealed at this frame
    shown: list         # decisions[:index]
    n_executed: int
    n_escalated: int
    n_observed: int

    @property
    def is_last(self):
        return self.index >= self.total


def frame_at(decisions, index):
    """Build the :class:`ReplayFrame` after revealing the first ``index`` decisions.

    ``index`` is 1-based and clamped to ``[1, len(decisions)]``.
    """
    n = len(decisions)
    if n == 0:
        raise ValueError("no decisions to replay")
    index = max(1, min(index, n))
    shown = decisions[:index]
    buckets = [classify_decision(d) for d in shown]
    return ReplayFrame(
        index=index,
        total=n,
        current=shown[-1],
        shown=shown,
        n_executed=buckets.count("executed"),
        n_escalated=buckets.count("escalated"),
        n_observed=buckets.count("observed"),
    )

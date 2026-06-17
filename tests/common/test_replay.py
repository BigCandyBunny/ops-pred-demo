"""Replay frame logic — the pure per-tick state behind both cases' streaming views.

The Streamlit driver only reveals decisions one tick at a time and reads counts
off the frame, so the logic worth testing is: correct bucketing of a decision by
gate outcome, monotonic reveal, running tallies, index clamping, and end-of-run.
We stub decisions as the two attributes the logic actually reads (``.executed`` /
``.requires_human``) — shared by Case A's AgentDecision and Case B's EMSDecision.
"""
from types import SimpleNamespace

import pytest

from ops_pred.common.replay import ReplayFrame, classify_decision, frame_at


def _d(executed=False, requires_human=False):
    return SimpleNamespace(executed=executed, requires_human=requires_human)


# the three gate buckets the timeline colours by
def test_classify_executed():
    assert classify_decision(_d(executed=True)) == "executed"


def test_classify_escalated():
    assert classify_decision(_d(requires_human=True)) == "escalated"


def test_classify_observed():
    assert classify_decision(_d()) == "observed"


def test_executed_takes_precedence_over_human_flag():
    # an auto-executed decision is "executed" even if the human flag is set
    assert classify_decision(_d(executed=True, requires_human=True)) == "executed"


def test_frame_reveals_first_index_decisions_with_current_as_newest():
    decisions = [_d(), _d(executed=True), _d(requires_human=True)]
    frame = frame_at(decisions, 2)
    assert isinstance(frame, ReplayFrame)
    assert frame.index == 2
    assert frame.total == 3
    assert len(frame.shown) == 2
    assert frame.current is decisions[1]


def test_frame_running_tallies():
    decisions = [_d(), _d(executed=True), _d(requires_human=True), _d(executed=True)]
    frame = frame_at(decisions, 4)
    assert (frame.n_executed, frame.n_escalated, frame.n_observed) == (2, 1, 1)


def test_frame_tallies_are_partial_at_intermediate_index():
    decisions = [_d(), _d(executed=True), _d(requires_human=True), _d(executed=True)]
    frame = frame_at(decisions, 2)
    assert (frame.n_executed, frame.n_escalated, frame.n_observed) == (1, 0, 1)


def test_index_is_clamped_into_range():
    decisions = [_d(), _d(executed=True)]
    assert frame_at(decisions, 0).index == 1      # below floor -> 1
    assert frame_at(decisions, 99).index == 2     # above ceil -> n


def test_is_last_only_at_final_frame():
    decisions = [_d(), _d(), _d()]
    assert frame_at(decisions, 2).is_last is False
    assert frame_at(decisions, 3).is_last is True


def test_empty_decisions_raises():
    with pytest.raises(ValueError):
        frame_at([], 1)

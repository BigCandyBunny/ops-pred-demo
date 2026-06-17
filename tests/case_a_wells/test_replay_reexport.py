"""Guard: ``case_a_wells.replay`` still re-exports the shared replay surface.

The implementation lives in :mod:`ops_pred.common.replay`; Case A imports it via
``case_a_wells.replay``. This keeps that public alias from silently breaking.
"""
from ops_pred.common import replay as shared
from ops_pred.case_a_wells import replay as case_a


def test_reexports_shared_symbols():
    assert case_a.classify_decision is shared.classify_decision
    assert case_a.frame_at is shared.frame_at
    assert case_a.ReplayFrame is shared.ReplayFrame

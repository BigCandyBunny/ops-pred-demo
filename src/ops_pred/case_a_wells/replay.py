"""Case A replay logic — now shared, generic over any gated decision stream.

The implementation moved to :mod:`ops_pred.common.replay` (Case B reuses it too).
Re-exported here so existing Case A imports keep working.
"""
from ..common.replay import ReplayFrame, classify_decision, frame_at

__all__ = ["ReplayFrame", "classify_decision", "frame_at"]

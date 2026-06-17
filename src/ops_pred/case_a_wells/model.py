"""Case A's predictive-failure model — the shared trust-instrumented predictor.

The classifier itself is case-agnostic (windowed features + binary target ->
calibrated probability + SHAP + AUC/accuracy/ECE), so it lives in
:mod:`ops_pred.common.predictor` where Case B (``case_b_wind``) reuses it without
cross-case coupling. It is re-exported here as :class:`FailurePredictor` so Case A's
features/agent/figures/pipeline import sites are unchanged.
"""
from ..common.predictor import FailurePredictor, Metrics, Prediction

__all__ = ["FailurePredictor", "Metrics", "Prediction"]

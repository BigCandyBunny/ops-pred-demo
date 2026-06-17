"""SHAP explanation wrappers — turning raw SHAP output into UI-agnostic structures.

The trust layer needs explanations the workshop's three views can render without
re-touching SHAP: per-prediction signed feature contributions (preserving the
additivity identity ``base_value + sum(shap) == prediction``) and global feature
importance (mean |SHAP|). The heavy ``shap.TreeExplainer`` is injected through the
:class:`SupportsShap` protocol, so this layer is pure and fully testable on the
numeric arrays SHAP produces — no model or shap import required here.
"""
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SupportsShap(Protocol):
    """The slice of shap.TreeExplainer we depend on (injected at the model stage)."""
    expected_value: float

    def shap_values(self, X): ...


@dataclass(frozen=True)
class FeatureContribution:
    feature: str
    shap_value: float
    feature_value: float = None

    @property
    def abs_value(self):
        return abs(self.shap_value)


@dataclass(frozen=True)
class Explanation:
    base_value: float
    contributions: tuple

    @property
    def predicted_value(self):
        """SHAP additivity: base value plus every signed contribution."""
        return self.base_value + sum(c.shap_value for c in self.contributions)

    def top_features(self, n=5):
        """The ``n`` contributions with the largest magnitude, sign preserved."""
        ranked = sorted(self.contributions, key=lambda c: c.abs_value, reverse=True)
        return ranked[:n]


def explain_prediction(shap_values, feature_names, base_value=0.0, feature_values=None):
    """Build an :class:`Explanation` for a single instance's SHAP values."""
    sv = np.asarray(shap_values, dtype=float).ravel()
    if sv.size != len(feature_names):
        raise ValueError(
            f"shap_values ({sv.size}) and feature_names ({len(feature_names)}) "
            "length mismatch"
        )
    if feature_values is not None:
        fv = np.asarray(feature_values, dtype=float).ravel()
        if fv.size != len(feature_names):
            raise ValueError("feature_values length mismatch")
    else:
        fv = None

    contributions = tuple(
        FeatureContribution(
            feature=name,
            shap_value=float(sv[i]),
            feature_value=(float(fv[i]) if fv is not None else None),
        )
        for i, name in enumerate(feature_names)
    )
    return Explanation(float(base_value), contributions)


def global_importance(shap_matrix, feature_names):
    """Mean absolute SHAP per feature, as (feature, importance) sorted descending."""
    m = np.asarray(shap_matrix, dtype=float)
    if m.ndim != 2 or m.shape[1] != len(feature_names):
        raise ValueError(
            f"shap_matrix shape {m.shape} incompatible with "
            f"{len(feature_names)} feature names"
        )
    importance = np.abs(m).mean(axis=0)
    pairs = list(zip(feature_names, (float(v) for v in importance)))
    pairs.sort(key=lambda kv: kv[1], reverse=True)
    return pairs


def explain_with(explainer, X, feature_names):
    """Run an injected SHAP-style explainer over rows of X -> one Explanation each."""
    rows = np.atleast_2d(np.asarray(X, dtype=float))
    sv = np.atleast_2d(np.asarray(explainer.shap_values(rows), dtype=float))
    base = float(explainer.expected_value)
    return [
        explain_prediction(sv[i], feature_names, base_value=base,
                           feature_values=rows[i])
        for i in range(rows.shape[0])
    ]

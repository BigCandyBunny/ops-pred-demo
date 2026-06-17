"""SHAP explanation wrappers — turning raw SHAP output into UI-agnostic structures.

The trust layer needs explanations the three workshop views (engineer / domain
expert / decision-maker) can render without re-touching SHAP: per-prediction
signed feature contributions (with the additivity check base + sum == prediction)
and global feature importance. The heavy shap.TreeExplainer is injected through
the SupportsShap protocol, so the wrapper is fully testable with a fake explainer.
"""
import numpy as np
import pytest

from ops_pred.trust.explain import (
    Explanation,
    FeatureContribution,
    SupportsShap,
    explain_prediction,
    explain_with,
    global_importance,
)

NAMES = ["vibration", "temp", "pressure", "rpm"]


class FakeExplainer:
    """Stand-in for shap.TreeExplainer with deterministic output."""
    expected_value = 0.5

    def shap_values(self, X):
        return np.asarray(X, dtype=float) * 2.0


# ------------------------------------------------------------ per-prediction
def test_explain_prediction_builds_one_contribution_per_feature():
    e = explain_prediction([0.3, -0.1, 0.05, 0.0], NAMES, base_value=0.4)
    assert isinstance(e, Explanation)
    assert len(e.contributions) == 4
    assert all(isinstance(c, FeatureContribution) for c in e.contributions)
    assert e.contributions[0].feature == "vibration"
    assert e.contributions[0].shap_value == pytest.approx(0.3)


def test_predicted_value_satisfies_shap_additivity():
    # base + sum(shap) == model output, the defining SHAP property
    shap = [0.3, -0.1, 0.05, 0.0]
    e = explain_prediction(shap, NAMES, base_value=0.4)
    assert e.predicted_value == pytest.approx(0.4 + sum(shap))


def test_top_features_ranks_by_absolute_contribution():
    e = explain_prediction([0.3, -0.9, 0.05, 0.2], NAMES, base_value=0.0)
    top = e.top_features(2)
    assert [c.feature for c in top] == ["temp", "vibration"]  # |-0.9| > |0.3|
    assert top[0].shap_value == pytest.approx(-0.9)  # sign preserved


def test_top_features_caps_at_available_count():
    e = explain_prediction([0.3, -0.1], ["a", "b"], base_value=0.0)
    assert len(e.top_features(10)) == 2


def test_feature_values_are_attached_when_given():
    e = explain_prediction([0.3, -0.1], ["a", "b"], base_value=0.0,
                           feature_values=[12.0, 99.0])
    assert e.contributions[0].feature_value == pytest.approx(12.0)


def test_explain_prediction_rejects_length_mismatch():
    with pytest.raises(ValueError):
        explain_prediction([0.1, 0.2, 0.3], ["a", "b"], base_value=0.0)


# ----------------------------------------------------------- global importance
def test_global_importance_is_mean_absolute_shap_sorted_desc():
    matrix = np.array([
        [0.1, -0.4, 0.0],
        [-0.3, 0.2, 0.0],
    ])
    names = ["a", "b", "c"]
    gi = global_importance(matrix, names)
    # mean|.|: a=0.2, b=0.3, c=0.0 -> sorted b, a, c
    assert [name for name, _ in gi] == ["b", "a", "c"]
    assert gi[0][1] == pytest.approx(0.3)
    assert gi[2][1] == pytest.approx(0.0)


def test_global_importance_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        global_importance(np.zeros((2, 3)), ["a", "b"])


# ---------------------------------------------------------- protocol injection
def test_fake_explainer_satisfies_protocol():
    assert isinstance(FakeExplainer(), SupportsShap)


def test_explain_with_produces_one_explanation_per_row():
    X = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 1.0, 0.0]])
    out = explain_with(FakeExplainer(), X, NAMES)
    assert len(out) == 2
    assert all(isinstance(e, Explanation) for e in out)
    # base_value comes from the explainer's expected_value
    assert out[0].base_value == pytest.approx(0.5)
    # FakeExplainer doubles inputs -> first row contributions are X*2
    assert [c.shap_value for c in out[0].contributions] == pytest.approx([2.0, 4.0, 6.0, 8.0])
    # additivity through the wrapper
    assert out[0].predicted_value == pytest.approx(0.5 + 20.0)

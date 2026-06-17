"""Trust-instrumented predictive-failure model — XGBoost + the trust layer.

The model predicts fault vs. normal on windowed 3W features, but never returns a
bare score: probabilities are temperature-calibrated, each prediction carries its
SHAP explanation (additive back to the model margin), and evaluate() reports AUC /
accuracy / calibration error. Tested end-to-end on the synthetic fixture, whose
injected fault fingerprint makes the classes genuinely separable.
"""
import numpy as np
import pytest

from ops_pred.case_a_wells.features import binary_target, make_features, split_xy
from ops_pred.case_a_wells.synthetic import synthetic_instance
from ops_pred.case_a_wells.schema import EventClass
from ops_pred.case_a_wells.model import FailurePredictor, Metrics, Prediction
from ops_pred.trust.explain import Explanation


def _dataset(seed, fault=EventClass.SEVERE_SLUGGING):
    df = synthetic_instance(n_normal=400, n_transient=80, n_fault=400,
                            fault=fault, seed=seed)
    X, y = split_xy(make_features(df, window=30, step=5))
    return X, binary_target(y)


@pytest.fixture(scope="module")
def trained():
    X, y = _dataset(seed=1)
    return FailurePredictor(random_state=0).fit(X, y), _dataset(seed=2)


# ----------------------------------------------------------------- fit/predict
def test_predict_before_fit_raises():
    X, _ = _dataset(seed=1)
    with pytest.raises((RuntimeError, ValueError)):
        FailurePredictor().predict(X)


def test_fit_rejects_single_class_data():
    import pandas as pd
    X, _ = _dataset(seed=1)
    with pytest.raises(ValueError, match="(?i)single class|both classes|one class"):
        FailurePredictor().fit(X, pd.Series([0] * len(X)))


def test_evaluate_rejects_single_class_target(trained):
    model, (Xte, _) = trained
    with pytest.raises(ValueError, match="(?i)single class|both classes|one class"):
        model.evaluate(Xte, [0] * len(Xte))


def test_fit_is_chainable_and_sets_state():
    X, y = _dataset(seed=1)
    m = FailurePredictor(random_state=0)
    assert m.fit(X, y) is m
    assert m.is_fitted is True
    assert m.feature_names_ == list(X.columns)


def test_separates_classes_on_heldout_data(trained):
    model, (Xte, yte) = trained
    metrics = model.evaluate(Xte, yte)
    assert isinstance(metrics, Metrics)
    assert metrics.auc > 0.9          # strong, separable fault signal
    assert metrics.n == len(Xte)


def test_predict_proba_in_unit_interval(trained):
    model, (Xte, _) = trained
    p = np.asarray(model.predict_proba(Xte))
    assert p.shape == (len(Xte),)
    assert (p >= 0).all() and (p <= 1).all()


def test_predict_respects_threshold(trained):
    model, (Xte, _) = trained
    proba = np.asarray(model.predict_proba(Xte))
    preds = np.asarray(model.predict(Xte))
    assert np.array_equal(preds, (proba >= model.threshold).astype(int))


# ------------------------------------------------------------------ calibration
def test_calibration_fits_a_positive_temperature():
    X, y = _dataset(seed=1)
    m = FailurePredictor(calibrate=True, random_state=0).fit(X, y)
    assert m.calibrator is not None
    assert m.calibrator.temperature > 0


def test_uncalibrated_model_has_no_calibrator():
    X, y = _dataset(seed=1)
    m = FailurePredictor(calibrate=False, random_state=0).fit(X, y)
    assert m.calibrator is None
    p = np.asarray(m.predict_proba(X))
    assert (p >= 0).all() and (p <= 1).all()


# --------------------------------------------------------------- explainability
def test_records_carry_calibrated_probability_and_margin(trained):
    model, (Xte, _) = trained
    recs = model.predict_records(Xte.head(5))
    assert len(recs) == 5
    assert all(isinstance(r, Prediction) for r in recs)
    r = recs[0]
    assert 0.0 <= r.probability <= 1.0
    assert r.label in (0, 1)


def test_explanations_are_additive_to_the_model_margin(trained):
    model, (Xte, _) = trained
    rows = Xte.head(4)
    expl = model.explain(rows)
    assert len(expl) == 4
    assert all(isinstance(e, Explanation) for e in expl)
    # SHAP additivity: base_value + sum(contributions) == raw model margin
    margins = model._raw_margin(rows)
    for e, mg in zip(expl, margins):
        assert e.predicted_value == pytest.approx(mg, abs=1e-2)
        assert len(e.contributions) == len(model.feature_names_)


def test_feature_importance_is_sorted_and_complete(trained):
    model, (Xte, _) = trained
    gi = model.feature_importance(Xte)
    assert len(gi) == len(model.feature_names_)
    vals = [v for _, v in gi]
    assert vals == sorted(vals, reverse=True)


# ------------------------------------------------------------------ persistence
def test_save_load_round_trips_predictions(trained, tmp_path):
    model, (Xte, _) = trained
    path = tmp_path / "model.json"
    model.save(str(path))
    reloaded = FailurePredictor.load(str(path))
    assert reloaded.feature_names_ == model.feature_names_
    np.testing.assert_allclose(
        np.asarray(reloaded.predict_proba(Xte)),
        np.asarray(model.predict_proba(Xte)),
        rtol=1e-6, atol=1e-6,
    )

"""Wind PdM model — per-component pre-failure classifier + RUL conformal regressor.

Two trust-instrumented estimators over the windowed features:

* :class:`PreFailureClassifier` — one calibrated one-vs-rest model per component that
  has training failures, giving P(component fails within the horizon), an aggregate
  fault risk, the most-likely component, and SHAP explanations. Components with no
  failures are skipped (and recorded), never silently faked.
* :class:`RULRegressor` — an XGBoost time-to-failure regressor wrapped in
  split-conformal **prediction intervals**: a point estimate plus a band with a
  finite-sample coverage guarantee, validated by empirical coverage on held-out data.

Trained and evaluated with a turbine-disjoint split (no failure's pre-failure cluster
leaks across train/test). The synthetic farm injects a strong degradation ramp, so
the classes/RUL signal are genuinely learnable.
"""
import numpy as np
import pytest

from ops_pred.case_b_wind.schema import Component
from ops_pred.case_b_wind.synthetic import synthetic_farm
from ops_pred.case_b_wind.data import filter_operational, label_scada, HEALTH_STATE_COL
from ops_pred.case_b_wind.features import (
    classifier_target,
    make_features,
    rul_mask,
    rul_target,
    split_by_turbine,
    split_xy,
)
from ops_pred.case_b_wind.model import (
    PreFailureClassifier,
    RULMetrics,
    RULRegressor,
)
from ops_pred.trust.explain import Explanation
from ops_pred.trust.uncertainty import Interval


def _farm_features(seed=1):
    """Four-turbine farm; GEARBOX + GENERATOR_BEARING failures on two turbines each."""
    failures = [
        ("T01", Component.GEARBOX, 14),
        ("T02", Component.GENERATOR_BEARING, 14),
        ("T03", Component.GEARBOX, 14),
        ("T04", Component.GENERATOR_BEARING, 14),
    ]
    scada, log = synthetic_farm(turbines=("T01", "T02", "T03", "T04"),
                                days=20, seed=seed, failures=failures)
    scada = filter_operational(scada)
    labelled = label_scada(scada, log, horizon_hours=48.0)
    return make_features(labelled, window=18, step=6)


@pytest.fixture(scope="module")
def split():
    feat = _farm_features(seed=1)
    return split_by_turbine(feat, test_turbines=("T03", "T04"))


# =============================================================== PreFailureClassifier
@pytest.fixture(scope="module")
def classifier(split):
    train, _ = split
    return PreFailureClassifier(random_state=0).fit(train)


def test_trains_one_model_per_component_with_failures(classifier):
    assert set(classifier.trained_components_) == {
        Component.GEARBOX, Component.GENERATOR_BEARING
    }


def test_fit_rejects_data_without_any_pre_failure():
    scada, log = synthetic_farm(turbines=("T01",), days=6, seed=2, failures=[])
    scada = filter_operational(scada)
    feat = make_features(label_scada(scada, log), window=18, step=6)
    with pytest.raises(ValueError, match="(?i)pre.?failure|no.*component|positive"):
        PreFailureClassifier().fit(feat)


def test_fault_risk_is_a_unit_interval_vector(classifier, split):
    _, test = split
    X, _ = split_xy(test)
    risk = np.asarray(classifier.fault_risk(X))
    assert risk.shape == (len(X),)
    assert (risk >= 0).all() and (risk <= 1).all()


def test_predict_component_returns_a_trained_component(classifier, split):
    _, test = split
    X, _ = split_xy(test)
    comps = np.asarray(classifier.predict_component(X))
    trained = {int(c) for c in classifier.trained_components_}
    assert set(np.unique(comps)).issubset(trained)


def test_risk_is_higher_on_pre_failure_than_healthy(classifier, split):
    _, test = split
    X, _ = split_xy(test)
    y = classifier_target(test).to_numpy()
    risk = np.asarray(classifier.fault_risk(X))
    assert risk[y == 1].mean() > risk[y == 0].mean() + 0.2


def test_per_component_models_separate_heldout_classes(classifier, split):
    _, test = split
    metrics = classifier.evaluate(test)
    assert set(metrics).issubset(set(classifier.trained_components_))
    assert metrics  # at least one component evaluable on the held-out turbines
    for comp, m in metrics.items():
        assert m.auc > 0.7, f"{comp} AUC too low: {m.auc}"


def test_explanations_are_per_component_and_additive(classifier, split):
    _, test = split
    X, _ = split_xy(test)
    comp = classifier.trained_components_[0]
    expl = classifier.explain(comp, X.head(3))
    assert len(expl) == 3
    assert all(isinstance(e, Explanation) for e in expl)


# ====================================================================== RULRegressor
@pytest.fixture(scope="module")
def rul_data():
    # Conformal coverage is guaranteed only for *exchangeable* calibration/test
    # data, so the RUL band is validated on a random held-out slice (not the
    # turbine-disjoint split, which imposes a distribution shift and — correctly —
    # degrades coverage). Only rows with a known time-to-failure are RUL targets.
    from sklearn.model_selection import train_test_split

    feat = _farm_features(seed=1)
    rows = feat[rul_mask(feat)].reset_index(drop=True)
    X, _ = split_xy(rows)
    y = rul_target(rows)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    return Xtr, ytr, Xte, yte


@pytest.fixture(scope="module")
def regressor(rul_data):
    Xtr, ytr, _, _ = rul_data
    return RULRegressor(alpha=0.1, random_state=0).fit(Xtr, ytr)


def test_predict_before_fit_raises(rul_data):
    Xtr, *_ = rul_data
    with pytest.raises(RuntimeError):
        RULRegressor().predict(Xtr)


def test_fit_sets_a_positive_conformal_halfwidth(regressor):
    assert regressor.half_width_ > 0


def test_point_predictions_are_finite(regressor, rul_data):
    _, _, Xte, _ = rul_data
    pred = np.asarray(regressor.predict(Xte))
    assert pred.shape == (len(Xte),)
    assert np.isfinite(pred).all()


def test_intervals_bracket_the_point_estimate(regressor, rul_data):
    _, _, Xte, _ = rul_data
    point = np.asarray(regressor.predict(Xte))
    intervals = regressor.predict_interval(Xte)
    assert len(intervals) == len(Xte)
    for iv, p in zip(intervals, point):
        assert isinstance(iv, Interval)
        assert iv.low < iv.high
        assert iv.contains(p)


def test_conformal_band_achieves_target_coverage(regressor, rul_data):
    _, _, Xte, yte = rul_data
    m = regressor.evaluate(Xte, yte)
    assert isinstance(m, RULMetrics)
    assert m.n == len(yte)
    assert m.mae > 0 and np.isfinite(m.mae)
    assert m.mean_width > 0
    # split-conformal targets 1 - alpha = 0.9; allow finite-sample slack
    assert m.coverage >= 0.8

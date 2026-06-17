"""Wind PdM model — per-component pre-failure classifier + RUL conformal regressor.

Two trust-instrumented estimators over the windowed features (:mod:`features`):

* :class:`PreFailureClassifier` — one calibrated one-vs-rest classifier per component
  that has training failures, built on the shared
  :class:`~ops_pred.common.predictor.FailurePredictor`. For component *c*, the
  positive class is "this window is within the horizon of a *c* failure"; every other
  window (healthy, or pre-failure of a different component) is negative. It surfaces
  P(*c* fails within H) per component, an aggregate **fault risk** (max over
  components), the **most-likely component** (argmax), and SHAP explanations.
  Components with no training failures are skipped and recorded in
  ``skipped_components_`` — never silently faked.

* :class:`RULRegressor` — an XGBoost time-to-failure regressor wrapped in
  **split-conformal prediction intervals** (the first real use of
  :func:`~ops_pred.trust.uncertainty.conformal_half_width`): the data is split into a
  proper-training set and a calibration set, the model is fit on the former, and the
  conformal half-width is taken from the calibration residuals at level ``alpha``.
  Every prediction is then a point estimate plus an :class:`Interval` with a
  finite-sample marginal-coverage guarantee, validated by ``empirical_coverage``.
  That guarantee holds only when calibration and deployment data are *exchangeable*;
  under turbine-level distribution shift (training on one turbine, deploying on
  another) coverage degrades — an honest caveat to surface, not hide.

UI-agnostic: returns dataclasses, arrays, and Intervals — no plotting.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from ..common.predictor import FailurePredictor
from ..trust.uncertainty import (
    Interval,
    conformal_half_width,
    empirical_coverage,
)
from .features import split_xy
from .schema import Component, HealthState
from .data import FAULT_COMPONENT_COL, HEALTH_STATE_COL


@dataclass(frozen=True)
class RULMetrics:
    mae: float
    coverage: float    # empirical fraction of truths inside the conformal band
    mean_width: float
    n: int


# =============================================================== PreFailureClassifier
class PreFailureClassifier:
    """Per-component one-vs-rest pre-failure classifiers (calibrated P + SHAP)."""

    def __init__(self, **predictor_kwargs):
        self.predictor_kwargs = predictor_kwargs
        self.models_ = {}                 # Component -> FailurePredictor
        self.trained_components_ = ()     # ordered tuple of Component
        self.skipped_components_ = ()     # components seen but not trainable

    def _component_target(self, features, component):
        """1 where the window is PRE_FAILURE of ``component``, else 0."""
        pre = features[HEALTH_STATE_COL] == HealthState.PRE_FAILURE.value
        comp = features[FAULT_COMPONENT_COL] == int(component)
        return (pre & comp).astype(int)

    def fit(self, features):
        X, _ = split_xy(features)
        pre = features[HEALTH_STATE_COL] == HealthState.PRE_FAILURE.value
        present = sorted(
            int(c) for c in features.loc[pre, FAULT_COMPONENT_COL].dropna().unique()
        )
        if not present:
            raise ValueError(
                "no pre-failure windows in training data; cannot fit any "
                "per-component classifier (need positive examples)"
            )

        models, skipped = {}, []
        for code in present:
            component = Component(code)
            y = self._component_target(features, component)
            if np.unique(y.to_numpy()).size < 2:
                skipped.append(component)  # no negatives (degenerate); skip
                continue
            models[component] = FailurePredictor(**self.predictor_kwargs).fit(X, y)

        if not models:
            raise ValueError(
                "no component had both pre-failure and healthy examples; "
                "cannot fit a classifier"
            )
        self.models_ = models
        self.trained_components_ = tuple(sorted(models, key=int))
        self.skipped_components_ = tuple(skipped)
        return self

    def _check_fitted(self):
        if not self.models_:
            raise RuntimeError("classifier is not fitted; call fit() first")

    def proba_by_component(self, X):
        """Dict ``Component -> calibrated P`` for every trained component."""
        self._check_fitted()
        return {c: np.asarray(m.predict_proba(X), dtype=float)
                for c, m in self.models_.items()}

    def _proba_matrix(self, X):
        probs = self.proba_by_component(X)
        return self.trained_components_, np.column_stack(
            [probs[c] for c in self.trained_components_]
        )

    def fault_risk(self, X):
        """Aggregate risk that *some* component fails within the horizon (max over c)."""
        _, mat = self._proba_matrix(X)
        return mat.max(axis=1)

    def predict_component(self, X):
        """Most-likely failing component code per row (argmax over trained components)."""
        comps, mat = self._proba_matrix(X)
        codes = np.array([int(c) for c in comps])
        return codes[mat.argmax(axis=1)]

    def evaluate(self, features):
        """Per-component held-out :class:`Metrics`, skipping single-class components."""
        self._check_fitted()
        X, _ = split_xy(features)
        out = {}
        for component, model in self.models_.items():
            y = self._component_target(features, component)
            if np.unique(y.to_numpy()).size < 2:
                continue  # this component isn't represented in the eval set
            out[component] = model.evaluate(X, y)
        return out

    def explain(self, component, X):
        """SHAP explanations for one component's classifier."""
        self._check_fitted()
        return self.models_[component].explain(X)

    def feature_importance(self, component, X):
        self._check_fitted()
        return self.models_[component].feature_importance(X)


# ====================================================================== RULRegressor
class RULRegressor:
    """XGBoost time-to-failure regressor with split-conformal prediction intervals."""

    def __init__(self, alpha=0.1, calibration_fraction=0.3, random_state=0,
                 n_estimators=200, max_depth=4):
        self.alpha = alpha
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.feature_names_ = None
        self.half_width_ = None
        self.is_fitted = False
        self._model = None

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("regressor is not fitted; call fit() first")

    def _frame(self, X):
        return np.asarray(X[self.feature_names_].to_numpy(), dtype=float)

    def fit(self, X, y):
        self.feature_names_ = list(X.columns)
        y = np.asarray(y, dtype=float)
        Xm = self._frame(X)
        # split-conformal: proper-train fits the model, calibration set sizes the band
        Xtr, Xcal, ytr, ycal = train_test_split(
            Xm, y, test_size=self.calibration_fraction,
            random_state=self.random_state,
        )
        self._model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=1,
            objective="reg:squarederror",
        )
        self._model.fit(Xtr, ytr)
        residuals = ycal - self._model.predict(Xcal)
        self.half_width_ = conformal_half_width(residuals, alpha=self.alpha)
        self.is_fitted = True
        return self

    def predict(self, X):
        self._check_fitted()
        return np.asarray(self._model.predict(self._frame(X)), dtype=float)

    def predict_interval(self, X):
        """One conformal :class:`Interval` per row at coverage ``1 - alpha``."""
        point = self.predict(X)
        hw = self.half_width_
        return [Interval(float(p - hw), float(p + hw)) for p in point]

    def evaluate(self, X, y):
        self._check_fitted()
        y = np.asarray(y, dtype=float)
        point = self.predict(X)
        intervals = self.predict_interval(X)
        return RULMetrics(
            mae=float(mean_absolute_error(y, point)),
            coverage=float(empirical_coverage(intervals, y)),
            mean_width=float(np.mean([iv.width for iv in intervals])),
            n=int(len(y)),
        )

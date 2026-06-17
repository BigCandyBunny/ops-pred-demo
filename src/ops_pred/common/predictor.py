"""Trust-instrumented binary predictor — XGBoost + the trust layer (shared core).

A :class:`FailurePredictor` classifies a windowed feature matrix as positive (1)
vs. negative (0), but never returns a bare score:

* **Calibrated probability** — XGBoost margins are rescaled by a
  :class:`~ops_pred.trust.uncertainty.TemperatureScaler` fit on a held-out split,
  so a stated 0.8 means ~80%.
* **Explanations** — each prediction carries its SHAP contributions via
  :func:`~ops_pred.trust.explain.explain_with`, with ``shap.TreeExplainer`` injected
  through the SupportsShap protocol seam. Contributions are additive back to the
  raw model margin.
* **Evaluation** — AUC / accuracy / expected calibration error in one call.

Case-agnostic and UI-agnostic: it takes any feature frame + binary target and
returns dataclasses and arrays, no plotting and no case schema. Case A
(``case_a_wells``) and Case B (``case_b_wind``) both build on it. Persists to the
gitignored ``models/*.json`` path plus a small metadata sidecar.
"""
import json
from dataclasses import dataclass

import numpy as np
import shap
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from ..trust.explain import explain_with, global_importance
from ..trust.uncertainty import TemperatureScaler, expected_calibration_error


@dataclass(frozen=True)
class Prediction:
    label: int
    probability: float       # calibrated P(positive)
    raw_probability: float   # uncalibrated P(positive)
    margin: float            # raw model logit


@dataclass(frozen=True)
class Metrics:
    auc: float
    accuracy: float
    ece: float
    n: int


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


class _ShapAdapter:
    """Normalises shap.TreeExplainer to the SupportsShap protocol (scalar base,
    single positive-class SHAP matrix)."""

    def __init__(self, model):
        self._explainer = shap.TreeExplainer(model)

    @property
    def expected_value(self):
        return float(np.ravel(self._explainer.expected_value)[0])

    def shap_values(self, X):
        sv = self._explainer.shap_values(X)
        if isinstance(sv, list):  # some versions return per-class lists
            sv = sv[-1]
        return np.asarray(sv, dtype=float)


class FailurePredictor:
    def __init__(self, threshold=0.5, calibrate=True, random_state=0,
                 n_estimators=120, max_depth=4):
        self.threshold = threshold
        self.calibrate = calibrate
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.calibrator = None
        self.feature_names_ = None
        self.is_fitted = False
        self._model = None
        self._shap = None

    # -- internals ------------------------------------------------------------
    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("model is not fitted; call fit() first")

    def _frame(self, X):
        """Reorder to the trained feature order and return a numpy matrix."""
        return np.asarray(X[self.feature_names_].to_numpy(), dtype=float)

    def _raw_margin(self, X):
        self._check_fitted()
        return np.asarray(
            self._model.predict(self._frame(X), output_margin=True), dtype=float
        )

    # -- training -------------------------------------------------------------
    def fit(self, X, y, validation_fraction=0.25):
        self.feature_names_ = list(X.columns)
        y = np.asarray(y, dtype=int)
        if np.unique(y).size < 2:
            raise ValueError(
                "training target has a single class; need both fault (1) and "
                "normal (0) examples to fit a classifier"
            )

        Xtr, Xval, ytr, yval = train_test_split(
            self._frame(X), y, test_size=validation_fraction,
            random_state=self.random_state, stratify=y,
        )
        self._model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=1,
            eval_metric="logloss",
        )
        self._model.fit(Xtr, ytr)

        if self.calibrate:
            val_margins = self._model.predict(Xval, output_margin=True)
            self.calibrator = TemperatureScaler().fit(val_margins, yval)
        else:
            self.calibrator = None

        self._shap = _ShapAdapter(self._model)
        self.is_fitted = True
        return self

    # -- inference ------------------------------------------------------------
    def predict_proba(self, X):
        margins = self._raw_margin(X)
        if self.calibrator is not None:
            return np.asarray(self.calibrator.transform(margins), dtype=float)
        return _sigmoid(margins)

    def predict(self, X):
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def predict_records(self, X):
        proba = self.predict_proba(X)
        margins = self._raw_margin(X)
        raw = _sigmoid(margins)
        labels = (proba >= self.threshold).astype(int)
        return [
            Prediction(int(labels[i]), float(proba[i]), float(raw[i]), float(margins[i]))
            for i in range(len(proba))
        ]

    def explain(self, X):
        self._check_fitted()
        return explain_with(self._shap, self._frame(X), self.feature_names_)

    def feature_importance(self, X):
        self._check_fitted()
        sv = self._shap.shap_values(self._frame(X))
        return global_importance(sv, self.feature_names_)

    def evaluate(self, X, y):
        self._check_fitted()
        y = np.asarray(y, dtype=int)
        if np.unique(y).size < 2:
            raise ValueError(
                "evaluation target has a single class; AUC is undefined — "
                "evaluate on data containing both fault and normal examples"
            )
        proba = self.predict_proba(X)
        preds = (proba >= self.threshold).astype(int)
        return Metrics(
            auc=float(roc_auc_score(y, proba)),
            accuracy=float(accuracy_score(y, preds)),
            ece=float(expected_calibration_error(proba, y)),
            n=int(len(y)),
        )

    # -- persistence ----------------------------------------------------------
    def save(self, path):
        self._check_fitted()
        self._model.save_model(path)
        meta = {
            "threshold": self.threshold,
            "calibrate": self.calibrate,
            "temperature": (self.calibrator.temperature
                            if self.calibrator is not None else None),
            "feature_names": self.feature_names_,
        }
        with open(path + ".meta.json", "w") as fh:
            json.dump(meta, fh)

    @classmethod
    def load(cls, path):
        with open(path + ".meta.json") as fh:
            meta = json.load(fh)
        obj = cls(threshold=meta["threshold"], calibrate=meta["calibrate"])
        obj._model = XGBClassifier()
        obj._model.load_model(path)
        obj.feature_names_ = meta["feature_names"]
        if meta["temperature"] is not None:
            obj.calibrator = TemperatureScaler()
            obj.calibrator.temperature = meta["temperature"]
        obj._shap = _ShapAdapter(obj._model)
        obj.is_fitted = True
        return obj

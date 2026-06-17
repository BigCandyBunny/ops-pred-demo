"""Wind PdM features — labelled SCADA -> model-ready matrix with domain features.

Each row summarises a lookback window of the SCADA stream by mean/std/min/max/slope
per signal, aligned to the window's end, and carries the horizon label at that end.
On top of the raw signals two domain features matter for wind PdM:

* **power-curve residual** — actual power minus the empirical power expected at that
  wind speed; a degrading turbine *underperforms*, so the residual runs negative.
* **thermal-vs-ambient delta** — a thermal signal minus ambient, so a bearing
  "running hot" shows up regardless of the weather.

Windows are built per turbine (never spanning two turbines), and EXCLUDED windows
(machine down/recovering) are dropped. Splits are by turbine to avoid leaking a
failure's pre-failure cluster across train and test.
"""
import numpy as np
import pandas as pd
import pytest

from ops_pred.case_b_wind.schema import (
    SIGNALS,
    TIMESTAMP,
    TURBINE_COL,
    Component,
    HealthState,
)
from ops_pred.case_b_wind.synthetic import synthetic_farm
from ops_pred.case_b_wind.data import (
    FAULT_COMPONENT_COL,
    HEALTH_STATE_COL,
    RUL_COL,
    filter_operational,
    label_scada,
)
from ops_pred.case_b_wind.features import (
    FEATURE_STATS,
    THERMAL_SIGNALS,
    add_derived,
    classifier_target,
    component_target,
    feature_names,
    make_features,
    power_curve_residual,
    rul_mask,
    rul_target,
    split_by_turbine,
    split_xy,
)


def _labelled(turbines=("T07",), days=20, seed=1,
              failures=(("T07", Component.GEARBOX, 15),), horizon=48.0):
    scada, log = synthetic_farm(turbines=turbines, days=days, seed=seed,
                                failures=list(failures))
    scada = filter_operational(scada)
    return label_scada(scada, log, horizon_hours=horizon)


# ----------------------------------------------------------------- derived signals
def test_power_curve_residual_negative_when_underproducing():
    scada, _ = synthetic_farm(turbines=("T01",), days=5, seed=3)
    base = power_curve_residual(scada)
    assert base.shape == (len(scada),)
    # halving power at a fixed wind speed must push the residual down
    sagging = scada.copy()
    sagging["power"] = sagging["power"] * 0.5
    sagged = power_curve_residual(sagging)
    assert np.nanmean(sagged) < np.nanmean(base)


def test_add_derived_adds_residual_and_thermal_deltas():
    scada, _ = synthetic_farm(turbines=("T01",), days=3, seed=3)
    aug = add_derived(scada)
    assert "power__curve_resid" in aug.columns
    for t in THERMAL_SIGNALS:
        assert f"{t}__amb_delta" in aug.columns
    # a thermal delta equals signal minus ambient
    t = THERMAL_SIGNALS[0]
    np.testing.assert_allclose(
        aug[f"{t}__amb_delta"].to_numpy(),
        (scada[t] - scada["ambient_temp"]).to_numpy(),
    )


# --------------------------------------------------------------------- feature names
def test_feature_names_cover_signals_residual_and_deltas():
    names = feature_names()
    for s in SIGNALS:
        for stat in FEATURE_STATS:
            assert f"{s}__{stat}" in names
    for stat in FEATURE_STATS:
        assert f"power__curve_resid__{stat}" in names
    for t in THERMAL_SIGNALS:
        for stat in FEATURE_STATS:
            assert f"{t}__amb_delta__{stat}" in names
    assert len(names) == len(set(names))  # no duplicates


# ----------------------------------------------------------------------- make_features
def test_make_features_carries_labels_and_keys():
    labelled = _labelled()
    feat = make_features(labelled, window=18, step=3)
    for col in (TIMESTAMP, TURBINE_COL, HEALTH_STATE_COL, FAULT_COMPONENT_COL, RUL_COL):
        assert col in feat.columns
    assert set(feature_names()).issubset(feat.columns)
    assert len(feat) > 0


def test_make_features_does_not_span_turbines():
    labelled = _labelled(turbines=("T01", "T07"), days=10,
                         failures=(("T07", Component.GEARBOX, 7),))
    window, step = 12, 1
    feat = make_features(labelled, window=window, step=step, dropna=False)
    # per-turbine window count = sum_t (n_t - window + 1); never mixes turbines
    counts = labelled.groupby(TURBINE_COL).size()
    expected = int(sum(c - window + 1 for c in counts))
    # EXCLUDED end-rows are dropped, so observed <= expected; both turbines present
    assert len(feat) <= expected
    assert set(feat[TURBINE_COL].unique()) == {"T01", "T07"}


def test_make_features_drops_excluded_windows():
    labelled = _labelled(failures=(("T07", Component.GEARBOX, 10),))
    feat = make_features(labelled, window=18, step=1)
    assert HealthState.EXCLUDED.value not in set(feat[HEALTH_STATE_COL])


def test_make_features_window_must_be_at_least_two():
    labelled = _labelled(days=4)
    with pytest.raises(ValueError):
        make_features(labelled, window=1)


# --------------------------------------------------------------------------- targets
def test_classifier_target_is_binary_pre_failure():
    labelled = _labelled()
    feat = make_features(labelled, window=18, step=3)
    y = classifier_target(feat)
    assert set(np.unique(y)).issubset({0, 1})
    assert (y == 1).sum() > 0 and (y == 0).sum() > 0
    # every positive row is a PRE_FAILURE row
    assert (feat.loc[y == 1, HEALTH_STATE_COL] == HealthState.PRE_FAILURE.value).all()


def test_component_target_names_the_failing_component_on_positives():
    labelled = _labelled(failures=(("T07", Component.GEARBOX, 15),))
    feat = make_features(labelled, window=18, step=3)
    y = classifier_target(feat)
    comp = component_target(feat)
    assert (comp[y == 1] == int(Component.GEARBOX)).all()


def test_rul_mask_and_target_are_finite_and_positive():
    labelled = _labelled()
    feat = make_features(labelled, window=18, step=3)
    mask = rul_mask(feat)
    target = rul_target(feat[mask])
    assert mask.sum() > 0
    assert np.isfinite(target).all()
    assert (target > 0).all()


# ----------------------------------------------------------------------------- splits
def test_split_xy_returns_feature_matrix_and_labels():
    labelled = _labelled()
    feat = make_features(labelled, window=18, step=3)
    X, labels = split_xy(feat)
    assert list(X.columns) == feature_names()
    assert len(X) == len(feat)
    assert {HEALTH_STATE_COL, FAULT_COMPONENT_COL, RUL_COL}.issubset(labels.columns)


def test_split_by_turbine_is_disjoint_and_complete():
    labelled = _labelled(turbines=("T01", "T06", "T07"), days=10,
                         failures=(("T06", Component.GEARBOX, 7),
                                   ("T07", Component.GENERATOR_BEARING, 7)))
    feat = make_features(labelled, window=12, step=3)
    train, test = split_by_turbine(feat, test_turbines=("T07",))
    assert set(test[TURBINE_COL].unique()) == {"T07"}
    assert "T07" not in set(train[TURBINE_COL].unique())
    assert len(train) + len(test) == len(feat)

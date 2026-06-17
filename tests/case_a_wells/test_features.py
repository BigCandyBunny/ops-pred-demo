"""Windowed rolling-statistics features — raw 3W stream -> model-ready matrix.

Each row of the output summarises a lookback window of the sensor stream by
mean/std/min/max/slope per sensor, aligned to the window's end. Slope is the
linear trend, which is what flags the drift and oscillation that precede a fault.
The window's label is the state at its end, so a model learns "this recent shape
=> this event".
"""
import numpy as np
import pandas as pd
import pytest

from ops_pred.case_a_wells.schema import (
    LABEL_COL,
    SENSORS,
    TIMESTAMP,
    EventClass,
)
from ops_pred.case_a_wells.features import (
    FEATURE_STATS,
    binary_target,
    feature_names,
    make_features,
    split_xy,
)
from ops_pred.case_a_wells.synthetic import synthetic_instance


def _frame(n, overrides=None, labels=None):
    """Schema-conforming frame; `overrides` sets specific sensor arrays."""
    data = {TIMESTAMP: pd.date_range("2024-01-01", periods=n, freq="s")}
    for s in SENSORS:
        data[s] = np.full(n, 1.0, dtype=float)
    if overrides:
        for s, arr in overrides.items():
            data[s] = np.asarray(arr, dtype=float)
    data[LABEL_COL] = labels if labels is not None else [0] * n
    return pd.DataFrame(data)


# --------------------------------------------------------------- feature names
def test_feature_names_are_sensor_major_and_well_formed():
    names = feature_names()
    assert len(names) == len(SENSORS) * len(FEATURE_STATS)
    assert names[0] == "P-PDG__mean"
    assert names[: len(FEATURE_STATS)] == [f"P-PDG__{s}" for s in FEATURE_STATS]
    assert "QGL__slope" in names


# ------------------------------------------------------------------ shape/layout
def test_make_features_columns_layout():
    df = _frame(20)
    feat = make_features(df, window=5)
    assert list(feat.columns) == [TIMESTAMP, *feature_names(), LABEL_COL]


def test_row_count_is_complete_windows():
    df = _frame(20)
    feat = make_features(df, window=5, step=1)
    assert len(feat) == 20 - 5 + 1  # 16


def test_step_strides_the_windows():
    df = _frame(20)
    feat = make_features(df, window=5, step=4)
    # complete windows = 16, taken every 4th -> ceil(16/4) = 4
    assert len(feat) == 4


# -------------------------------------------------------- statistic correctness
def test_mean_min_max_over_a_known_window():
    seq = np.arange(0, 10, dtype=float) * 2.0  # 0,2,4,...,18
    df = _frame(10, overrides={"P-PDG": seq})
    feat = make_features(df, window=3, dropna=True)
    # first row summarises window [0,2,4]
    assert feat["P-PDG__mean"].iloc[0] == pytest.approx(2.0)
    assert feat["P-PDG__min"].iloc[0] == pytest.approx(0.0)
    assert feat["P-PDG__max"].iloc[0] == pytest.approx(4.0)
    assert feat["P-PDG__std"].iloc[0] == pytest.approx(np.std([0, 2, 4]))  # ddof=0


def test_slope_recovers_linear_trend():
    seq = np.arange(0, 12, dtype=float) * 3.0  # constant slope 3 per step
    df = _frame(12, overrides={"P-TPT": seq})
    feat = make_features(df, window=4)
    assert np.allclose(feat["P-TPT__slope"].to_numpy(), 3.0)


def test_flat_signal_has_zero_slope_and_std():
    feat = make_features(_frame(10), window=4)
    assert np.allclose(feat["P-PDG__slope"].to_numpy(), 0.0)
    assert np.allclose(feat["P-PDG__std"].to_numpy(), 0.0)


# ------------------------------------------------------- alignment to window end
def test_label_and_timestamp_track_window_end():
    labels = [0, 0, 0, 3, 3, 3, 3]
    df = _frame(7, labels=labels)
    feat = make_features(df, window=3)
    # first window ends at original index 2 (label 0), last ends at index 6 (label 3)
    assert feat[LABEL_COL].iloc[0] == 0
    assert feat[LABEL_COL].iloc[-1] == 3
    assert feat[TIMESTAMP].iloc[-1] == df[TIMESTAMP].iloc[-1]


# ------------------------------------------------------------------ validation
def test_window_below_two_rejected():
    with pytest.raises(ValueError):
        make_features(_frame(10), window=1)


def test_window_larger_than_data_rejected():
    with pytest.raises(ValueError):
        make_features(_frame(5), window=10)


def test_missing_columns_rejected():
    bad = _frame(10).drop(columns=["QGL"])
    with pytest.raises(ValueError):
        make_features(bad, window=3)


def test_dead_sensor_does_not_empty_the_feature_matrix():
    # A fully-absent/dead sensor (all-NaN, as the loader fills it) must not nuke
    # every row; its feature columns stay NaN (XGBoost tolerates them).
    df = _frame(20, overrides={"QGL": np.full(20, np.nan)})
    with pytest.warns(UserWarning, match="(?i)nan|dead|sensor"):
        feat = make_features(df, window=5)
    assert len(feat) == 20 - 5 + 1
    assert feat["QGL__mean"].isna().all()
    assert feat["P-PDG__mean"].notna().all()


def test_all_sensors_dead_raises():
    df = _frame(10)
    for s in SENSORS:
        df[s] = np.nan
    with pytest.raises(ValueError):
        make_features(df, window=3)


def test_dropna_removes_windows_touching_nan():
    seq = np.arange(10, dtype=float)
    seq[5] = np.nan
    df = _frame(10, overrides={"P-PDG": seq})
    feat = make_features(df, window=3, dropna=True)
    # windows ending at indices 5,6,7 touch the NaN at index 5 -> dropped
    full = 10 - 3 + 1  # 8
    assert len(feat) == full - 3


# ------------------------------------------------------------- split / target
def test_split_xy_separates_features_from_label():
    feat = make_features(_frame(20), window=5)
    X, y = split_xy(feat)
    assert list(X.columns) == feature_names()
    assert TIMESTAMP not in X.columns and LABEL_COL not in X.columns
    assert len(X) == len(y) == len(feat)


def test_binary_target_marks_faults_including_transients():
    labels = pd.Series([0, 3, 103, 0, 9])  # normal, fault, transient-fault, normal, fault
    y = binary_target(labels)
    assert y.tolist() == [0, 1, 1, 0, 1]


# ------------------------------------------------------------------ integration
def test_integration_on_synthetic_instance():
    df = synthetic_instance(n_normal=300, n_transient=60, n_fault=300,
                            fault=EventClass.SEVERE_SLUGGING, seed=11)
    feat = make_features(df, window=30, step=5)
    X, y = split_xy(feat)
    assert np.isfinite(X.to_numpy()).all()
    assert X.shape[1] == len(SENSORS) * len(FEATURE_STATS)
    # both classes present in the binary target -> trainable
    bt = binary_target(y)
    assert set(bt.unique()) == {0, 1}

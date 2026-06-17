"""Synthetic 3W fixture — schema-conforming data so Case A can be built and demoed
without the multi-GB Petrobras download.

A generated instance walks through three labelled regimes — NORMAL, the faulty
TRANSIENT (class+100), then the STEADY fault — over the 8 instrumented sensors.
It must satisfy the schema exactly so the real data loader is a drop-in swap later.
"""
import numpy as np
import pandas as pd
import pytest

from ops_pred.case_a_wells.schema import (
    LABEL_COL,
    REQUIRED_COLUMNS,
    TIMESTAMP,
    EventClass,
    is_valid_raw_label,
    validate_columns,
)
from ops_pred.case_a_wells.synthetic import synthetic_instance


def test_frame_has_exactly_the_schema_columns_in_order():
    df = synthetic_instance(n_normal=10, n_transient=5, n_fault=10, seed=1)
    assert list(df.columns) == list(REQUIRED_COLUMNS)
    validate_columns(df.columns)  # must not raise


def test_length_is_sum_of_segments():
    df = synthetic_instance(n_normal=100, n_transient=30, n_fault=70, seed=1)
    assert len(df) == 200


def test_labels_walk_normal_then_transient_then_fault():
    fault = EventClass.SEVERE_SLUGGING
    df = synthetic_instance(n_normal=100, n_transient=30, n_fault=70, fault=fault, seed=1)
    labels = df[LABEL_COL].to_numpy()
    assert set(labels.tolist()) == {0, int(fault) + 100, int(fault)}
    assert (labels[:100] == 0).all()
    assert (labels[100:130] == int(fault) + 100).all()
    assert (labels[130:] == int(fault)).all()


def test_every_label_is_valid_3w_label():
    df = synthetic_instance(n_normal=50, n_transient=20, n_fault=50,
                            fault=EventClass.HYDRATE_PRODUCTION_LINE, seed=2)
    assert all(is_valid_raw_label(v) for v in df[LABEL_COL].unique())


def test_sensor_values_are_finite():
    df = synthetic_instance(n_normal=200, n_transient=50, n_fault=200, seed=3)
    sensors = df.drop(columns=[TIMESTAMP, LABEL_COL])
    assert np.isfinite(sensors.to_numpy()).all()
    assert (sensors.dtypes == float).all()


def test_timestamps_are_monotonic_increasing():
    df = synthetic_instance(n_normal=20, n_transient=10, n_fault=20, seed=4)
    ts = df[TIMESTAMP]
    assert ts.is_monotonic_increasing
    assert ts.is_unique


def test_is_deterministic_for_a_given_seed():
    a = synthetic_instance(n_normal=50, n_transient=20, n_fault=50, seed=7)
    b = synthetic_instance(n_normal=50, n_transient=20, n_fault=50, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seeds_differ():
    a = synthetic_instance(n_normal=50, n_transient=20, n_fault=50, seed=7)
    b = synthetic_instance(n_normal=50, n_transient=20, n_fault=50, seed=8)
    assert not a.drop(columns=[TIMESTAMP, LABEL_COL]).equals(
        b.drop(columns=[TIMESTAMP, LABEL_COL])
    )


def test_fault_signal_shifts_distribution_from_normal():
    # The fault regime should be distributionally different from the normal regime
    # (otherwise drift/model would have nothing to learn).
    df = synthetic_instance(n_normal=400, n_transient=80, n_fault=400,
                            fault=EventClass.SEVERE_SLUGGING, seed=5)
    normal = df.iloc[:400]
    fault = df.iloc[480:]
    # at least one sensor's mean moves by more than its normal-regime std
    moved = False
    for s in df.columns.drop([TIMESTAMP, LABEL_COL]):
        if abs(fault[s].mean() - normal[s].mean()) > normal[s].std():
            moved = True
            break
    assert moved


def test_normal_only_fault_is_rejected():
    with pytest.raises(ValueError):
        synthetic_instance(fault=EventClass.NORMAL, seed=0)

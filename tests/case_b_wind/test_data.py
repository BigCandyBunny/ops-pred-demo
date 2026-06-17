"""EDP wind loader — logbook join, horizon labelling, op-state filter, fallback.

The case-defining logic is label_scada: for each (turbine, timestamp) it finds the
next logged failure, computes time-to-failure, and assigns PRE_FAILURE within the
horizon / EXCLUDED during the post-failure recovery window / HEALTHY otherwise,
carrying the RUL target. Tested against the synthetic farm (no download needed);
the real-parquet path is tested with a written fixture.
"""
import numpy as np
import pandas as pd
import pytest

from ops_pred.case_b_wind.schema import (
    REQUIRED_COLUMNS,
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
    data_source,
    filter_operational,
    is_real_data_available,
    label_scada,
    load_or_synthetic,
    operational_mask,
)


# --------------------------------------------------------------- horizon labelling
def test_label_scada_marks_pre_failure_within_horizon():
    scada, log = synthetic_farm(turbines=("T07",), days=20, seed=1,
                                failures=[("T07", Component.GEARBOX, 15)])
    labelled = label_scada(scada, log, horizon_hours=48.0)
    assert {HEALTH_STATE_COL, FAULT_COMPONENT_COL, RUL_COL}.issubset(labelled.columns)

    fail_ts = pd.Timestamp(log.iloc[0][TIMESTAMP])
    t = labelled[TIMESTAMP]
    # a window 24 h before the failure is PRE_FAILURE on the right component
    pre = labelled[(t >= fail_ts - pd.Timedelta(hours=24)) & (t < fail_ts)]
    assert (pre[HEALTH_STATE_COL] == HealthState.PRE_FAILURE.value).all()
    assert (pre[FAULT_COMPONENT_COL] == int(Component.GEARBOX)).all()
    # RUL decreases toward the failure
    assert pre[RUL_COL].iloc[0] > pre[RUL_COL].iloc[-1]


def test_label_scada_marks_healthy_far_before_failure():
    scada, log = synthetic_farm(turbines=("T07",), days=20, seed=1,
                                failures=[("T07", Component.GEARBOX, 15)])
    labelled = label_scada(scada, log, horizon_hours=48.0)
    fail_ts = pd.Timestamp(log.iloc[0][TIMESTAMP])
    far = labelled[labelled[TIMESTAMP] < fail_ts - pd.Timedelta(days=5)]
    assert (far[HEALTH_STATE_COL] == HealthState.HEALTHY.value).all()


def test_label_scada_excludes_recovery_window_after_failure():
    scada, log = synthetic_farm(turbines=("T07",), days=20, seed=1,
                                failures=[("T07", Component.GEARBOX, 10)])
    labelled = label_scada(scada, log, horizon_hours=48.0, recovery_hours=24.0)
    fail_ts = pd.Timestamp(log.iloc[0][TIMESTAMP])
    rec = labelled[(labelled[TIMESTAMP] >= fail_ts)
                   & (labelled[TIMESTAMP] < fail_ts + pd.Timedelta(hours=24))]
    assert (rec[HEALTH_STATE_COL] == HealthState.EXCLUDED.value).all()


def test_label_scada_all_healthy_when_no_failures():
    scada, log = synthetic_farm(turbines=("T01",), days=5, seed=2, failures=[])
    labelled = label_scada(scada, log)
    assert (labelled[HEALTH_STATE_COL] == HealthState.HEALTHY.value).all()
    assert labelled[RUL_COL].isna().all()


# ----------------------------------------------------------- operational filter
def test_operational_mask_excludes_idle():
    scada, _ = synthetic_farm(turbines=("T01",), days=5, seed=3)
    mask = operational_mask(scada, min_power=10.0)
    assert (scada.loc[mask, "power"] > 10.0).all()
    kept = filter_operational(scada, min_power=10.0)
    assert len(kept) == int(mask.sum())
    assert (kept["power"] > 10.0).all()


# --------------------------------------------------------------- fallback / source
def test_load_or_synthetic_falls_back_when_empty(tmp_path):
    scada, log = load_or_synthetic(tmp_path / "absent", turbines=("T01",), days=3)
    assert list(scada.columns) == list(REQUIRED_COLUMNS)
    assert TURBINE_COL in scada.columns
    assert isinstance(log, pd.DataFrame)


def test_data_source_reflects_availability(tmp_path):
    assert data_source(tmp_path) == "synthetic"
    assert is_real_data_available(tmp_path) is False


# ----------------------------------------------------------------- real parquet path
def test_load_real_raises_clear_error_on_unaliased_columns(tmp_path):
    # real EDP parquet still carrying native column names -> a helpful ValueError
    # naming the missing canonical columns, not an opaque KeyError on stage.
    raw = pd.DataFrame({
        "Grd_Prod_Pwr_Avg": [1500.0],
        "Amb_WindSpeed_Avg": [9.0],
        TIMESTAMP: [pd.Timestamp("2017-01-01")],
        TURBINE_COL: ["T01"],
    })
    raw.to_parquet(tmp_path / "scada.parquet")
    assert is_real_data_available(tmp_path) is True
    with pytest.raises(ValueError, match="(?i)canonical|alias|missing"):
        load_or_synthetic(tmp_path)


def test_load_real_parquet_pair(tmp_path):
    scada, log = synthetic_farm(turbines=("T01", "T06"), days=3, seed=4)
    scada.to_parquet(tmp_path / "scada.parquet")
    log.to_parquet(tmp_path / "logbook.parquet")
    assert is_real_data_available(tmp_path) is True
    assert data_source(tmp_path) == "real"
    s2, l2 = load_or_synthetic(tmp_path)
    assert list(s2.columns) == list(REQUIRED_COLUMNS)
    assert len(s2) == len(scada)
    assert len(l2) == len(log)

"""Synthetic wind SCADA + logbook fixture — schema-conforming data for Case B.

Generates multi-turbine 10-minute SCADA (physical power curve, load-driven
thermals) plus a failure logbook, with a pre-failure degradation ramp injected on
the component's signal. Returns *unlabelled* SCADA + logbook; the horizon-labelling
join lives in data.py. Lets Case B be built and demoed without the EDP download.
"""
import numpy as np
import pandas as pd
import pytest

from ops_pred.case_b_wind.schema import (
    REQUIRED_COLUMNS,
    TIMESTAMP,
    TURBINE_COL,
    Component,
    validate_columns,
)
from ops_pred.case_b_wind.synthetic import DEGRADATION_SIGNAL, synthetic_farm


def test_scada_conforms_to_schema():
    scada, _ = synthetic_farm(turbines=("T01", "T06"), days=2, seed=1)
    assert list(scada.columns) == list(REQUIRED_COLUMNS)
    validate_columns(scada.columns)


def test_logbook_has_turbine_component_timestamp():
    _, log = synthetic_farm(turbines=("T07",), days=20, seed=1,
                            failures=[("T07", Component.GENERATOR_BEARING, 15)])
    assert set(["turbine_id", "component", TIMESTAMP]).issubset(log.columns)
    assert len(log) == 1
    assert log.iloc[0]["turbine_id"] == "T07"
    assert Component(log.iloc[0]["component"]) is Component.GENERATOR_BEARING


def test_row_count_matches_turbines_times_samples():
    scada, _ = synthetic_farm(turbines=("T01", "T06", "T07"), days=3,
                              freq_min=10, seed=1)
    per_turbine = 3 * 24 * 6  # 3 days * 24h * 6 samples/h
    assert len(scada) == 3 * per_turbine


def test_power_curve_is_physical():
    scada, _ = synthetic_farm(turbines=("T01",), days=5, seed=2)
    ws = scada["wind_speed"].to_numpy()
    p = scada["power"].to_numpy()
    assert (p >= 0).all()
    # below cut-in (3 m/s) there is essentially no power
    below = p[ws < 3.0]
    if below.size:
        assert below.max() < 50.0
    # strong winds produce strong power
    if (ws > 12.0).any():
        assert p[ws > 12.0].mean() > p[ws < 6.0].mean()


def test_signals_are_finite():
    scada, _ = synthetic_farm(turbines=("T01", "T06"), days=4, seed=3)
    sensors = scada.drop(columns=[TIMESTAMP, TURBINE_COL])
    assert np.isfinite(sensors.to_numpy()).all()


def test_timestamps_monotonic_per_turbine():
    scada, _ = synthetic_farm(turbines=("T01", "T06"), days=3, seed=4)
    for tid, grp in scada.groupby(TURBINE_COL):
        assert grp[TIMESTAMP].is_monotonic_increasing


def test_injected_failure_elevates_its_signal_before_failure():
    fail_day = 18
    scada, log = synthetic_farm(turbines=("T07",), days=25, seed=5,
                                failures=[("T07", Component.GEARBOX, fail_day)])
    sig = DEGRADATION_SIGNAL[Component.GEARBOX]
    t = scada[TIMESTAMP]
    fail_ts = log.iloc[0][TIMESTAMP]
    pre = scada.loc[(t >= fail_ts - pd.Timedelta(hours=24)) & (t < fail_ts), sig]
    early = scada.loc[t < fail_ts - pd.Timedelta(days=10), sig]
    # Degradation: the signal runs hot in the 24 h before failure. Only a ~1-sigma
    # raw-signal shift is expected — the thermal is load-driven (large inherent
    # variance), which is exactly why B1 uses power-curve/residual features to
    # separate degradation from normal load swings.
    assert pre.mean() > early.mean() + early.std()


def test_is_deterministic_for_a_given_seed():
    a, la = synthetic_farm(turbines=("T01",), days=3, seed=7)
    b, lb = synthetic_farm(turbines=("T01",), days=3, seed=7)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(la, lb)


def test_no_failures_yields_empty_logbook():
    _, log = synthetic_farm(turbines=("T01",), days=3, seed=8, failures=[])
    assert len(log) == 0

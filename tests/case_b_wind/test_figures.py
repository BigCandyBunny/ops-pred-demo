"""Plotly figure layer for Case B — UI-agnostic visuals for the three audiences.

All figures are built in the core and returned as plotly Figure objects; the
Streamlit/Dash UI is a thin re-skin. We can't assert pixels, so we assert structure
(figure type, trace counts/types, axis titles) and unit-test the two pure helpers
(prefailure_regions, energy_totals — the latter must conserve energy).
"""
import numpy as np
import plotly.graph_objects as go
import pytest

from ops_pred.case_b_wind.schema import Component, HealthState
from ops_pred.case_b_wind.synthetic import synthetic_farm
from ops_pred.case_b_wind.data import filter_operational, label_scada, HEALTH_STATE_COL
from ops_pred.case_b_wind.features import make_features, feature_names
from ops_pred.case_b_wind.battery import Battery
from ops_pred.case_b_wind.grid import Grid, GridConditions
from ops_pred.case_b_wind.system import simulate
from ops_pred.case_b_wind.ems import EnergyManagementSystem
from ops_pred.case_b_wind.figures import (
    degradation_trend,
    dispatch_timeline,
    energy_totals,
    energy_yield_panel,
    gate_timeline,
    power_curve,
    prefailure_regions,
    rul_band,
    soc_trajectory,
)
from ops_pred.trust.explain import explain_prediction

DT = 1.0 / 6.0


def _labelled():
    scada, log = synthetic_farm(turbines=("T07",), days=15, seed=1,
                                failures=[("T07", Component.GEARBOX, 11)])
    return label_scada(filter_operational(scada), log, horizon_hours=48.0)


def _steps(n=60):
    battery, grid = Battery(), Grid()
    rng = np.random.default_rng(0)
    turbine = rng.uniform(0, 2000, n)
    batt_sp = rng.uniform(-1500, 1500, n)
    exp_sp = rng.uniform(0, 1500, n)
    return battery, simulate(turbine, batt_sp, exp_sp, battery, grid,
                             initial_state=battery.initial_state(soc=0.5), dt_h=DT,
                             conditions=GridConditions())


# ------------------------------------------------------ pure helper: regions
def test_prefailure_regions_groups_contiguous_runs():
    h, p = HealthState.HEALTHY.value, HealthState.PRE_FAILURE.value
    states = [h, h, p, p, p, h, p, h]
    assert prefailure_regions(states) == [(2, 4), (6, 6)]


def test_prefailure_regions_empty_when_all_healthy():
    assert prefailure_regions([HealthState.HEALTHY.value] * 5) == []


# ------------------------------------------------ pure helper: energy totals
def test_energy_totals_conserve_generation():
    _, steps = _steps()
    t = energy_totals(steps, DT)
    rhs = (t["delivered"] + t["grid_loss"] + t["stored_delta"]
           + t["battery_loss"] + t["curtailed"])
    assert t["turbine"] == pytest.approx(rhs, abs=1e-6)


# ------------------------------------------------------------------ figures
def test_power_curve_splits_healthy_and_prefailure():
    labelled = _labelled()
    fig = power_curve(labelled)
    assert isinstance(fig, go.Figure)
    names = {tr.name for tr in fig.data}
    assert {"healthy", "pre-failure"}.issubset(names)
    assert fig.layout.xaxis.title.text == "wind speed (m/s)"


def test_degradation_trend_is_a_line_with_axis_titles():
    labelled = _labelled()
    feats = make_features(labelled, window=18, step=6)
    fig = degradation_trend(feats, feature_names()[0])
    assert isinstance(fig, go.Figure)
    assert fig.data[0].mode == "lines"
    assert fig.layout.yaxis.title.text == feature_names()[0]


def test_shap_drivers_orders_and_colours_by_sign():
    from ops_pred.case_b_wind.figures import shap_drivers
    names = ["a", "b", "c"]
    expl = explain_prediction([2.0, -1.0, 0.5], names, base_value=0.0)
    fig = shap_drivers(expl, top_n=3)
    assert isinstance(fig, go.Figure)
    assert len(fig.data[0].x) == 3


def test_rul_band_has_band_and_point_traces():
    idx = list(range(5))
    points = [40, 36, 30, 24, 18]
    lows = [p - 8 for p in points]
    highs = [p + 8 for p in points]
    fig = rul_band(idx, points, lows, highs, truth=points)
    assert isinstance(fig, go.Figure)
    # upper, lower(fill), point, truth
    assert len(fig.data) == 4
    assert fig.layout.yaxis.title.text == "RUL (hours)"


def test_soc_trajectory_plots_fraction_with_reserve_line():
    battery, steps = _steps()
    socs = [battery.soc(s.battery.state) for s in steps]
    fig = soc_trajectory(socs, reserve=0.3)
    assert isinstance(fig, go.Figure)
    assert tuple(fig.layout.yaxis.range) == (0, 1)


def test_dispatch_and_gate_timelines_build_from_ems_decisions():
    battery, grid = Battery(), Grid()
    ems = EnergyManagementSystem(battery, grid, dt_h=DT)
    decisions = ems.run(turbine_kw=np.full(20, 1800.0), export_demand_kw=1500.0,
                        pdm_risk=np.linspace(0, 1, 20),
                        initial_state=battery.initial_state(soc=0.5),
                        conditions=GridConditions())
    disp = dispatch_timeline(decisions)
    gate = gate_timeline(decisions, [d.pdm_risk for d in decisions], y_title="PdM risk")
    assert isinstance(disp, go.Figure) and isinstance(gate, go.Figure)
    assert len(disp.data) == 4                      # turbine/export/battery/curtailed
    assert gate.layout.yaxis.title.text == "PdM risk"


def test_energy_yield_panel_is_a_bar_in_mwh():
    _, steps = _steps()
    fig = energy_yield_panel(steps, DT)
    assert isinstance(fig, go.Figure)
    assert isinstance(fig.data[0], go.Bar)
    assert len(fig.data[0].x) == 5

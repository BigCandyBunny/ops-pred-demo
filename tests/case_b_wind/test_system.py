"""Co-simulation — turbine -> battery -> grid, one auditable energy-conserving step.

``cosim_step`` propagates an explicit dispatch (battery power setpoint + export
setpoint) through the battery and grid physics and reports the full energy balance.
The headline property: nothing is created or destroyed —

    turbine_energy == delivered_onshore + grid_loss + Δstored + battery_loss + curtailed

holds for *any* setpoints, and every component limit is respected. The dispatch
*policy* that chooses those setpoints is the gated EMS (B4); B3 is the physics it
runs on. ``simulate`` rolls the step over a series. Derived/synthetic -> "S".
"""
import numpy as np
import pytest

from ops_pred.case_b_wind.schema import Provenance
from ops_pred.case_b_wind.battery import Battery, BatteryParams
from ops_pred.case_b_wind.grid import Grid, GridConditions, GridParams
from ops_pred.case_b_wind.system import SystemStep, cosim_step, simulate

DT = 1.0 / 6.0
NOMINAL = GridConditions()


@pytest.fixture
def models():
    return Battery(BatteryParams()), Grid(GridParams())


def _balance_residual(turbine_kw, step, dt=DT):
    produced = turbine_kw * dt
    consumed = (
        step.grid.delivered_kw * dt
        + step.grid.loss_kw * dt
        + step.battery.energy_to_storage_kwh
        + step.battery.loss_kwh
        + step.curtailed_kw * dt
    )
    return produced - consumed


# ----------------------------------------------------- energy conservation (core)
def test_energy_is_conserved_for_arbitrary_setpoints(models):
    battery, grid = models
    rng = np.random.default_rng(3)
    bstate = battery.initial_state(soc=0.5)
    prev_export = 0.0
    for _ in range(500):
        turbine = float(rng.uniform(0, 4000))
        batt_sp = float(rng.uniform(-2500, 2500))
        exp_sp = float(rng.uniform(0, 3500))
        cond = GridConditions(frequency_hz=float(rng.uniform(49.6, 50.6)),
                              voltage_pu=float(rng.uniform(0.92, 1.12)))
        step = cosim_step(turbine, batt_sp, exp_sp, battery, bstate, grid,
                          prev_export, dt_h=DT, conditions=cond)
        assert _balance_residual(turbine, step) == pytest.approx(0.0, abs=1e-6)
        assert step.curtailed_kw >= -1e-6
        bstate = step.battery.state
        prev_export = step.grid.accepted_kw


def test_cosim_rejects_non_finite_inputs(models):
    battery, grid = models
    s = battery.initial_state(soc=0.5)
    with pytest.raises(ValueError):
        cosim_step(float("nan"), 0.0, 500.0, battery, s, grid, 0.0, dt_h=DT, conditions=NOMINAL)
    with pytest.raises(ValueError):
        cosim_step(1000.0, float("inf"), 500.0, battery, s, grid, 0.0, dt_h=DT, conditions=NOMINAL)
    with pytest.raises(ValueError):
        cosim_step(1000.0, 0.0, float("nan"), battery, s, grid, 0.0, dt_h=DT, conditions=NOMINAL)


def test_negative_turbine_is_treated_as_zero_generation_and_conserves(models):
    battery, grid = models
    s = battery.initial_state(soc=0.5)
    step = cosim_step(-500.0, 0.0, 200.0, battery, s, grid, 0.0, dt_h=DT, conditions=NOMINAL)
    assert step.turbine_kw == 0.0                       # parked/motoring -> no generation
    assert _balance_residual(0.0, step) == pytest.approx(0.0, abs=1e-6)


def test_limits_respected_end_to_end(models):
    battery, grid = models
    bstate = battery.initial_state(soc=0.5)
    step = cosim_step(4000.0, 1e9, 1e9, battery, bstate, grid, 0.0,
                      dt_h=DT, conditions=NOMINAL)
    assert step.battery.power_kw <= battery.params.max_charge_kw + 1e-6
    assert step.grid.accepted_kw <= grid.params.export_capacity_kw + 1e-6
    assert step.grid.accepted_kw - 0.0 <= grid.params.max_ramp_kw_per_step + 1e-6


def test_surplus_curtailed_when_battery_full_and_export_capped(models):
    battery, grid = models
    bstate = battery.initial_state(soc=battery.params.soc_max)  # can't store more
    # huge generation, modest export setpoint -> surplus has nowhere to go
    step = cosim_step(4000.0, 2000.0, 500.0, battery, bstate, grid, 500.0,
                      dt_h=DT, conditions=NOMINAL)
    assert step.curtailed_kw > 0


def test_battery_can_supply_export_above_turbine_output(models):
    battery, grid = models
    bstate = battery.initial_state(soc=0.8)  # charged, ready to help
    # low wind, but discharge to meet a larger export target
    step = cosim_step(200.0, -1500.0, 1500.0, battery, bstate, grid, 1500.0,
                      dt_h=DT, conditions=NOMINAL)
    assert step.battery.power_kw < 0          # discharging
    assert step.grid.accepted_kw > 200.0      # exporting more than the turbine made


# ----------------------------------------------------------------------- rollout
def test_simulate_rolls_over_a_series_and_keeps_soc_in_bounds(models):
    battery, grid = models
    n = 300
    rng = np.random.default_rng(4)
    turbine = rng.uniform(0, 4000, n)
    batt_sp = rng.uniform(-2000, 2000, n)
    exp_sp = rng.uniform(0, 3000, n)
    steps = simulate(turbine, batt_sp, exp_sp, battery, grid,
                     initial_state=battery.initial_state(soc=0.5),
                     dt_h=DT, conditions=NOMINAL)
    assert len(steps) == n
    for st in steps:
        soc = battery.soc(st.battery.state)
        assert battery.params.soc_min - 1e-3 <= soc <= battery.params.soc_max + 1e-3


# ---------------------------------------------------------------------- provenance
def test_step_is_labelled_synthetic(models):
    battery, grid = models
    step = cosim_step(2000.0, 0.0, 1500.0, battery, battery.initial_state(soc=0.5),
                      grid, 1500.0, dt_h=DT, conditions=NOMINAL)
    assert isinstance(step, SystemStep)
    assert step.provenance is Provenance.SYNTHETIC

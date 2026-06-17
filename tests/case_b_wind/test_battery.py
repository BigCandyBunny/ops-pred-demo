"""Battery model — discrete-time SoC dynamics with thermal + ageing (higher-fidelity).

A grid-scale battery integrated each time step: a power request (>0 charge, <0
discharge) is clamped to the converter's power limits and the SoC operating window,
charge/discharge efficiency turns the round trip into heat, the cell temperature
rises with loss and relaxes toward ambient, and cumulative throughput (accelerated by
temperature) fades the state of health. The headline invariant is energy
conservation at the terminals: ``power_kw * dt == Δstored + loss``. Derived/synthetic
component, so it carries provenance "S".
"""
import numpy as np
import pytest

from ops_pred.case_b_wind.schema import Provenance
from ops_pred.case_b_wind.battery import Battery, BatteryParams, BatteryState


# --------------------------------------------------------------- guard rails
@pytest.mark.parametrize("bad", [
    dict(capacity_kwh=0.0), dict(charge_efficiency=0.0), dict(charge_efficiency=1.5),
    dict(discharge_efficiency=0.0), dict(cycle_life=0.0),
    dict(thermal_mass_kwh_per_c=0.0), dict(soc_min=0.9, soc_max=0.5),
    dict(max_charge_kw=-1.0), dict(eol_fade=1.0),
])
def test_battery_params_reject_degenerate_values(bad):
    with pytest.raises(ValueError):
        BatteryParams(**bad)


def test_battery_step_rejects_non_finite_request():
    b = Battery()
    s0 = b.initial_state(soc=0.5)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            b.step(s0, request_kw=bad, dt_h=1.0 / 6.0)

DT = 1.0 / 6.0  # 10-minute step, hours


@pytest.fixture
def battery():
    return Battery(BatteryParams())


# ----------------------------------------------------------------- basic dynamics
def test_charging_increases_stored_energy(battery):
    s0 = battery.initial_state(soc=0.5)
    step = battery.step(s0, request_kw=1000.0, dt_h=DT)
    assert step.state.stored_kwh > s0.stored_kwh
    assert step.power_kw > 0
    assert step.energy_to_storage_kwh > 0


def test_discharging_decreases_stored_energy(battery):
    s0 = battery.initial_state(soc=0.5)
    step = battery.step(s0, request_kw=-1000.0, dt_h=DT)
    assert step.state.stored_kwh < s0.stored_kwh
    assert step.power_kw < 0
    assert step.energy_to_storage_kwh < 0


def test_idle_only_relaxes_temperature(battery):
    s0 = battery.initial_state(soc=0.5, temperature_c=40.0)  # hot, ambient cooler
    step = battery.step(s0, request_kw=0.0, dt_h=DT, ambient_c=15.0)
    assert step.state.stored_kwh == pytest.approx(s0.stored_kwh)
    assert step.state.temperature_c < s0.temperature_c  # cools toward ambient
    assert step.loss_kwh == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------------- limits
def test_charge_power_is_clamped_to_max(battery):
    s0 = battery.initial_state(soc=0.5)
    step = battery.step(s0, request_kw=1e9, dt_h=DT)
    assert step.power_kw <= battery.params.max_charge_kw + 1e-6
    assert step.clamped is True


def test_discharge_power_is_clamped_to_max(battery):
    s0 = battery.initial_state(soc=0.5)
    step = battery.step(s0, request_kw=-1e9, dt_h=DT)
    assert step.power_kw >= -battery.params.max_discharge_kw - 1e-6
    assert step.clamped is True


def test_cannot_charge_past_soc_max(battery):
    s0 = battery.initial_state(soc=battery.params.soc_max)  # already full
    step = battery.step(s0, request_kw=battery.params.max_charge_kw, dt_h=DT)
    assert battery.soc(step.state) <= battery.params.soc_max + 1e-6
    assert step.energy_to_storage_kwh == pytest.approx(0.0, abs=1e-6)


def test_cannot_discharge_below_soc_min(battery):
    s0 = battery.initial_state(soc=battery.params.soc_min)  # already empty
    step = battery.step(s0, request_kw=-battery.params.max_discharge_kw, dt_h=DT)
    assert battery.soc(step.state) >= battery.params.soc_min - 1e-6
    assert step.energy_to_storage_kwh == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------- energy conservation (property)
def test_terminal_energy_conservation_over_random_requests(battery):
    rng = np.random.default_rng(0)
    s = battery.initial_state(soc=0.5)
    for _ in range(400):
        req = float(rng.uniform(-2500, 2500))
        step = battery.step(s, request_kw=req, dt_h=DT, ambient_c=15.0)
        # power_kw*dt == Δstored + loss  (terminal energy balance)
        assert step.power_kw * DT == pytest.approx(
            step.energy_to_storage_kwh + step.loss_kwh, abs=1e-6
        )
        assert step.loss_kwh >= -1e-9
        s = step.state


def test_soc_stays_within_operating_window_over_long_walk(battery):
    rng = np.random.default_rng(1)
    s = battery.initial_state(soc=0.5)
    for _ in range(1000):
        step = battery.step(s, request_kw=float(rng.uniform(-2500, 2500)), dt_h=DT)
        soc = battery.soc(step.state)
        assert battery.params.soc_min - 1e-3 <= soc <= battery.params.soc_max + 1e-3
        s = step.state


def test_round_trip_loses_energy_to_efficiency(battery):
    s0 = battery.initial_state(soc=0.5)
    charged = battery.step(s0, request_kw=1000.0, dt_h=DT)
    discharged = battery.step(charged.state, request_kw=-1000.0, dt_h=DT)
    # net stored unchanged-ish but some energy lost as heat both ways
    assert charged.loss_kwh > 0 and discharged.loss_kwh > 0


# ----------------------------------------------------------- thermal + degradation
def test_heavy_cycling_heats_the_cell(battery):
    s = battery.initial_state(soc=0.5, temperature_c=15.0)
    for _ in range(50):
        s = battery.step(s, request_kw=2000.0, dt_h=DT, ambient_c=15.0).state
        if battery.soc(s) > 0.9:
            s = battery.step(s, request_kw=-2000.0, dt_h=DT, ambient_c=15.0).state
    assert s.temperature_c > 15.0


def test_soh_decreases_monotonically_with_use(battery):
    s = battery.initial_state(soc=0.5)
    prev = s.soh
    for _ in range(200):
        s = battery.step(s, request_kw=2000.0, dt_h=DT).state
        s = battery.step(s, request_kw=-2000.0, dt_h=DT).state
        assert s.soh <= prev + 1e-12
        prev = s.soh
    assert s.soh < 1.0  # measurable fade after cycling


def test_high_temperature_accelerates_ageing():
    params = BatteryParams()
    b = Battery(params)
    cool = b.step(b.initial_state(soc=0.5, temperature_c=15.0),
                  request_kw=2000.0, dt_h=DT, ambient_c=15.0)
    hot = b.step(b.initial_state(soc=0.5, temperature_c=45.0),
                 request_kw=2000.0, dt_h=DT, ambient_c=45.0)
    cool_fade = 1.0 - cool.state.soh
    hot_fade = 1.0 - hot.state.soh
    assert hot_fade > cool_fade


# ---------------------------------------------------------------------- provenance
def test_state_is_labelled_synthetic(battery):
    s = battery.initial_state(soc=0.5)
    assert s.provenance is Provenance.SYNTHETIC
    assert s.provenance.value == "S"

"""Grid export model — surplus-to-onshore link with losses + grid-code constraints.

An export request onto the onshore link is bounded by: the link's thermal capacity,
a per-step ramp-rate limit (grid code), and frequency/voltage curtailment (over-
frequency or out-of-band voltage forces a reduction). Transmission losses (a fixed
converter term plus a resistive I²R term) mean less power arrives onshore than is
exported. The invariant is ``delivered + loss == accepted``. Derived/synthetic, so it
carries provenance "S".
"""
import numpy as np
import pytest

from ops_pred.case_b_wind.schema import Provenance
from ops_pred.case_b_wind.grid import Grid, GridConditions, GridParams

DT = 1.0 / 6.0
NOMINAL = GridConditions()  # 50 Hz, 1.0 pu


@pytest.fixture
def grid():
    return Grid(GridParams())


# --------------------------------------------------------------- guard rails
@pytest.mark.parametrize("bad", [
    dict(export_capacity_kw=0.0), dict(freq_zero_hz=0.0), dict(voltage_zero_pu=0.0),
    dict(converter_loss_frac=1.0), dict(max_ramp_kw_per_step=-1.0),
])
def test_grid_params_reject_degenerate_values(bad):
    with pytest.raises(ValueError):
        GridParams(**bad)


def test_grid_step_rejects_non_finite_inputs(grid):
    with pytest.raises(ValueError):
        grid.step(float("nan"), DT, NOMINAL, 0.0)
    with pytest.raises(ValueError):
        grid.step(500.0, DT, GridConditions(frequency_hz=float("nan")), 0.0)
    with pytest.raises(ValueError):
        grid.step(500.0, DT, NOMINAL, float("inf"))


def test_negative_prev_export_does_not_produce_negative_export(grid):
    step = grid.step(500.0, DT, NOMINAL, prev_export_kw=-1e6)
    assert step.accepted_kw >= 0.0
    assert step.delivered_kw >= 0.0


# -------------------------------------------------------- losses + conservation
def test_delivered_plus_loss_equals_accepted(grid):
    step = grid.step(2000.0, dt_h=DT, conditions=NOMINAL, prev_export_kw=2000.0)
    assert step.delivered_kw + step.loss_kw == pytest.approx(step.accepted_kw, abs=1e-6)
    assert step.delivered_kw < step.accepted_kw   # lossy link
    assert step.loss_kw > 0


def test_no_export_means_no_loss(grid):
    step = grid.step(0.0, dt_h=DT, conditions=NOMINAL, prev_export_kw=0.0)
    assert step.accepted_kw == pytest.approx(0.0)
    assert step.loss_kw == pytest.approx(0.0)
    assert step.delivered_kw == pytest.approx(0.0)


def test_negative_request_is_floored_to_zero(grid):
    step = grid.step(-500.0, dt_h=DT, conditions=NOMINAL, prev_export_kw=0.0)
    assert step.accepted_kw == pytest.approx(0.0)


# ----------------------------------------------------------------------- limits
def test_export_capped_at_capacity(grid):
    cap = grid.params.export_capacity_kw
    step = grid.step(1e9, dt_h=DT, conditions=NOMINAL, prev_export_kw=cap)
    assert step.accepted_kw <= cap + 1e-6
    assert step.binding_constraint == "capacity"
    assert step.curtailed_kw > 0


def test_ramp_rate_limits_step_change(grid):
    prev = 0.0
    step = grid.step(grid.params.export_capacity_kw, dt_h=DT,
                     conditions=NOMINAL, prev_export_kw=prev)
    assert step.accepted_kw - prev <= grid.params.max_ramp_kw_per_step + 1e-6
    assert step.binding_constraint == "ramp"


def test_ramp_rate_limits_both_directions(grid):
    prev = grid.params.export_capacity_kw
    step = grid.step(0.0, dt_h=DT, conditions=NOMINAL, prev_export_kw=prev)
    assert prev - step.accepted_kw <= grid.params.max_ramp_kw_per_step + 1e-6


# ------------------------------------------------------- frequency / voltage curtail
def test_over_frequency_curtails_export(grid):
    over = GridConditions(frequency_hz=50.0 + grid.params.freq_band_hz + 0.3)
    full = grid.params.export_capacity_kw
    step = grid.step(full, dt_h=DT, conditions=over, prev_export_kw=full)
    assert step.accepted_kw < full
    assert step.binding_constraint == "frequency"


def test_within_band_frequency_does_not_curtail(grid):
    ok = GridConditions(frequency_hz=50.0 + grid.params.freq_band_hz * 0.5)
    full = grid.params.export_capacity_kw
    step = grid.step(full, dt_h=DT, conditions=ok, prev_export_kw=full)
    assert step.accepted_kw == pytest.approx(full, rel=1e-6)


def test_out_of_band_voltage_curtails_export(grid):
    hv = GridConditions(voltage_pu=1.0 + grid.params.voltage_band_pu + 0.05)
    full = grid.params.export_capacity_kw
    step = grid.step(full, dt_h=DT, conditions=hv, prev_export_kw=full)
    assert step.accepted_kw < full
    assert step.binding_constraint == "voltage"


# ---------------------------------------------------- conservation (property sweep)
def test_conservation_and_bounds_over_random_conditions(grid):
    rng = np.random.default_rng(2)
    prev = 0.0
    cap = grid.params.export_capacity_kw
    for _ in range(400):
        cond = GridConditions(
            frequency_hz=float(rng.uniform(49.5, 50.7)),
            voltage_pu=float(rng.uniform(0.9, 1.15)),
        )
        step = grid.step(float(rng.uniform(-500, cap * 1.5)), dt_h=DT,
                         conditions=cond, prev_export_kw=prev)
        assert 0.0 - 1e-6 <= step.accepted_kw <= cap + 1e-6
        assert step.delivered_kw + step.loss_kw == pytest.approx(step.accepted_kw, abs=1e-6)
        assert step.delivered_kw >= -1e-9
        # up-ramp is always bounded; a protective freq/voltage curtailment may force
        # a faster *down*-ramp (safety overrides smoothness).
        ramp = grid.params.max_ramp_kw_per_step
        assert step.accepted_kw - prev <= ramp + 1e-6
        if step.binding_constraint not in ("frequency", "voltage"):
            assert prev - step.accepted_kw <= ramp + 1e-6
        prev = step.accepted_kw


# ---------------------------------------------------------------------- provenance
def test_step_is_labelled_synthetic(grid):
    step = grid.step(1000.0, dt_h=DT, conditions=NOMINAL, prev_export_kw=1000.0)
    assert step.provenance is Provenance.SYNTHETIC

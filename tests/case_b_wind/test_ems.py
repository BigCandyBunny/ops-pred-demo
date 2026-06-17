"""Energy-management supervisory controller — gated, audited, PdM-risk-aware dispatch.

The EMS closes Case B's loop: each step it chooses a dispatch (battery power +
export setpoints), runs it through the staged-autonomy gate, and applies it to the
tested co-simulation plant. Two behaviours carry the story:

* **Baseline** — hold export at demand, charging surplus and discharging to cover a
  deficit.
* **PdM-risk modulation** — when a component is near failure (high risk), cut the
  export commitment and raise a SoC *reserve floor* that limits discharge, so the
  system banks energy to ride through a likely turbine trip ("de-risk export").

A large risk-driven curtailment is high-severity and escalates to a human (as in the
failure-handling agent); when it isn't approved, the EMS applies a safe "hold steady"
fallback. Significant input drift also blocks autonomous execution. Every decision is
hash-chain audited. Tests assert the *control + trust behaviours*, not tuning.
"""
import numpy as np
import pytest

from ops_pred.case_b_wind.schema import Component
from ops_pred.case_b_wind.battery import Battery, BatteryParams
from ops_pred.case_b_wind.grid import Grid, GridConditions, GridParams
from ops_pred.case_b_wind.ems import Dispatch, EMSDecision, EnergyManagementSystem
from ops_pred.trust.audit import AuditTrail
from ops_pred.trust.autonomy import AutonomyLevel, Decision, Guardrails
from ops_pred.trust.drift import DriftBand

DT = 1.0 / 6.0
NOMINAL = GridConditions()
PERMISSIVE = Guardrails(min_confidence=0.0, max_auto_severity=5,
                        max_auto_cost_eur=1e12, allow_irreversible_auto=True)


@pytest.fixture
def models():
    return Battery(BatteryParams()), Grid(GridParams())


def _ems(models, **kw):
    battery, grid = models
    return EnergyManagementSystem(battery, grid, dt_h=DT, **kw)


# ----------------------------------------------------- dispatch policy (pure)
def test_baseline_holds_export_at_demand_and_banks_surplus(models):
    ems = _ems(models)
    battery, _ = models
    state = battery.initial_state(soc=0.5)
    d = ems._propose(turbine_kw=2500.0, export_demand_kw=2000.0, state=state, pdm_risk=0.0)
    assert d.export_setpoint == pytest.approx(2000.0)        # no risk -> full demand
    assert d.battery_setpoint == pytest.approx(500.0)        # surplus charges battery


def test_high_risk_cuts_export_and_banks_more_energy(models):
    ems = _ems(models)
    battery, _ = models
    state = battery.initial_state(soc=0.5)
    low = ems._propose(2500.0, 2000.0, state, pdm_risk=0.0)
    high = ems._propose(2500.0, 2000.0, state, pdm_risk=0.8)
    assert high.export_setpoint < low.export_setpoint        # de-risk export
    assert high.battery_setpoint > low.battery_setpoint      # bank more energy
    assert high.reserve_soc > low.reserve_soc


def test_high_risk_reserve_floor_limits_discharge(models):
    ems = _ems(models)
    battery, _ = models
    state = battery.initial_state(soc=0.5)
    # low wind, high demand -> baseline wants a deep discharge
    low = ems._propose(200.0, 2000.0, state, pdm_risk=0.0)
    high = ems._propose(200.0, 2000.0, state, pdm_risk=0.9)
    assert low.battery_setpoint < 0 and high.battery_setpoint < 0   # both discharge
    assert high.battery_setpoint > low.battery_setpoint            # but high risk less


# ------------------------------------------------------------- gate + execution
def test_routine_dispatch_auto_executes(models):
    audit = AuditTrail()
    ems = _ems(models, autonomy_level=AutonomyLevel.AUTO_BOUNDED, audit=audit)
    battery, _ = models
    d = ems.step(turbine_kw=2500.0, export_demand_kw=2000.0,
                 battery_state=battery.initial_state(soc=0.5), prev_export_kw=2000.0,
                 pdm_risk=0.0, conditions=NOMINAL)
    assert isinstance(d, EMSDecision)
    assert d.action.kind == "dispatch"
    assert d.gate.decision is Decision.EXECUTE
    assert d.executed is True
    assert d.dispatch == d.proposed
    assert d.audit_seq == 0 and len(audit) == 1


def test_large_risk_curtailment_requires_human_and_falls_back(models):
    ems = _ems(models, autonomy_level=AutonomyLevel.AUTO_BOUNDED, guardrails=Guardrails())
    battery, _ = models
    d = ems.step(turbine_kw=2500.0, export_demand_kw=2000.0,
                 battery_state=battery.initial_state(soc=0.5), prev_export_kw=2000.0,
                 pdm_risk=1.0, component=Component.GEARBOX, conditions=NOMINAL)
    assert d.action.kind == "curtail_export"
    assert d.action.severity > Guardrails().max_auto_severity
    assert d.gate.decision is Decision.REQUIRE_APPROVAL
    assert d.requires_human is True and d.executed is False
    assert d.proposed.export_setpoint < 2000.0          # controller wanted to cut
    assert d.dispatch.export_setpoint == pytest.approx(2000.0)  # safe fallback held export


def test_non_finite_risk_fails_safe_to_protection(models):
    # A NaN/inf risk must not silently disable the de-risk-export protection;
    # it fails *safe* to maximum protection (curtail), which then needs a human.
    ems = _ems(models, autonomy_level=AutonomyLevel.AUTO_BOUNDED, guardrails=Guardrails())
    battery, _ = models
    for bad in (float("nan"), float("inf")):
        d = ems.step(turbine_kw=2500.0, export_demand_kw=2000.0,
                     battery_state=battery.initial_state(soc=0.5), prev_export_kw=2000.0,
                     pdm_risk=bad, conditions=NOMINAL)
        assert d.action.kind == "curtail_export"
        assert d.proposed.export_setpoint < 2000.0
        assert d.executed is False and d.requires_human is True


def test_run_rejects_mismatched_series_lengths(models):
    battery, _ = models
    ems = _ems(models)
    with pytest.raises(ValueError):
        ems.run(turbine_kw=[1000.0, 1100.0, 1200.0], export_demand_kw=1200.0,
                pdm_risk=[0.1, 0.2],  # one short
                initial_state=battery.initial_state(soc=0.5), conditions=NOMINAL)


def test_significant_drift_blocks_autonomous_execution(models):
    battery, _ = models
    ems = _ems(models, autonomy_level=AutonomyLevel.AUTO_BOUNDED, guardrails=PERMISSIVE)
    kw = dict(turbine_kw=2500.0, export_demand_kw=2000.0,
              battery_state=battery.initial_state(soc=0.5), prev_export_kw=2000.0,
              pdm_risk=0.0, conditions=NOMINAL)
    assert ems.step(drift_band=DriftBand.STABLE, **kw).executed is True
    d = ems.step(drift_band=DriftBand.SIGNIFICANT, **kw)
    assert d.executed is False and d.requires_human is True
    assert d.gate.decision is Decision.REQUIRE_APPROVAL
    assert any("drift" in r.lower() for r in d.gate.reasons)


# --------------------------------------------------------------- applied plant step
def test_applied_dispatch_conserves_energy(models):
    battery, _ = models
    ems = _ems(models, autonomy_level=AutonomyLevel.AUTO, guardrails=PERMISSIVE)
    d = ems.step(turbine_kw=2500.0, export_demand_kw=2000.0,
                 battery_state=battery.initial_state(soc=0.5), prev_export_kw=2000.0,
                 pdm_risk=0.3, conditions=NOMINAL)
    assert d.system.balance_residual_kwh == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------ closed loop
def test_run_is_a_closed_loop_that_conserves_energy_and_keeps_soc_in_bounds(models):
    battery, _ = models
    audit = AuditTrail()
    ems = _ems(models, autonomy_level=AutonomyLevel.AUTO, guardrails=PERMISSIVE, audit=audit)
    n = 200
    rng = np.random.default_rng(5)
    turbine = rng.uniform(0, 4000, n)
    demand = np.full(n, 2000.0)
    risk = np.clip(rng.uniform(-0.2, 1.0, n), 0.0, 1.0)
    decisions = ems.run(turbine_kw=turbine, export_demand_kw=demand, pdm_risk=risk,
                        initial_state=battery.initial_state(soc=0.5), conditions=NOMINAL)
    assert len(decisions) == n
    for d in decisions:
        assert d.system.balance_residual_kwh == pytest.approx(0.0, abs=1e-6)
        soc = battery.soc(d.system.battery.state)
        assert battery.params.soc_min - 1e-3 <= soc <= battery.params.soc_max + 1e-3
    assert len(audit) == n
    assert audit.verify().ok is True
    assert [d.audit_seq for d in decisions] == list(range(n))


def test_run_carries_state_and_prev_export_forward(models):
    battery, _ = models
    ems = _ems(models, autonomy_level=AutonomyLevel.AUTO, guardrails=PERMISSIVE)
    turbine = [2500.0, 2500.0, 2500.0]
    decisions = ems.run(turbine_kw=turbine, export_demand_kw=2000.0, pdm_risk=0.0,
                        initial_state=battery.initial_state(soc=0.5), conditions=NOMINAL)
    # SoC should rise across steps (charging surplus each step)
    socs = [battery.soc(d.system.battery.state) for d in decisions]
    assert socs[0] < socs[1] < socs[2]


def test_component_is_recorded_in_decision(models):
    battery, _ = models
    ems = _ems(models, autonomy_level=AutonomyLevel.AUTO, guardrails=PERMISSIVE)
    d = ems.step(turbine_kw=2500.0, export_demand_kw=2000.0,
                 battery_state=battery.initial_state(soc=0.5), prev_export_kw=2000.0,
                 pdm_risk=0.6, component=Component.GENERATOR_BEARING, conditions=NOMINAL)
    assert d.component is Component.GENERATOR_BEARING

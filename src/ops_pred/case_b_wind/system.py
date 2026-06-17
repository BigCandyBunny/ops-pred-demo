"""Co-simulation — turbine -> battery -> grid, one energy-conserving step.

``cosim_step`` takes the turbine generation and an explicit **dispatch** (a battery
power setpoint and an export setpoint), propagates them through the battery and grid
physics, and reports the resulting energy balance. It enforces feasibility — you can
only export what is on the bus after charging/discharging — and accounts for every
joule, so for any setpoints:

    turbine_energy == delivered_onshore + grid_loss + Δstored + battery_loss + curtailed

The dispatch *policy* that chooses the setpoints (store / export / curtail, tied to
PdM risk and gated by the autonomy ladder) is the EMS in B4; this module is the
physics it runs on. ``simulate`` rolls the step over a series of inputs.

Bus sign convention: charging draws from the bus, discharging feeds it, so the power
available to export is ``turbine_kw - battery.power_kw``. Provenance "S".
"""
import math
from dataclasses import dataclass

import numpy as np

from .battery import BatteryStep
from .grid import GridConditions, GridStep
from .schema import Provenance

PROVENANCE = Provenance.SYNTHETIC


@dataclass(frozen=True)
class SystemStep:
    turbine_kw: float
    battery: BatteryStep
    grid: GridStep
    curtailed_kw: float          # generation neither exported nor stored (overflow)
    balance_residual_kwh: float  # energy-conservation check; ~0
    provenance: Provenance = PROVENANCE


def cosim_step(turbine_kw, battery_setpoint_kw, export_setpoint_kw,
               battery, battery_state, grid, prev_export_kw,
               dt_h, conditions=None, ambient_c=15.0):
    """Propagate one dispatch through battery + grid; return the full energy balance."""
    conditions = conditions or GridConditions()
    if not (math.isfinite(turbine_kw) and math.isfinite(battery_setpoint_kw)
            and math.isfinite(export_setpoint_kw)):
        raise ValueError("turbine_kw and setpoints must all be finite")
    # negative active power (a parked/motoring turbine) is treated as zero generation
    # for the export-only system, keeping the energy balance exact and explicit.
    turbine_kw = max(0.0, turbine_kw)

    # No grid import: the battery can only charge from generation, so a charge
    # setpoint is capped at the turbine's current output (discharge is unaffected).
    setpoint = battery_setpoint_kw
    if setpoint > 0:
        setpoint = min(setpoint, max(0.0, turbine_kw))

    # battery first: it sets how much is left on the bus to export
    bstep = battery.step(battery_state, setpoint, dt_h, ambient_c=ambient_c)

    # bus power available for export: generation, minus charge, plus discharge (>= 0)
    available = max(0.0, turbine_kw - bstep.power_kw)
    gstep = grid.step(export_setpoint_kw, dt_h, conditions, prev_export_kw,
                      max_export_kw=available)

    # whatever the bus can neither export nor store is curtailed (spilled)
    curtailed = max(0.0, available - gstep.accepted_kw)

    produced = turbine_kw * dt_h
    consumed = (
        gstep.delivered_kw * dt_h
        + gstep.loss_kw * dt_h
        + bstep.energy_to_storage_kwh
        + bstep.loss_kwh
        + curtailed * dt_h
    )
    return SystemStep(
        turbine_kw=turbine_kw,
        battery=bstep,
        grid=gstep,
        curtailed_kw=curtailed,
        balance_residual_kwh=produced - consumed,
    )


def simulate(turbine_kw, battery_setpoint_kw, export_setpoint_kw, battery, grid,
             initial_state, dt_h, conditions=None, ambient_c=15.0):
    """Roll :func:`cosim_step` over equal-length input series. Returns a list of steps.

    ``conditions`` / ``ambient_c`` may be a scalar (broadcast to every step) or a
    per-step sequence. The previous export carries forward to enforce ramp limits.
    """
    turbine_kw = np.asarray(turbine_kw, dtype=float)
    batt_sp = np.asarray(battery_setpoint_kw, dtype=float)
    exp_sp = np.asarray(export_setpoint_kw, dtype=float)
    n = len(turbine_kw)
    if not (len(batt_sp) == len(exp_sp) == n):
        raise ValueError("turbine_kw and setpoint series must be the same length")

    def _at(seq, i, default):
        if seq is None:
            return default
        if isinstance(seq, (list, tuple, np.ndarray)):
            return seq[i]
        return seq  # scalar broadcast

    steps = []
    state = initial_state
    prev_export = 0.0
    for i in range(n):
        step = cosim_step(
            float(turbine_kw[i]), float(batt_sp[i]), float(exp_sp[i]),
            battery, state, grid, prev_export, dt_h,
            conditions=_at(conditions, i, GridConditions()),
            ambient_c=_at(ambient_c, i, 15.0),
        )
        steps.append(step)
        state = step.battery.state
        prev_export = step.grid.accepted_kw
    return steps

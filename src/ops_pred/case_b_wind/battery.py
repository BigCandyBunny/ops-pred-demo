"""Discrete-time grid-scale battery — SoC dynamics with thermal + ageing.

A higher-fidelity model (per the Case B decision to model real dynamics from the
start), integrated one time step at a time:

* **Power + SoC limits** — a requested power (``>0`` charge, ``<0`` discharge) is
  clamped to the converter's charge/discharge power and to the usable SoC window
  ``[soc_min, soc_max]`` of the *current* (faded) capacity.
* **Efficiency** — charge and discharge each lose a fraction to heat, so a round trip
  returns less than it took in. The terminal-energy identity always holds:
  ``power_kw * dt == Δstored + loss``.
* **Thermal** — loss heats the cell; the cell relaxes toward ambient through a
  lumped cooling coefficient.
* **Ageing** — throughput fades the state of health toward end-of-life over
  ``cycle_life`` equivalent cycles, accelerated by temperature (Arrhenius-style
  doubling per +10 °C). Usable capacity scales with SoH.

Pure (math only), UI-agnostic, and labelled provenance "S" (derived/synthetic).
"""
import math
from dataclasses import dataclass

from .schema import Provenance

PROVENANCE = Provenance.SYNTHETIC


@dataclass(frozen=True)
class BatteryParams:
    capacity_kwh: float = 4_000.0       # nameplate energy
    max_charge_kw: float = 2_000.0
    max_discharge_kw: float = 2_000.0
    charge_efficiency: float = 0.96
    discharge_efficiency: float = 0.96
    soc_min: float = 0.10               # usable window (fraction of faded capacity)
    soc_max: float = 0.95
    # thermal (lumped): kWh of loss raise the cell by 1/thermal_mass °C; it sheds
    # cooling_coeff * ΔT (kW) to ambient.
    thermal_mass_kwh_per_c: float = 80.0
    cooling_coeff_kw_per_c: float = 8.0
    # ageing
    cycle_life: float = 5_000.0         # equivalent full cycles to end-of-life
    eol_fade: float = 0.20              # SoH lost at cycle_life (20 %)
    temp_ref_c: float = 25.0
    temp_accel_per_10c: float = 2.0     # ageing doubles per +10 °C above ref

    def __post_init__(self):
        if self.capacity_kwh <= 0:
            raise ValueError(f"capacity_kwh must be > 0, got {self.capacity_kwh}")
        if not 0.0 < self.charge_efficiency <= 1.0:
            raise ValueError(f"charge_efficiency must be in (0, 1], got {self.charge_efficiency}")
        if not 0.0 < self.discharge_efficiency <= 1.0:
            raise ValueError(f"discharge_efficiency must be in (0, 1], got {self.discharge_efficiency}")
        if self.max_charge_kw < 0 or self.max_discharge_kw < 0:
            raise ValueError("max charge/discharge power must be >= 0")
        if not 0.0 <= self.soc_min < self.soc_max <= 1.0:
            raise ValueError(f"need 0 <= soc_min < soc_max <= 1, got [{self.soc_min}, {self.soc_max}]")
        if self.thermal_mass_kwh_per_c <= 0:
            raise ValueError(f"thermal_mass_kwh_per_c must be > 0, got {self.thermal_mass_kwh_per_c}")
        if self.cooling_coeff_kw_per_c < 0:
            raise ValueError("cooling_coeff_kw_per_c must be >= 0")
        if self.cycle_life <= 0:
            raise ValueError(f"cycle_life must be > 0, got {self.cycle_life}")
        if not 0.0 <= self.eol_fade < 1.0:
            raise ValueError(f"eol_fade must be in [0, 1), got {self.eol_fade}")


@dataclass(frozen=True)
class BatteryState:
    stored_kwh: float
    temperature_c: float
    soh: float                 # state of health in (0, 1]; usable = capacity * soh
    throughput_kwh: float      # cumulative energy moved through storage
    provenance: Provenance = PROVENANCE


@dataclass(frozen=True)
class BatteryStep:
    state: BatteryState        # state *after* the step
    power_kw: float            # actual terminal power (>0 charge, <0 discharge)
    energy_to_storage_kwh: float  # signed Δ in stored energy (+in / -out)
    loss_kwh: float            # round-trip loss to heat this step
    clamped: bool              # request was limited by a power/SoC bound


class Battery:
    def __init__(self, params=None):
        self.params = params or BatteryParams()

    def initial_state(self, soc=0.5, temperature_c=15.0, soh=1.0):
        usable = self.params.capacity_kwh * soh
        return BatteryState(
            stored_kwh=soc * usable,
            temperature_c=temperature_c,
            soh=soh,
            throughput_kwh=0.0,
        )

    def soc(self, state):
        """Fraction of the current (faded) usable capacity that is charged."""
        usable = self.params.capacity_kwh * state.soh
        return state.stored_kwh / usable if usable > 0 else 0.0

    def step(self, state, request_kw, dt_h, ambient_c=15.0):
        if dt_h <= 0:
            raise ValueError(f"dt_h must be > 0, got {dt_h}")
        if not math.isfinite(request_kw):
            raise ValueError(f"request_kw must be finite, got {request_kw}")
        if not math.isfinite(ambient_c):
            raise ValueError(f"ambient_c must be finite, got {ambient_c}")
        p = self.params
        usable = p.capacity_kwh * state.soh
        hi, lo = p.soc_max * usable, p.soc_min * usable
        stored = state.stored_kwh

        req = max(-p.max_discharge_kw, min(p.max_charge_kw, request_kw))
        if req >= 0:  # ---- charge
            terminal = req * dt_h
            into = terminal * p.charge_efficiency
            headroom = max(0.0, hi - stored)
            if into > headroom:
                into = headroom
                terminal = into / p.charge_efficiency
            new_stored = stored + into
            loss = terminal - into
            power_kw = terminal / dt_h
            delta, through = into, into
        else:         # ---- discharge
            terminal = (-req) * dt_h                 # energy delivered to the bus
            drawn = terminal / p.discharge_efficiency
            available = max(0.0, stored - lo)
            if drawn > available:
                drawn = available
                terminal = drawn * p.discharge_efficiency
            new_stored = stored - drawn
            loss = drawn - terminal
            power_kw = -terminal / dt_h
            delta, through = -drawn, drawn

        # thermal: loss heats the cell; Newtonian cooling to ambient
        cooling = p.cooling_coeff_kw_per_c * (state.temperature_c - ambient_c) * dt_h
        new_temp = state.temperature_c + (loss - cooling) / p.thermal_mass_kwh_per_c

        # ageing: throughput-driven fade, temperature-accelerated
        temp_factor = p.temp_accel_per_10c ** ((new_temp - p.temp_ref_c) / 10.0)
        cycle_frac = through / p.capacity_kwh
        fade = (p.eol_fade / p.cycle_life) * cycle_frac * temp_factor
        new_soh = max(0.0, state.soh - fade)

        new_state = BatteryState(
            stored_kwh=new_stored,
            temperature_c=new_temp,
            soh=new_soh,
            throughput_kwh=state.throughput_kwh + through,
        )
        clamped = abs(power_kw - request_kw) > 1e-6
        return BatteryStep(new_state, power_kw, delta, loss, clamped)

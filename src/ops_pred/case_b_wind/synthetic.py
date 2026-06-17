"""Synthetic EDP-shaped wind SCADA + failure logbook fixture.

Generates multi-turbine 10-minute SCADA with a physical power curve and
load-driven thermals, plus a failure logbook. For each injected failure, the
component's degradation signal (see DEGRADATION_SIGNAL) ramps anomalously in the
days before the logged timestamp — the learnable pre-failure signature.

Returns *unlabelled* (scada, logbook); the horizon-labelling join lives in
data.py, so the same labelling logic serves real and synthetic data. Deterministic
per ``seed``. A development/demo stand-in for the EDP Open Data dataset.
"""
import numpy as np
import pandas as pd

from .schema import REQUIRED_COLUMNS, TIMESTAMP, TURBINE_COL, Component

# which signal carries each component's degradation fingerprint
DEGRADATION_SIGNAL = {
    Component.GEARBOX: "gearbox_bearing_temp",
    Component.GENERATOR: "generator_winding_temp",
    Component.GENERATOR_BEARING: "generator_bearing_temp",
    Component.TRANSFORMER: "transformer_temp",
    Component.HYDRAULIC_GROUP: "hydraulic_pressure",
}

_RATED_POWER = 2000.0  # kW
_CUT_IN, _RATED, _CUT_OUT = 3.0, 12.0, 25.0

# default farm failures (mirrors EDP: T07 had a generator-bearing failure)
_DEFAULT_FAILURES = (
    ("T07", Component.GENERATOR_BEARING, 20),
    ("T06", Component.GEARBOX, 24),
)


def _power_curve(ws):
    """Idealised turbine power curve [kW] as a function of wind speed [m/s]."""
    p = np.zeros_like(ws)
    ramp = (ws >= _CUT_IN) & (ws < _RATED)
    p[ramp] = _RATED_POWER * ((ws[ramp] - _CUT_IN) / (_RATED - _CUT_IN)) ** 3
    p[(ws >= _RATED) & (ws < _CUT_OUT)] = _RATED_POWER
    return p


def _turbine_scada(rng, n, freq_min, start, turbine_failures):
    """Build one turbine's signal block; turbine_failures: list of (Component, idx)."""
    minutes = np.arange(n) * freq_min
    hours = minutes / 60.0

    # wind: Weibull-ish around ~8 m/s with a slow diurnal component
    wind = 8.0 + 2.5 * np.sin(2 * np.pi * hours / 24.0) + rng.weibull(2.0, n) * 3.0
    wind = np.clip(wind + rng.normal(0, 0.6, n), 0.0, 30.0)
    power = np.clip(_power_curve(wind) + rng.normal(0, 20.0, n), 0.0, None)
    load = power / _RATED_POWER  # 0..1 thermal driver

    rotor_rpm = np.clip(6.0 + 10.0 * np.minimum(wind / _RATED, 1.0)
                        + rng.normal(0, 0.3, n), 0, None)
    pitch = np.where(wind > _RATED, (wind - _RATED) * 2.0, 0.0) + np.abs(rng.normal(0, 0.5, n))
    ambient = 10.0 + 6.0 * np.sin(2 * np.pi * hours / 24.0) + rng.normal(0, 0.8, n)

    def thermal(base_rise, noise):
        return ambient + base_rise * load + rng.normal(0, noise, n)

    signals = {
        "wind_speed": wind,
        "power": power,
        "rotor_rpm": rotor_rpm,
        "gearbox_oil_temp": thermal(45.0, 1.2),
        "gearbox_bearing_temp": thermal(40.0, 1.5),
        "generator_bearing_temp": thermal(38.0, 1.5),
        "generator_winding_temp": thermal(55.0, 2.0),
        "nacelle_temp": ambient + 5.0 + rng.normal(0, 1.0, n),
        "ambient_temp": ambient,
        "transformer_temp": thermal(30.0, 1.2),
        "hydraulic_pressure": 200.0 + rng.normal(0, 3.0, n),
        "pitch_angle": pitch,
    }

    # inject a pre-failure degradation ramp on each failing component's signal
    ramp_len = max(1, int(round(3 * 24 * 60 / freq_min)))  # ~3 days of samples
    for component, f_idx in turbine_failures:
        if f_idx >= n:
            continue  # failure falls outside the generated span -> not in this data
        sig = DEGRADATION_SIGNAL[component]
        lo = max(0, f_idx - ramp_len)
        ramp = np.linspace(0.0, 1.0, f_idx - lo)
        if component is Component.HYDRAULIC_GROUP:
            signals[sig][lo:f_idx] -= 60.0 * ramp   # pressure sags toward failure
        else:
            signals[sig][lo:f_idx] += 30.0 * ramp   # thermals run hot toward failure

    ts = pd.date_range(start=start, periods=n, freq=f"{freq_min}min")
    return ts, signals


def synthetic_farm(turbines=("T01", "T06", "T07"), days=30, freq_min=10, seed=0,
                   failures=None, start="2017-01-01"):
    """Generate (scada, logbook) for a synthetic wind farm.

    Args:
        turbines: turbine ids to generate.
        days/freq_min: span and sampling cadence (EDP is 10-minute).
        failures: list of (turbine_id, Component, day_offset); defaults to a
            farm-level set. day_offset indexes the failure timestamp within the span.
        seed: RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    n = int(round(days * 24 * 60 / freq_min))
    samples_per_day = int(round(24 * 60 / freq_min))

    failures = list(_DEFAULT_FAILURES if failures is None else failures)
    by_turbine = {}
    for tid, comp, day in failures:
        by_turbine.setdefault(tid, []).append((comp, int(day * samples_per_day)))

    scada_blocks, log_rows = [], []
    for tid in turbines:
        ts, signals = _turbine_scada(rng, n, freq_min, start, by_turbine.get(tid, []))
        block = pd.DataFrame({TIMESTAMP: ts, TURBINE_COL: tid, **signals})
        scada_blocks.append(block[list(REQUIRED_COLUMNS)])
        for comp, f_idx in by_turbine.get(tid, []):
            if f_idx >= n:
                continue  # failure outside the generated span -> not logged here
            log_rows.append({"turbine_id": tid, "component": int(comp),
                             TIMESTAMP: ts[f_idx]})

    scada = pd.concat(scada_blocks, ignore_index=True)
    logbook = pd.DataFrame(log_rows, columns=["turbine_id", "component", TIMESTAMP])
    return scada, logbook

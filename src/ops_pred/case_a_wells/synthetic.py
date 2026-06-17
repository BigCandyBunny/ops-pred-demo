"""Synthetic 3W-shaped data fixture — schema-conforming data for building & demoing.

Generates one labelled instance that walks through three regimes — NORMAL, the
faulty TRANSIENT (class+100), then the STEADY fault — across the 8 instrumented
sensors. Each sensor is a slow random walk around a realistic operating point with
measurement noise; in the transient+fault regimes a drift ramp and amplified
oscillation are injected so there is genuine, learnable signal (and measurable
input drift). Deterministic per ``seed``.

This is a development/demo fixture, NOT the real Petrobras data; the real loader
(data.py) is a drop-in swap that yields the same schema.
"""
import numpy as np
import pandas as pd

from .schema import LABEL_COL, REQUIRED_COLUMNS, SENSORS, TIMESTAMP, EventClass

# Per-sensor (operating point, random-walk step sd, measurement-noise sd).
_PROFILE = {
    "P-PDG": (1.50e7, 8.0e3, 4.0e4),
    "P-TPT": (1.10e7, 6.0e3, 3.0e4),
    "T-TPT": (110.0, 0.05, 0.4),
    "P-MON-CKP": (5.50e6, 4.0e3, 2.0e4),
    "T-JUS-CKP": (65.0, 0.04, 0.3),
    "P-JUS-CKGL": (4.00e6, 3.0e3, 1.5e4),
    "T-JUS-CKGL": (45.0, 0.03, 0.25),
    "QGL": (1.20e5, 80.0, 6.0e2),
}

# Fault fingerprint: (steady drift as fraction of operating point, oscillation
# amplitude as fraction of operating point). Slugging-style instability hits the
# pressures and gas-lift rate hardest; temperatures drift more gently.
_FAULT_DRIFT = {
    "P-PDG": (-0.04, 0.015),
    "P-TPT": (-0.05, 0.020),
    "T-TPT": (0.03, 0.004),
    "P-MON-CKP": (-0.10, 0.040),
    "T-JUS-CKP": (0.05, 0.006),
    "P-JUS-CKGL": (-0.08, 0.030),
    "T-JUS-CKGL": (0.04, 0.005),
    "QGL": (0.12, 0.060),
}


def _sensor_series(rng, n, fault_mask, operating, step_sd, noise_sd, drift_frac, osc_frac):
    """One sensor: random walk + noise, with drift + oscillation over the fault mask."""
    walk = np.cumsum(rng.normal(0.0, step_sd, size=n))
    noise = rng.normal(0.0, noise_sd, size=n)
    series = operating + walk + noise

    if fault_mask.any():
        idx = np.flatnonzero(fault_mask)
        # ramp 0 -> 1 across the fault region so the drift builds in gradually
        ramp = np.linspace(0.0, 1.0, idx.size)
        series[idx] += operating * drift_frac * ramp
        osc = operating * osc_frac * np.sin(np.linspace(0.0, 8.0 * np.pi, idx.size))
        series[idx] += osc
    return series


def synthetic_instance(
    n_normal=600,
    n_transient=120,
    n_fault=480,
    fault=EventClass.SEVERE_SLUGGING,
    seed=0,
    start="2024-01-01",
):
    """Generate a schema-conforming 3W instance: NORMAL -> TRANSIENT -> STEADY fault.

    Args:
        n_normal/n_transient/n_fault: row counts per regime.
        fault: the steady-state :class:`EventClass` to inject (must be faulty).
        seed: RNG seed for full reproducibility.
        start: timestamp of the first (1 Hz) sample.
    """
    fault = EventClass(int(fault))
    if not fault.is_faulty:
        raise ValueError("fault must be a faulty EventClass, not NORMAL")
    for name, value in (("n_normal", n_normal), ("n_transient", n_transient),
                        ("n_fault", n_fault)):
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")

    n = n_normal + n_transient + n_fault
    rng = np.random.default_rng(seed)

    # the fault fingerprint applies across both the transient and steady regimes
    fault_mask = np.zeros(n, dtype=bool)
    fault_mask[n_normal:] = True

    data = {TIMESTAMP: pd.date_range(start=start, periods=n, freq="s")}
    for sensor in SENSORS:
        operating, step_sd, noise_sd = _PROFILE[sensor]
        drift_frac, osc_frac = _FAULT_DRIFT[sensor]
        data[sensor] = _sensor_series(
            rng, n, fault_mask, operating, step_sd, noise_sd, drift_frac, osc_frac
        ).astype(float)

    labels = (
        [0] * n_normal
        + [int(fault) + 100] * n_transient
        + [int(fault)] * n_fault
    )
    data[LABEL_COL] = labels

    return pd.DataFrame(data)[list(REQUIRED_COLUMNS)]

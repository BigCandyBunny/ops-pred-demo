"""Windowed feature engineering for wind PdM — labelled SCADA -> model matrix.

Each output row summarises a lookback ``window`` of one turbine's SCADA stream by
five statistics per source signal — mean, std (population), min, max, and slope
(least-squares linear trend over the window). Slope is what surfaces the gradual
thermal drift / pressure sag that precedes a component failure.

Two domain signals are derived before windowing (:func:`add_derived`):

* ``power__curve_resid`` — active power minus the *empirical* power expected at that
  wind speed (a binned reference power curve). A degrading drivetrain underperforms,
  so this residual trends negative ahead of failure, independent of the wind.
* ``<thermal>__amb_delta`` — each thermal signal minus ambient temperature, so a
  bearing "running hot" is visible regardless of the weather.

Windows are built **per turbine** (a window never spans two turbines), aligned to
the window end, and labelled with the health state / fault component / RUL at that
end. EXCLUDED windows (machine down or recovering) are dropped. The frame keeps
``timestamp`` and ``turbine_id`` so splits can be done by turbine/time — never
shuffle windows across a failure (leakage).
"""
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .data import FAULT_COMPONENT_COL, HEALTH_STATE_COL, RUL_COL
from .schema import (
    SIGNALS,
    TIMESTAMP,
    TURBINE_COL,
    HealthState,
    validate_columns,
)

FEATURE_STATS = ("mean", "std", "min", "max", "slope")

# thermal signals whose absolute level depends on ambient; differenced for features
THERMAL_SIGNALS = (
    "gearbox_oil_temp",
    "gearbox_bearing_temp",
    "generator_bearing_temp",
    "generator_winding_temp",
    "nacelle_temp",
    "transformer_temp",
)

POWER_RESID = "power__curve_resid"
LABEL_COLUMNS = (HEALTH_STATE_COL, FAULT_COMPONENT_COL, RUL_COL)


def _amb_delta_name(signal):
    return f"{signal}__amb_delta"


def source_columns():
    """Ordered names of the raw + derived signals that get windowed."""
    return [
        *SIGNALS,
        POWER_RESID,
        *[_amb_delta_name(t) for t in THERMAL_SIGNALS],
    ]


def feature_names(stats=FEATURE_STATS):
    """All feature columns, source-major: ``<source>__<stat>``."""
    return [f"{src}__{stat}" for src in source_columns() for stat in stats]


# ------------------------------------------------------------- derived signals
def power_curve_residual(scada, n_bins=25):
    """Active power minus the empirical power expected at that wind speed.

    Builds a reference power curve by binning wind speed (over operational rows)
    and taking the median power per bin, then returns ``power - expected``. A
    turbine producing less than its peers at the same wind runs negative.
    """
    wind = scada["wind_speed"].to_numpy(dtype=float)
    power = scada["power"].to_numpy(dtype=float)
    finite = np.isfinite(wind) & np.isfinite(power)
    if finite.sum() < 2:
        return np.zeros(len(scada), dtype=float)

    lo, hi = np.nanmin(wind[finite]), np.nanmax(wind[finite])
    if hi <= lo:
        return power - np.nanmedian(power[finite])
    edges = np.linspace(lo, hi, n_bins + 1)
    # bin index in [0, n_bins-1]; clip so the max wind lands in the top bin
    idx = np.clip(np.digitize(wind, edges) - 1, 0, n_bins - 1)
    expected = np.full(len(scada), np.nan, dtype=float)
    for b in range(n_bins):
        in_bin = (idx == b) & finite
        if in_bin.any():
            expected[idx == b] = np.median(power[in_bin])
    # any row whose bin had no finite power falls back to the global median
    expected[~np.isfinite(expected)] = np.nanmedian(power[finite])
    return power - expected


def add_derived(scada):
    """Return a copy of ``scada`` with the power-curve residual + thermal deltas."""
    aug = scada.copy()
    aug[POWER_RESID] = power_curve_residual(scada)
    ambient = scada["ambient_temp"].to_numpy(dtype=float)
    for t in THERMAL_SIGNALS:
        aug[_amb_delta_name(t)] = scada[t].to_numpy(dtype=float) - ambient
    return aug


# ------------------------------------------------------------- windowed statistics
def _window_stats(values, window, stats):
    win = sliding_window_view(values, window)  # (n - window + 1, window)
    out = {}
    if "mean" in stats:
        out["mean"] = win.mean(axis=1)
    if "std" in stats:
        out["std"] = win.std(axis=1)
    if "min" in stats:
        out["min"] = win.min(axis=1)
    if "max" in stats:
        out["max"] = win.max(axis=1)
    if "slope" in stats:
        k = np.arange(window, dtype=float)
        centered = k - k.mean()
        out["slope"] = (win @ centered) / np.sum(centered ** 2)
    return out


def _features_one_turbine(df, window, stats):
    """Windowed feature rows for a single turbine's (time-ordered) frame."""
    n = len(df)
    if window > n:
        return None  # too short to window; skip this turbine
    end_idx = np.arange(window - 1, n)
    columns = {}
    for src in source_columns():
        src_stats = _window_stats(df[src].to_numpy(dtype=float), window, stats)
        for stat in stats:
            columns[f"{src}__{stat}"] = src_stats[stat]
    feat = pd.DataFrame(columns)
    feat.insert(0, TIMESTAMP, df[TIMESTAMP].to_numpy()[end_idx])
    feat.insert(1, TURBINE_COL, df[TURBINE_COL].to_numpy()[end_idx])
    for col in LABEL_COLUMNS:
        feat[col] = df[col].to_numpy()[end_idx]
    return feat


def make_features(scada, window=18, step=3, stats=FEATURE_STATS, dropna=True):
    """Roll a window over each turbine's labelled SCADA -> one feature row per end.

    Returns ``[timestamp, turbine_id, <feature columns>, health_state,
    fault_component, rul_hours]``. EXCLUDED windows (machine down) are dropped.
    """
    validate_columns(scada.columns)
    missing = [c for c in LABEL_COLUMNS if c not in scada.columns]
    if missing:
        raise ValueError(
            f"scada is not labelled (missing {missing}); run label_scada first"
        )
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    aug = add_derived(scada)
    blocks = []
    for _, grp in aug.groupby(TURBINE_COL, sort=True):
        grp = grp.sort_values(TIMESTAMP)
        block = _features_one_turbine(grp, window, stats)
        if block is not None:
            blocks.append(block)
    if not blocks:
        raise ValueError(f"window {window} exceeds every turbine's row count")

    feat = pd.concat(blocks, ignore_index=True)
    # drop windows ending in a down/recovering machine
    feat = feat[feat[HEALTH_STATE_COL] != HealthState.EXCLUDED.value]

    names = feature_names(stats)
    if dropna:
        dead = [c for c in names if feat[c].isna().all()]
        live = [c for c in names if c not in dead]
        if not live:
            raise ValueError("all feature columns are entirely NaN; no usable features")
        if dead:
            dead_sources = sorted({c.rsplit("__", 1)[0] for c in dead})
            warnings.warn(
                f"dead/absent signals (all-NaN features): {dead_sources}; "
                "their feature columns are left NaN",
                UserWarning, stacklevel=2,
            )
        feat = feat.dropna(subset=live)

    if step > 1:
        feat = feat.iloc[::step]
    return feat.reset_index(drop=True)


# --------------------------------------------------------------------------- targets
def split_xy(features, stats=FEATURE_STATS):
    """Split a feature frame into (X feature matrix, label frame)."""
    names = feature_names(stats)
    return features[names].copy(), features[list(LABEL_COLUMNS)].copy()


def classifier_target(features):
    """Binary target: 1 where the window is PRE_FAILURE, else 0."""
    return (features[HEALTH_STATE_COL] == HealthState.PRE_FAILURE.value).astype(int)


def component_target(features):
    """Failing-component code per row (NaN where no failure is upcoming)."""
    return features[FAULT_COMPONENT_COL].copy()


def rul_mask(features):
    """Boolean mask of rows with a known (finite) time-to-failure target."""
    return np.isfinite(features[RUL_COL].to_numpy(dtype=float))


def rul_target(features):
    """RUL regression target (hours-to-failure) for the given rows."""
    return features[RUL_COL].to_numpy(dtype=float)


# ----------------------------------------------------------------------------- splits
def split_by_turbine(features, test_turbines):
    """Split into (train, test) by turbine id — no turbine appears in both.

    Splitting by turbine (rather than shuffling windows) keeps a failure's
    pre-failure cluster on one side, so held-out metrics aren't leakage-inflated.
    """
    test_set = set(test_turbines)
    is_test = features[TURBINE_COL].isin(test_set)
    train = features[~is_test].reset_index(drop=True)
    test = features[is_test].reset_index(drop=True)
    return train, test

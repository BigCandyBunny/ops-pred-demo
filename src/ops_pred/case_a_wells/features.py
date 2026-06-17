"""Windowed rolling-statistics feature engineering — raw 3W stream -> model matrix.

Each output row summarises a lookback ``window`` of the sensor stream with five
statistics per sensor — mean, std (population, ddof=0), min, max, and slope (the
least-squares linear trend over the window). Slope is what surfaces the gradual
drift and growing oscillation that precede a 3W fault. Rows are aligned to the
window's end, and labelled with the state at that end, so a classifier learns
"this recent shape => this event".

Vectorised with sliding_window_view; consumes the schema and works directly on
synthetic (or real) 3W frames.
"""
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .schema import (
    LABEL_COL,
    SENSORS,
    TIMESTAMP,
    decode_label,
    validate_columns,
)

FEATURE_STATS = ("mean", "std", "min", "max", "slope")


def feature_names(sensors=SENSORS, stats=FEATURE_STATS):
    """Feature column names, sensor-major: ``<sensor>__<stat>``."""
    return [f"{sensor}__{stat}" for sensor in sensors for stat in stats]


def _window_stats(values, window, stats):
    """Per-window statistics for one sensor -> dict stat -> 1D array."""
    win = sliding_window_view(values, window)  # (n - window + 1, window)
    out = {}
    if "mean" in stats:
        out["mean"] = win.mean(axis=1)
    if "std" in stats:
        out["std"] = win.std(axis=1)  # population std (ddof=0)
    if "min" in stats:
        out["min"] = win.min(axis=1)
    if "max" in stats:
        out["max"] = win.max(axis=1)
    if "slope" in stats:
        k = np.arange(window, dtype=float)
        centered = k - k.mean()
        out["slope"] = (win @ centered) / np.sum(centered ** 2)
    return out


def make_features(df, window=30, step=1, sensors=SENSORS, stats=FEATURE_STATS, dropna=True):
    """Roll a window over ``df`` and emit one feature row per window end.

    Returns a DataFrame ``[timestamp, <feature columns>, class]`` where timestamp
    and class are taken from the last row of each window.
    """
    validate_columns(df.columns)
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    n = len(df)
    if window > n:
        raise ValueError(f"window {window} exceeds number of rows {n}")

    end_idx = np.arange(window - 1, n)  # original row index at each window end
    columns = {}
    for sensor in sensors:
        sensor_stats = _window_stats(df[sensor].to_numpy(dtype=float), window, stats)
        for stat in stats:
            columns[f"{sensor}__{stat}"] = sensor_stats[stat]

    feat = pd.DataFrame(columns)
    feat.insert(0, TIMESTAMP, df[TIMESTAMP].to_numpy()[end_idx])
    feat[LABEL_COL] = df[LABEL_COL].to_numpy()[end_idx]
    feat = feat[[TIMESTAMP, *feature_names(sensors, stats), LABEL_COL]]

    if step > 1:
        feat = feat.iloc[::step]
    if dropna:
        names = feature_names(sensors, stats)
        # A fully dead/absent sensor (all-NaN, as the loader fills it) must not
        # drop every row. Only require non-NaN on "live" columns; leave dead
        # columns NaN (XGBoost handles them) and surface them.
        dead = [c for c in names if feat[c].isna().all()]
        live = [c for c in names if c not in dead]
        if not live:
            raise ValueError("all sensors are entirely NaN; no usable features")
        if dead:
            dead_sensors = sorted({c.split("__")[0] for c in dead})
            warnings.warn(
                f"dead/absent sensors (all-NaN features): {dead_sensors}; "
                "their feature columns are left NaN",
                UserWarning, stacklevel=2,
            )
        feat = feat.dropna(subset=live)
    return feat.reset_index(drop=True)


def split_xy(features, sensors=SENSORS, stats=FEATURE_STATS):
    """Split a feature frame into (X feature matrix, y raw-label series)."""
    names = feature_names(sensors, stats)
    return features[names].copy(), features[LABEL_COL].copy()


def binary_target(labels):
    """Map raw 3W labels to 1 (any fault, incl. transient) / 0 (normal)."""
    values = [1 if decode_label(v).is_faulty else 0 for v in labels]
    index = labels.index if isinstance(labels, pd.Series) else None
    return pd.Series(values, index=index, dtype=int)

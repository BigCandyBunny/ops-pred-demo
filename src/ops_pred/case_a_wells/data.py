"""3W data loader with synthetic fallback — the real-data drop-in for Case A.

Loads real 3W parquet instances from ``data/raw`` and normalises each to our
schema (timestamp column, the 8 instrumented sensors, the integer ``class``
label), tolerating the realities the synthetic fixture doesn't have:

* a DatetimeIndex instead of a timestamp column,
* sensor columns that are absent on some wells (filled with NaN),
* NaN sensor readings and NaN (unlabelled) rows.

:func:`load_or_synthetic` returns real instances when ``data/raw`` is populated and
otherwise falls back to the synthetic generator, so the app and tests run with or
without the multi-GB download. The real 3W layout is ``<root>/<class>/<inst>.parquet``.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import (
    LABEL_COL,
    REQUIRED_COLUMNS,
    SENSORS,
    TIMESTAMP,
    EventClass,
    validate_columns,
)
from .synthetic import synthetic_instance

DATA_ROOT = Path("data/raw")

# default fault classes generated when no real data is present
_DEFAULT_SYNTH_FAULTS = (
    EventClass.SEVERE_SLUGGING,
    EventClass.FLOW_INSTABILITY,
    EventClass.HYDRATE_PRODUCTION_LINE,
)


def find_instances(root=DATA_ROOT):
    """All parquet instances under ``root`` (recursive), sorted; [] if absent."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(root.rglob("*.parquet"))


def is_real_data_available(root=DATA_ROOT):
    return len(find_instances(root)) > 0


def data_source(root=DATA_ROOT):
    return "real" if is_real_data_available(root) else "synthetic"


def _normalize_timestamp(df):
    """Ensure a TIMESTAMP column exists (promote a datetime index if needed)."""
    if TIMESTAMP in df.columns:
        return df
    idx_name = df.index.name
    if idx_name == TIMESTAMP or isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        if TIMESTAMP not in df.columns:
            # the promoted index column keeps its (possibly None) name
            promoted = idx_name if idx_name is not None else "index"
            df = df.rename(columns={promoted: TIMESTAMP})
        return df
    raise ValueError("no timestamp column or datetime index found")


def _normalize_label(df, label_column):
    if label_column != LABEL_COL and label_column in df.columns:
        df = df.rename(columns={label_column: LABEL_COL})
    if LABEL_COL not in df.columns:
        raise ValueError(f"label column {label_column!r} not found")
    return df


def load_instance(path, label_column=LABEL_COL, dropna_labels=True, validate=True):
    """Load one parquet instance and normalise it to the schema."""
    raw = pd.read_parquet(path)
    # Promote a meaningful index (datetime timestamp, or a named label index) to a
    # column so timestamp/label normalisation can find it; leave a default
    # RangeIndex alone.
    if raw.index.name is not None or isinstance(raw.index, pd.DatetimeIndex):
        raw = raw.reset_index()
    raw = _normalize_timestamp(raw)
    raw = _normalize_label(raw, label_column)

    out = pd.DataFrame({TIMESTAMP: raw[TIMESTAMP].to_numpy()})
    for sensor in SENSORS:
        out[sensor] = (raw[sensor].to_numpy(dtype=float)
                       if sensor in raw.columns else np.nan)
    out[LABEL_COL] = raw[LABEL_COL].to_numpy()
    out = out[list(REQUIRED_COLUMNS)]

    if dropna_labels:
        out = out[out[LABEL_COL].notna()].reset_index(drop=True)
    if out[LABEL_COL].notna().all():
        out[LABEL_COL] = out[LABEL_COL].astype(int)

    if validate:
        validate_columns(out.columns)
    return out


def load_instances(root=DATA_ROOT, classes=None, limit=None, **kwargs):
    """Load many instances, optionally filtered by class folder and capped."""
    paths = find_instances(root)
    if classes is not None:
        wanted = {str(int(c)) for c in classes}
        paths = [p for p in paths if p.parent.name in wanted]
    if limit is not None:
        paths = paths[:limit]
    return [load_instance(p, **kwargs) for p in paths]


def load_or_synthetic(root=DATA_ROOT, faults=None, seed=0, classes=None,
                      limit=None, **synth_kwargs):
    """Real instances if present under ``root``, else synthetic fallback frames."""
    if is_real_data_available(root):
        return load_instances(root, classes=classes, limit=limit)
    faults = faults or _DEFAULT_SYNTH_FAULTS
    return [
        synthetic_instance(fault=f, seed=seed + i, **synth_kwargs)
        for i, f in enumerate(faults)
    ]

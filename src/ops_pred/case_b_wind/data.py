"""EDP wind SCADA loader: failure-logbook join, horizon labelling, op-state filter.

The case-defining transform is :func:`label_scada`: it turns a logbook of failure
*start* timestamps into per-window supervised labels. For each (turbine, timestamp):

* if the row lies within ``recovery_hours`` *after* a logged failure → **EXCLUDED**
  (the machine is down/recovering — drop from training);
* else, find the next upcoming failure for that turbine, compute time-to-failure,
  and apply :func:`~ops_pred.case_b_wind.schema.label_from_ttf` →
  **PRE_FAILURE** within the horizon / **HEALTHY** otherwise, carrying ``rul_hours``.

:func:`load_or_synthetic` returns real (scada, logbook) when canonical parquet is
present under ``root`` (``scada*.parquet`` + ``logbook*.parquet``) and otherwise
falls back to the synthetic farm. Real EDP CSVs should be converted to this
canonical-column parquet form at ingestion (column aliasing is an integration step).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import (
    REQUIRED_COLUMNS,
    TIMESTAMP,
    TURBINE_COL,
    Component,
    HealthState,
    label_from_ttf,
    missing_columns,
    DEFAULT_HORIZON_HOURS,
)
from .synthetic import synthetic_farm

DATA_ROOT_WIND = Path("data/raw_wind")
DEFAULT_RECOVERY_HOURS = 24.0

HEALTH_STATE_COL = "health_state"
FAULT_COMPONENT_COL = "fault_component"
RUL_COL = "rul_hours"


# ------------------------------------------------------------------ discovery
def find_scada(root=DATA_ROOT_WIND):
    """Canonical SCADA parquet files under ``root`` (``scada*.parquet``); [] if none."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(root.glob("scada*.parquet"))


def _find_logbook(root):
    root = Path(root)
    matches = sorted(root.glob("logbook*.parquet")) if root.exists() else []
    return matches[0] if matches else None


def is_real_data_available(root=DATA_ROOT_WIND):
    return len(find_scada(root)) > 0


def data_source(root=DATA_ROOT_WIND):
    return "real" if is_real_data_available(root) else "synthetic"


# ------------------------------------------------------------- operational filter
def operational_mask(scada, min_power=10.0):
    """True where the turbine is producing (power above a small threshold)."""
    return scada["power"] > min_power


def filter_operational(scada, min_power=10.0):
    """Keep only producing rows (PdM is trained on operational data, not idle)."""
    return scada[operational_mask(scada, min_power)].reset_index(drop=True)


# ------------------------------------------------------------- horizon labelling
def label_scada(scada, logbook, horizon_hours=DEFAULT_HORIZON_HOURS,
                recovery_hours=DEFAULT_RECOVERY_HOURS):
    """Attach health_state / fault_component / rul_hours columns via the logbook join."""
    scada = scada.sort_values([TURBINE_COL, TIMESTAMP]).reset_index(drop=True)

    fails = {}
    for _, r in logbook.iterrows():
        fails.setdefault(r["turbine_id"], []).append(
            (pd.Timestamp(r[TIMESTAMP]), Component(int(r["component"])))
        )
    for tid in fails:
        fails[tid].sort(key=lambda x: x[0])

    recovery = pd.Timedelta(hours=recovery_hours)
    states, comps, ruls = [], [], []
    for tid, ts in zip(scada[TURBINE_COL], scada[TIMESTAMP]):
        ts = pd.Timestamp(ts)
        flist = fails.get(tid, [])

        # post-failure recovery window -> EXCLUDED
        in_recovery = next(
            ((f_ts, comp) for f_ts, comp in flist if f_ts <= ts < f_ts + recovery),
            None,
        )
        if in_recovery is not None:
            states.append(HealthState.EXCLUDED.value)
            comps.append(int(in_recovery[1]))
            ruls.append(np.nan)
            continue

        upcoming = [(f_ts, comp) for f_ts, comp in flist if f_ts > ts]
        if upcoming:
            f_ts, comp = min(upcoming, key=lambda x: x[0])
            ttf = (f_ts - ts).total_seconds() / 3600.0
            lab = label_from_ttf(ttf, comp, horizon_hours)
        else:
            lab = label_from_ttf(None, None, horizon_hours)
        states.append(lab.state.value)
        comps.append(int(lab.component) if lab.component is not None else np.nan)
        ruls.append(lab.rul_hours if lab.rul_hours is not None else np.nan)

    scada[HEALTH_STATE_COL] = states
    scada[FAULT_COMPONENT_COL] = comps
    scada[RUL_COL] = ruls
    return scada


# ------------------------------------------------------------------ loading
def load_real(root=DATA_ROOT_WIND):
    """Load canonical (scada, logbook) parquet from ``root``."""
    scada_files = find_scada(root)
    scada = pd.concat([pd.read_parquet(f) for f in scada_files], ignore_index=True)
    missing = missing_columns(scada.columns)
    if missing:
        raise ValueError(
            f"real SCADA parquet is missing canonical columns {list(missing)}; "
            "alias the EDP raw column names to the canonical schema "
            "(timestamp, turbine_id, wind_speed, power, …) before loading. "
            "See ops_pred.case_b_wind.schema.REQUIRED_COLUMNS."
        )
    scada = scada[list(REQUIRED_COLUMNS)]
    log_path = _find_logbook(root)
    logbook = (pd.read_parquet(log_path) if log_path is not None
               else pd.DataFrame(columns=["turbine_id", "component", TIMESTAMP]))
    return scada, logbook


def load_or_synthetic(root=DATA_ROOT_WIND, **synth_kwargs):
    """Real (scada, logbook) if present under ``root``, else the synthetic farm."""
    if is_real_data_available(root):
        return load_real(root)
    return synthetic_farm(**synth_kwargs)

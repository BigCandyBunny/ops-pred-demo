"""EDP wind SCADA schema — vocabulary for Case B (offshore-wind PdM + system).

Encodes a curated SCADA signal set, the failure-logbook component taxonomy, an R/S
provenance flag (real vs. derived/synthetic, per the workshop brief), and the
horizon-labelling semantics used to turn a logbook of failure timestamps into
per-window supervised labels:

* **PRE_FAILURE(component)** — the window falls within ``horizon_hours`` *before* a
  logged failure of that component (the positive class for the PdM classifier).
* **EXCLUDED** — during/after a failure (ttf <= 0), until repair; dropped from training.
* **HEALTHY** — otherwise. ``rul_hours`` carries the time-to-failure regression target
  (retained even when HEALTHY-but-far, so the RUL regressor has a censored-far target).

Kept pure and dependency-light (no numpy/pandas). The real EDP column names are long
and edition-specific; the data loader maps them onto these canonical names.

Refs: EDP Open Data (edp.com/en/innovation/data); OpenWindSCADA.
"""
from dataclasses import dataclass
from enum import Enum, IntEnum

TIMESTAMP = "timestamp"
TURBINE_COL = "turbine_id"

# curated 10-minute SCADA signals (canonical names; units in comments)
SIGNALS = (
    "wind_speed",               # m/s
    "power",                    # kW (active power)
    "rotor_rpm",                # rpm
    "gearbox_oil_temp",         # degC
    "gearbox_bearing_temp",     # degC
    "generator_bearing_temp",   # degC
    "generator_winding_temp",   # degC
    "nacelle_temp",             # degC
    "ambient_temp",             # degC
    "transformer_temp",         # degC
    "hydraulic_pressure",       # bar
    "pitch_angle",              # deg
)

REQUIRED_COLUMNS = (TIMESTAMP, TURBINE_COL, *SIGNALS)

DEFAULT_HORIZON_HOURS = 48.0


class Component(IntEnum):
    GEARBOX = 0
    GENERATOR = 1
    GENERATOR_BEARING = 2
    TRANSFORMER = 3
    HYDRAULIC_GROUP = 4


class HealthState(Enum):
    HEALTHY = "healthy"
    PRE_FAILURE = "pre_failure"
    EXCLUDED = "excluded"


class Provenance(Enum):
    REAL = "R"
    SYNTHETIC = "S"


@dataclass(frozen=True)
class Label:
    state: HealthState
    component: Component | None
    rul_hours: float | None  # time-to-failure target; None when no failure is upcoming

    @property
    def is_pre_failure(self):
        return self.state is HealthState.PRE_FAILURE


def label_from_ttf(ttf_hours, component, horizon_hours=DEFAULT_HORIZON_HOURS):
    """Map a time-to-failure (hours until the component's next logged failure) to a Label.

    ``ttf_hours`` is None when no failure is upcoming. The component is retained
    whenever a failure is known to be coming, so the RUL target survives even when
    the window is still HEALTHY (beyond the horizon).
    """
    if horizon_hours <= 0:
        raise ValueError(f"horizon_hours must be > 0, got {horizon_hours}")
    if ttf_hours is None:
        return Label(HealthState.HEALTHY, None, None)
    if ttf_hours <= 0:
        return Label(HealthState.EXCLUDED, component, float(ttf_hours))
    if ttf_hours <= horizon_hours:
        return Label(HealthState.PRE_FAILURE, component, float(ttf_hours))
    return Label(HealthState.HEALTHY, component, float(ttf_hours))


def missing_columns(columns):
    """Required columns absent from ``columns`` (order of REQUIRED_COLUMNS)."""
    present = set(columns)
    return tuple(c for c in REQUIRED_COLUMNS if c not in present)


def validate_columns(columns):
    """Raise ValueError if any required column is missing (extras allowed)."""
    missing = missing_columns(columns)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")

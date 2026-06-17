"""3W dataset schema — the typed vocabulary for Case A (O&G predictive failure).

Encodes the 3W instrumented variables, the 0-9 event taxonomy, and the dataset's
transient-labelling convention: a *transient* observation of steady-state class X
is labelled ``X + 100`` (e.g. 3 -> 103). Not every class has transients, and there
is no transient of NORMAL, so ``100`` is not a valid label.

Everything downstream (features, model, agent, figures) speaks this schema, so it
is kept pure and dependency-light — no numpy/pandas import here.

Sensor set: the classic 8 instrumented variables used by the 3W ML baselines.
3W 2.0 expands to 27 variables and adds class 9; reconcile with the real parquet
at the data-loader stage. Refs: petrobras/3W; 3W Dataset 2.0.0 (arXiv:2507.01048).
"""
from dataclasses import dataclass
from enum import IntEnum

TIMESTAMP = "timestamp"
LABEL_COL = "class"

SENSORS = (
    "P-PDG",        # pressure at the permanent downhole gauge [Pa]
    "P-TPT",        # pressure at the temperature/pressure transducer [Pa]
    "T-TPT",        # temperature at the TPT [degC]
    "P-MON-CKP",    # upstream pressure of the production choke (PCK) [Pa]
    "T-JUS-CKP",    # downstream temperature of the production choke [degC]
    "P-JUS-CKGL",   # downstream pressure of the gas-lift choke [Pa]
    "T-JUS-CKGL",   # downstream temperature of the gas-lift choke [degC]
    "QGL",          # gas-lift flow rate [m3/s]
)

REQUIRED_COLUMNS = (TIMESTAMP, *SENSORS, LABEL_COL)

TRANSIENT_OFFSET = 100


class EventClass(IntEnum):
    NORMAL = 0
    ABRUPT_BSW_INCREASE = 1
    SPURIOUS_DHSV_CLOSURE = 2
    SEVERE_SLUGGING = 3
    FLOW_INSTABILITY = 4
    RAPID_PRODUCTIVITY_LOSS = 5
    QUICK_PCK_RESTRICTION = 6
    PCK_SCALING = 7
    HYDRATE_PRODUCTION_LINE = 8
    HYDRATE_SERVICE_LINE = 9

    @property
    def is_faulty(self):
        return self is not EventClass.NORMAL


@dataclass(frozen=True)
class Label:
    event_class: EventClass
    transient: bool

    @property
    def is_faulty(self):
        return self.event_class.is_faulty

    @property
    def raw(self):
        """The original integer label (class, or class+100 if transient)."""
        return int(self.event_class) + (TRANSIENT_OFFSET if self.transient else 0)


def decode_label(raw):
    """Decode a raw 3W label into an :class:`Label` (event class + transient flag)."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"label is not an integer: {raw!r}")

    if value == 0:
        return Label(EventClass.NORMAL, False)

    transient = value >= TRANSIENT_OFFSET
    base = value - TRANSIENT_OFFSET if transient else value
    # transient NORMAL (base 0, i.e. raw 100) is not a defined 3W label
    if base == 0 or base not in EventClass._value2member_map_:
        raise ValueError(f"unknown 3W label: {raw!r}")
    return Label(EventClass(base), transient)


def is_valid_raw_label(raw):
    """True iff ``raw`` decodes to a defined 3W label."""
    try:
        decode_label(raw)
        return True
    except ValueError:
        return False


def missing_columns(columns):
    """Required columns absent from ``columns`` (order of REQUIRED_COLUMNS)."""
    present = set(columns)
    return tuple(c for c in REQUIRED_COLUMNS if c not in present)


def validate_columns(columns):
    """Raise ValueError if any required column is missing (extras allowed)."""
    missing = missing_columns(columns)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")

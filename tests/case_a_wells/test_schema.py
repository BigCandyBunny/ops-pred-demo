"""3W dataset schema — the typed vocabulary for Case A (O&G predictive failure).

Encodes the 3W instrumented variables, the 0-9 event taxonomy, and the dataset's
transient-labelling convention (a transient observation of class X is labelled
X + 100). Everything downstream (features, model, agent, figures) speaks this
schema, so it is pure and dependency-light.

Refs: petrobras/3W; 3W Dataset 2.0.0 (arXiv:2507.01048).
"""
import pytest

from ops_pred.case_a_wells.schema import (
    LABEL_COL,
    REQUIRED_COLUMNS,
    SENSORS,
    TIMESTAMP,
    TRANSIENT_OFFSET,
    EventClass,
    Label,
    decode_label,
    is_valid_raw_label,
    missing_columns,
    validate_columns,
)


# ---------------------------------------------------------------- constants
def test_required_columns_are_timestamp_sensors_then_label():
    assert REQUIRED_COLUMNS[0] == TIMESTAMP
    assert REQUIRED_COLUMNS[-1] == LABEL_COL
    assert REQUIRED_COLUMNS[1:-1] == SENSORS
    assert "P-PDG" in SENSORS and "QGL" in SENSORS
    assert len(set(SENSORS)) == len(SENSORS)  # no dupes


def test_transient_offset_is_one_hundred():
    assert TRANSIENT_OFFSET == 100


# ------------------------------------------------------------- EventClass
def test_normal_is_not_faulty_others_are():
    assert EventClass.NORMAL.is_faulty is False
    assert EventClass.SEVERE_SLUGGING.is_faulty is True
    assert EventClass.HYDRATE_SERVICE_LINE.is_faulty is True


def test_event_class_covers_zero_through_nine():
    assert [int(e) for e in EventClass] == list(range(10))


# --------------------------------------------------------------- decode_label
def test_decode_normal():
    lab = decode_label(0)
    assert lab.event_class is EventClass.NORMAL
    assert lab.transient is False
    assert lab.is_faulty is False


def test_decode_steady_state_fault():
    lab = decode_label(3)
    assert lab.event_class is EventClass.SEVERE_SLUGGING
    assert lab.transient is False
    assert lab.is_faulty is True


def test_decode_transient_fault():
    lab = decode_label(103)
    assert lab.event_class is EventClass.SEVERE_SLUGGING
    assert lab.transient is True
    assert lab.is_faulty is True


def test_label_raw_round_trips():
    assert decode_label(106).raw == 106
    assert decode_label(6).raw == 6
    assert decode_label(0).raw == 0


def test_decode_rejects_unknown_class():
    with pytest.raises(ValueError):
        decode_label(42)


def test_decode_rejects_transient_normal():
    # there is no transient of NORMAL (label 100 is not defined)
    with pytest.raises(ValueError):
        decode_label(100)


def test_decode_rejects_nan():
    with pytest.raises(ValueError):
        decode_label(float("nan"))


# ----------------------------------------------------------- raw validation
def test_is_valid_raw_label():
    assert is_valid_raw_label(0) is True
    assert is_valid_raw_label(9) is True
    assert is_valid_raw_label(109) is True
    assert is_valid_raw_label(100) is False  # transient normal
    assert is_valid_raw_label(42) is False
    assert is_valid_raw_label("x") is False


# ------------------------------------------------------------ column checks
def test_missing_columns_detects_absent_required():
    cols = [TIMESTAMP, "P-PDG", LABEL_COL]  # missing most sensors
    missing = missing_columns(cols)
    assert "QGL" in missing
    assert TIMESTAMP not in missing


def test_missing_columns_empty_when_complete():
    assert missing_columns(REQUIRED_COLUMNS) == ()


def test_validate_columns_raises_on_missing():
    with pytest.raises(ValueError):
        validate_columns([TIMESTAMP, LABEL_COL])


def test_validate_columns_passes_when_complete():
    # extra columns are allowed, only the required set must be present
    validate_columns([*REQUIRED_COLUMNS, "extra_sensor"])

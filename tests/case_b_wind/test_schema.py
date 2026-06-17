"""EDP wind SCADA schema — vocabulary for Case B (offshore-wind PdM + system).

Encodes the curated SCADA signal set, the failure-logbook component taxonomy, the
R/S provenance flag, and the horizon-labelling semantics: a window is PRE_FAILURE
of a component if it falls within `horizon_hours` before that component's logged
failure; EXCLUDED during/after failure; HEALTHY otherwise. rul_hours carries the
time-to-failure target for the RUL regressor. Pure and dependency-light.

Refs: EDP Open Data (edp.com/en/innovation/data); OpenWindSCADA.
"""
import pytest

from ops_pred.case_b_wind.schema import (
    DEFAULT_HORIZON_HOURS,
    REQUIRED_COLUMNS,
    SIGNALS,
    TIMESTAMP,
    TURBINE_COL,
    Component,
    HealthState,
    Label,
    Provenance,
    label_from_ttf,
    missing_columns,
    validate_columns,
)


# ----------------------------------------------------------------- constants
def test_required_columns_are_timestamp_turbine_then_signals():
    assert REQUIRED_COLUMNS[0] == TIMESTAMP
    assert REQUIRED_COLUMNS[1] == TURBINE_COL
    assert REQUIRED_COLUMNS[2:] == SIGNALS
    assert len(set(SIGNALS)) == len(SIGNALS)
    # the thermal signals that carry the degradation signature must be present
    for s in ("gearbox_bearing_temp", "generator_bearing_temp", "transformer_temp",
              "ambient_temp", "power", "wind_speed"):
        assert s in SIGNALS


def test_components_cover_the_logbook_taxonomy():
    names = {c.name for c in Component}
    assert names == {"GEARBOX", "GENERATOR", "GENERATOR_BEARING",
                     "TRANSFORMER", "HYDRAULIC_GROUP"}


def test_provenance_uses_r_s_codes():
    assert Provenance.REAL.value == "R"
    assert Provenance.SYNTHETIC.value == "S"


# ------------------------------------------------------------- horizon labelling
def test_no_upcoming_failure_is_healthy():
    lab = label_from_ttf(None, None)
    assert lab.state is HealthState.HEALTHY
    assert lab.component is None
    assert lab.rul_hours is None
    assert lab.is_pre_failure is False


def test_within_horizon_is_pre_failure_and_carries_rul_and_component():
    lab = label_from_ttf(10.0, Component.GEARBOX, horizon_hours=48.0)
    assert lab.state is HealthState.PRE_FAILURE
    assert lab.is_pre_failure is True
    assert lab.component is Component.GEARBOX
    assert lab.rul_hours == pytest.approx(10.0)


def test_beyond_horizon_is_healthy_but_keeps_rul_for_regression():
    lab = label_from_ttf(100.0, Component.GENERATOR, horizon_hours=48.0)
    assert lab.state is HealthState.HEALTHY
    assert lab.is_pre_failure is False
    # component + rul retained: the RUL regressor still has a (censored-far) target
    assert lab.component is Component.GENERATOR
    assert lab.rul_hours == pytest.approx(100.0)


def test_during_or_after_failure_is_excluded():
    assert label_from_ttf(0.0, Component.TRANSFORMER).state is HealthState.EXCLUDED
    assert label_from_ttf(-5.0, Component.TRANSFORMER).state is HealthState.EXCLUDED


def test_horizon_boundary_is_inclusive_pre_failure():
    lab = label_from_ttf(48.0, Component.HYDRAULIC_GROUP, horizon_hours=48.0)
    assert lab.state is HealthState.PRE_FAILURE


def test_non_positive_horizon_rejected():
    with pytest.raises(ValueError):
        label_from_ttf(10.0, Component.GEARBOX, horizon_hours=0.0)


def test_default_horizon_is_two_days():
    assert DEFAULT_HORIZON_HOURS == 48.0


# ------------------------------------------------------------ column checks
def test_missing_columns_detects_absent_required():
    cols = [TIMESTAMP, TURBINE_COL, "power"]  # most signals absent
    missing = missing_columns(cols)
    assert "gearbox_bearing_temp" in missing
    assert TIMESTAMP not in missing


def test_validate_columns_raises_on_missing():
    with pytest.raises(ValueError):
        validate_columns([TIMESTAMP, TURBINE_COL])


def test_validate_columns_passes_when_complete_with_extras():
    validate_columns([*REQUIRED_COLUMNS, "Grd_Prod_Pwr_Avg"])  # extras allowed

"""Governance conformance mapping — which regulation each trust mechanism satisfies.

Each mechanism in the trust layer (autonomy ladder, audit trail, uncertainty,
drift, explainability) is mapped to the specific EU AI Act / NIS2 / IEC 62443
clauses it helps satisfy. `assess` takes the set of mechanisms actually wired
into an app and reports covered vs. uncovered requirements — the workshop's
governance panel and a gap check in one.
"""
import pytest

from ops_pred.trust.governance import (
    ComplianceReport,
    ControlMapping,
    Framework,
    MAPPINGS,
    REQUIREMENTS,
    Requirement,
    all_mechanisms,
    assess,
    mechanisms_for,
    requirements_for,
)


# ----------------------------------------------------------- registry integrity
def test_registry_is_populated_with_unique_ids():
    assert len(REQUIREMENTS) > 0
    assert len(MAPPINGS) > 0
    ids = list(REQUIREMENTS.keys())
    assert len(ids) == len(set(ids))
    assert all(isinstance(r, Requirement) for r in REQUIREMENTS.values())


def test_every_mapping_references_a_known_requirement():
    for m in MAPPINGS:
        assert isinstance(m, ControlMapping)
        for rid in m.requirement_ids:
            assert rid in REQUIREMENTS, f"{m.mechanism} -> unknown requirement {rid}"


def test_all_three_frameworks_are_represented():
    frameworks = {r.framework for r in REQUIREMENTS.values()}
    assert frameworks == set(Framework)


def test_every_requirement_is_mapped_by_some_mechanism():
    # No orphan clauses: each requirement in the registry is satisfied by >=1 mechanism.
    mapped = {rid for m in MAPPINGS for rid in m.requirement_ids}
    assert set(REQUIREMENTS) == mapped


# ------------------------------------------------------------------- lookups
def test_autonomy_maps_to_human_oversight():
    reqs = requirements_for("autonomy")
    clauses = {r.id for r in reqs}
    assert "EU_AI_ACT.ART_14" in clauses  # human oversight


def test_audit_maps_to_record_keeping_across_frameworks():
    reqs = requirements_for("audit")
    frameworks = {r.framework for r in reqs}
    ids = {r.id for r in reqs}
    assert "EU_AI_ACT.ART_12" in ids  # record-keeping / logging
    # audit evidence spans regulation + sector security standards
    assert Framework.NIS2 in frameworks
    assert Framework.IEC_62443 in frameworks


def test_drift_maps_to_post_market_monitoring():
    ids = {r.id for r in requirements_for("drift")}
    assert "EU_AI_ACT.ART_72" in ids  # post-market monitoring


def test_reverse_lookup_finds_mechanisms_for_a_requirement():
    mechs = mechanisms_for("EU_AI_ACT.ART_14")
    assert "autonomy" in mechs


def test_unknown_mechanism_has_no_requirements():
    assert requirements_for("does_not_exist") == []


# ------------------------------------------------------------- coverage report
def test_full_coverage_when_all_mechanisms_implemented():
    report = assess(all_mechanisms())
    assert isinstance(report, ComplianceReport)
    assert report.uncovered == ()
    assert report.coverage_ratio == pytest.approx(1.0)


def test_partial_coverage_flags_gaps():
    report = assess(["autonomy"])
    covered_ids = {r.id for r in report.covered}
    uncovered_ids = {r.id for r in report.uncovered}
    assert "EU_AI_ACT.ART_14" in covered_ids
    assert len(uncovered_ids) > 0
    assert 0.0 < report.coverage_ratio < 1.0


def test_empty_implementation_covers_nothing():
    report = assess([])
    assert report.covered == ()
    assert report.coverage_ratio == pytest.approx(0.0)
    assert len(report.uncovered) == len(REQUIREMENTS)


def test_by_framework_breakdown_sums_to_totals():
    report = assess(all_mechanisms())
    # each framework reports (covered, total); fully implemented -> covered == total
    for fw, (covered, total) in report.by_framework.items():
        assert isinstance(fw, Framework)
        assert covered == total
        assert total > 0


# ----------------------------------------------- Case B extension (wind + grid)
def test_wind_and_grid_frameworks_are_in_the_registry():
    fws = {r.framework for r in REQUIREMENTS.values()}
    assert Framework.IEC_61400 in fws
    assert Framework.GRID_CODE in fws


def test_prognostics_maps_to_wind_condition_monitoring():
    ids = {r.id for r in requirements_for("prognostics")}
    assert "IEC_61400.CMS" in ids        # condition monitoring
    assert "IEC_61400.PROTECT" in ids    # protective lead time


def test_ems_maps_to_grid_code_export_limits():
    ids = {r.id for r in requirements_for("ems")}
    assert {"GRID_CODE.LFSM_O", "GRID_CODE.RAMP", "GRID_CODE.VOLTAGE",
            "GRID_CODE.AVAILABILITY"}.issubset(ids)


def test_frameworks_scope_excludes_out_of_scope_regimes():
    # An app scoped to AI/security regimes ignores the wind/grid clauses entirely.
    ai_security = (Framework.EU_AI_ACT, Framework.NIS2, Framework.IEC_62443)
    scoped = assess(["autonomy", "audit", "uncertainty", "drift", "explain"],
                    frameworks=ai_security)
    assert scoped.coverage_ratio == pytest.approx(1.0)
    assert all(r.framework in ai_security for r in scoped.covered)
    assert set(scoped.by_framework) == set(ai_security)


def test_default_scope_includes_wind_and_grid_so_ai_mechs_are_partial():
    # Without scoping, the same AI/security mechanisms leave wind/grid uncovered.
    report = assess(["autonomy", "audit", "uncertainty", "drift", "explain"])
    assert report.coverage_ratio < 1.0
    uncovered_fw = {r.framework for r in report.uncovered}
    assert Framework.IEC_61400 in uncovered_fw or Framework.GRID_CODE in uncovered_fw


def test_full_coverage_requires_case_b_mechanisms():
    full = assess(all_mechanisms())
    assert full.coverage_ratio == pytest.approx(1.0)  # incl. wind + grid

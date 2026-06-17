"""Governance conformance mapping — which regulation each trust mechanism satisfies.

Maps every trust-layer mechanism to the specific clauses it helps satisfy across
three regimes relevant to operational AI in EU critical infrastructure:

* **EU AI Act** (Reg. (EU) 2024/1689) — high-risk-system obligations.
* **NIS2** (Dir. (EU) 2022/2555) — cybersecurity risk-management & incident duties.
* **IEC 62443-3-3** — industrial automation & control system security requirements.

``assess`` takes the mechanisms actually wired into an app and reports covered vs.
uncovered requirements — the workshop governance panel and a compliance gap check
in one. Clause numbers are the standard article / system-requirement references;
treat them as a defensible starting map, not formal legal advice.
"""
from dataclasses import dataclass, field
from enum import Enum


class Framework(Enum):
    EU_AI_ACT = "EU AI Act (Reg. 2024/1689)"
    NIS2 = "NIS2 (Dir. 2022/2555)"
    IEC_62443 = "IEC 62443-3-3"
    IEC_61400 = "IEC 61400 (wind turbines)"
    GRID_CODE = "Grid code (EU RfG / connection)"


@dataclass(frozen=True)
class Requirement:
    id: str
    framework: Framework
    clause: str
    title: str


@dataclass(frozen=True)
class ControlMapping:
    mechanism: str
    requirement_ids: tuple
    rationale: str


@dataclass(frozen=True)
class ComplianceReport:
    covered: tuple
    uncovered: tuple
    coverage_ratio: float
    by_framework: dict = field(default_factory=dict)


def _req(id, framework, clause, title):
    return Requirement(id, framework, clause, title)


# --- requirement registry ----------------------------------------------------
_ALL = (
    _req("EU_AI_ACT.ART_9", Framework.EU_AI_ACT, "Art. 9", "Risk management system"),
    _req("EU_AI_ACT.ART_12", Framework.EU_AI_ACT, "Art. 12", "Record-keeping (automatic logging)"),
    _req("EU_AI_ACT.ART_13", Framework.EU_AI_ACT, "Art. 13", "Transparency & information to deployers"),
    _req("EU_AI_ACT.ART_14", Framework.EU_AI_ACT, "Art. 14", "Human oversight"),
    _req("EU_AI_ACT.ART_15", Framework.EU_AI_ACT, "Art. 15", "Accuracy, robustness & cybersecurity"),
    _req("EU_AI_ACT.ART_72", Framework.EU_AI_ACT, "Art. 72", "Post-market monitoring"),
    _req("NIS2.ART_21", Framework.NIS2, "Art. 21", "Cybersecurity risk-management measures"),
    _req("NIS2.ART_23", Framework.NIS2, "Art. 23", "Incident reporting obligations"),
    _req("IEC_62443.SR_2_1", Framework.IEC_62443, "SR 2.1", "Authorization enforcement (use control)"),
    _req("IEC_62443.SR_2_8", Framework.IEC_62443, "SR 2.8", "Auditable events"),
    # SR 2.12 (Non-repudiation) intentionally NOT claimed: the audit chain is an
    # unkeyed hash chain (tamper-evident given a trusted writer), which does not
    # provide non-repudiation. Add it back only when entries are cryptographically
    # signed with an out-of-band key.
    _req("IEC_62443.SR_3_4", Framework.IEC_62443, "SR 3.4", "Software & information integrity"),
    _req("IEC_62443.SR_6_2", Framework.IEC_62443, "SR 6.2", "Continuous monitoring"),
    # IEC 61400 (wind-turbine) — added for Case B (offshore-wind system).
    _req("IEC_61400.PART_25", Framework.IEC_61400, "61400-25", "SCADA monitoring & data exchange"),
    _req("IEC_61400.CMS", Framework.IEC_61400, "61400-4 / CMS", "Drivetrain condition monitoring"),
    _req("IEC_61400.PROTECT", Framework.IEC_61400, "61400-1", "Protective shutdown / load reduction on fault"),
    # Grid code (EU RfG / connection) — export & availability obligations (Case B).
    _req("GRID_CODE.LFSM_O", Framework.GRID_CODE, "RfG Art. 13", "Over-frequency active-power reduction (LFSM-O)"),
    _req("GRID_CODE.RAMP", Framework.GRID_CODE, "Connection code", "Active-power ramp-rate limit"),
    _req("GRID_CODE.VOLTAGE", Framework.GRID_CODE, "RfG", "Voltage-range operation"),
    _req("GRID_CODE.AVAILABILITY", Framework.GRID_CODE, "Connection agreement", "Export availability & curtailment reporting"),
)
REQUIREMENTS = {r.id: r for r in _ALL}


# --- mechanism -> requirements mapping ---------------------------------------
MAPPINGS = (
    ControlMapping(
        "autonomy",
        ("EU_AI_ACT.ART_14", "IEC_62443.SR_2_1", "NIS2.ART_21"),
        "Staged ladder keeps a human in the loop and enforces authorization "
        "before any autonomous action — graduated, guardrailed oversight.",
    ),
    ControlMapping(
        "audit",
        ("EU_AI_ACT.ART_12", "NIS2.ART_23", "IEC_62443.SR_2_8",
         "IEC_62443.SR_3_4"),
        "Hash-chained append-only log gives tamper-evident record-keeping, "
        "integrity, and the evidence trail for incident reporting (non-repudiation "
        "would require signed entries — not yet claimed).",
    ),
    ControlMapping(
        "uncertainty",
        ("EU_AI_ACT.ART_15", "EU_AI_ACT.ART_13"),
        "Calibrated confidence and prediction intervals quantify accuracy/robustness "
        "and inform deployers of the model's limits.",
    ),
    ControlMapping(
        "drift",
        ("EU_AI_ACT.ART_15", "EU_AI_ACT.ART_72", "IEC_62443.SR_6_2", "NIS2.ART_21"),
        "PSI drift monitoring underpins ongoing robustness, post-market monitoring, "
        "and continuous security monitoring of the input stream.",
    ),
    ControlMapping(
        "explain",
        ("EU_AI_ACT.ART_13", "EU_AI_ACT.ART_14", "EU_AI_ACT.ART_9"),
        "SHAP explanations support transparency, make human oversight meaningful, "
        "and feed the risk-management understanding of model behaviour.",
    ),
    # --- Case B (offshore-wind) mechanisms -----------------------------------
    ControlMapping(
        "prognostics",
        ("IEC_61400.PART_25", "IEC_61400.CMS", "IEC_61400.PROTECT"),
        "SCADA-driven per-component pre-failure classification and conformal RUL "
        "realise wind-turbine condition monitoring (61400-25/-4) and give protective "
        "derate/shutdown the lead time required by 61400-1.",
    ),
    ControlMapping(
        "ems",
        ("GRID_CODE.LFSM_O", "GRID_CODE.RAMP", "GRID_CODE.VOLTAGE",
         "GRID_CODE.AVAILABILITY", "IEC_61400.PROTECT"),
        "Gated supervisory dispatch enforces grid-code export limits (over-frequency "
        "reduction, ramp-rate, voltage-range operation), curtails to preserve and "
        "report availability, and ties PdM risk into protective curtailment.",
    ),
)


def requirements_for(mechanism):
    """Requirements a given mechanism helps satisfy (empty if unknown)."""
    out = []
    for m in MAPPINGS:
        if m.mechanism == mechanism:
            out.extend(REQUIREMENTS[rid] for rid in m.requirement_ids)
    return out


def mechanisms_for(requirement_id):
    """Mechanisms that contribute to satisfying a requirement."""
    return [m.mechanism for m in MAPPINGS if requirement_id in m.requirement_ids]


def all_mechanisms():
    """Every mechanism that appears in the mapping, in declaration order."""
    seen = []
    for m in MAPPINGS:
        if m.mechanism not in seen:
            seen.append(m.mechanism)
    return tuple(seen)


def assess(implemented_mechanisms, frameworks=None):
    """Coverage report for the mechanisms wired into an app.

    ``frameworks`` scopes the assessment to the regulatory regimes the app operates
    under (default: all). This lets an app that is out of scope for a regime — e.g.
    Case A, which is not a wind/grid system — report full coverage of its *applicable*
    frameworks without the wind/grid clauses counting against it.
    """
    implemented = set(implemented_mechanisms)
    scope = set(Framework) if frameworks is None else set(frameworks)
    in_scope = tuple(r for r in _ALL if r.framework in scope)
    covered_ids = {
        rid for m in MAPPINGS if m.mechanism in implemented for rid in m.requirement_ids
    }
    covered = tuple(r for r in in_scope if r.id in covered_ids)
    uncovered = tuple(r for r in in_scope if r.id not in covered_ids)
    ratio = len(covered) / len(in_scope) if in_scope else 0.0

    by_framework = {}
    for fw in scope:
        total = sum(1 for r in _ALL if r.framework is fw)
        cov = sum(1 for r in covered if r.framework is fw)
        if total:
            by_framework[fw] = (cov, total)
    return ComplianceReport(covered, uncovered, ratio, by_framework)

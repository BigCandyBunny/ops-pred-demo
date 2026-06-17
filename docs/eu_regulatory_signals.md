# EU Regulatory Signals & Guardrail Implementation — Case A and Case B

**How the demonstration agents are designed to *support* conformity with EU obligations for
action-taking ("agentic") AI, and how the guardrails are applied and implemented.**

---

## 0. Document control

| Field | Value |
|---|---|
| Version | 1.0 |
| Status | **Draft — for internal legal review** |
| Date | 2026-06-01 |
| Owner | Leif Naess (maintainer) |
| Audience | Company / industry legal counsel; engineering; decision-makers (no operational-dynamics expertise assumed) |
| Classification | Internal — workshop materials |
| Source of truth | `src/ops_pred/trust/governance.py` (registry + mappings); `src/ops_pred/trust/autonomy.py` (guardrails); the two pipelines' wired-mechanism lists |
| Review cadence | On any change to the governance registry, the guardrail logic, or the wired mechanisms |

> **Legal notice (read first).** This document is **technical conformance-mapping material, not legal
> advice and not a conformity assessment** within the meaning of any instrument cited. It records, in
> verifiable terms, *which technical control in the software is intended to support which regulatory
> obligation, and where that control can be observed.* It does **not** assert that any case "complies
> with" or "satisfies" any law. Clause references are a **defensible interpretive mapping** prepared for
> discussion; they are **not** a determination by a notified body, competent authority, or qualified
> legal adviser. No warranty is given. Use is subject to §9 (Limitations, exclusions & reservations).

---

## 1. Purpose, scope of the artifact, and what it is *not*

**Purpose.** To give counsel and decision-makers a precise, traceable view of how two demonstration
applications — **Case A** (predictive-failure agent, oil-and-gas wells) and **Case B** (offshore-wind
energy system) — are *engineered* so that each relevant EU obligation is **supported by a specific,
observable software control** ("a signal"), and to make the **guardrails on the agents' actions
immediately legible** (§7).

**This document is:** a control-to-obligation **traceability mapping** plus a **guardrail
specification**, both tied to the running software and its source.

**This document is *not*:** (a) legal advice; (b) a conformity assessment, declaration of conformity, or
certification; (c) a representation that the cases are "compliant"; (d) a complete enumeration of every
applicable obligation. It is intended to *support* a compliance conversation, not to conclude one.

---

## 2. Defined terms

Capitalised terms below carry these meanings throughout this document.

| Term | Meaning |
|---|---|
| **Agent** | A software component that, on each step, *proposes or takes an Action* (not merely a prediction). |
| **Action** | A discrete operational step the Agent may perform — e.g. raise a work order, derate or curtail a turbine, dispatch a battery/export. |
| **Guardrail** | A configured constraint that an Action must satisfy before it may be executed autonomously (§7.2). |
| **Gate** | The deterministic function (`trust/autonomy.py::evaluate`) that maps (Action, Autonomy Level, Guardrails) → a Gate Decision (§7.3). |
| **Autonomy Level** | The configured degree of automation, on a five-step ladder (§7.1). |
| **Signal** | An observable artifact the software emits (a calibrated value, an explanation, a drift measure, a Gate Decision, an audit entry) offered as evidence relevant to an obligation. |
| **Control** | The trust-layer mechanism that produces one or more Signals. |
| **Obligation** | A specific requirement of a cited instrument (an Article or clause). |
| **Supports / Evidences / Implements** | See the interpretive legend in §4. |
| **In-scope framework** | A regulatory instrument the relevant case declares it operates under (§3). |

---

## 3. Regulatory instruments and statement of applicability

| Instrument | Subject-matter (plain) | Case A | Case B |
|---|---|:--:|:--:|
| **EU AI Act** (Reg. (EU) 2024/1689) | High-risk **AI system** obligations | ✔ | ✔ |
| **NIS2** (Dir. (EU) 2022/2555) | Cybersecurity risk-management & incident reporting | ✔ | ✔ |
| **IEC 62443-3-3** | Industrial control-system security requirements | ✔ | ✔ |
| **IEC 61400** (-1 / -4 / -25) | Wind-turbine condition monitoring & protective shutdown | — | ✔ |
| **Grid code** (EU RfG / connection) | Grid-export obligations (frequency, ramp, voltage, availability) | — | ✔ |

**Statement of applicability.** Each case **declares its in-scope frameworks** in software; the conformance
mapping is computed only against those. An instrument that does not apply to a case (e.g. wind/grid codes
for an O&G well) is **excluded from scope**, not recorded as a gap. Computed coverage of the in-scope
frameworks, verified against `governance.py`:

- **Case A** — EU AI Act, NIS2, IEC 62443 → **12 of 12 in-scope requirements supported (100 %)**.
- **Case B** — the above **plus** IEC 61400 and grid code → **19 of 19 in-scope requirements supported
  (100 %)** (EU AI Act 6/6, NIS2 2/2, IEC 62443 4/4, IEC 61400 3/3, grid code 4/4).

> "Supported (100 %)" is defined in §4 and constrained by §9. It denotes presence and demonstrability of a
> Control, **not** legal compliance.

---

## 4. Interpretive conventions (what the mapping verbs mean)

To avoid the overstatement legal review rightly guards against, this document uses three graded verbs and
**never** uses "complies"/"satisfies the law":

| Verb used | Precise meaning | Strength |
|---|---|---|
| **Implements** | The software *enforces* the stated rule deterministically (e.g. a Guardrail rule in code). | Strongest — a verifiable code path. |
| **Evidences** | The software *produces a record/artifact* that is direct evidence relevant to the Obligation (e.g. the audit log for record-keeping). | Strong — an artifact exists. |
| **Supports** | The software provides a *capability that contributes to* demonstrating the Obligation, but does not by itself discharge it. | Qualified — necessary, not sufficient. |
| **Does not claim** | Deliberately **out of scope**; explicitly **not** asserted (e.g. non-repudiation). | Negative assurance. |

"**Covered**" in any coverage figure means: *a Control mapped to that Obligation is present in the running
application and demonstrable in the UI* — i.e. at least "Supports". It does **not** mean assessed,
certified, or legally compliant.

---

## 5. Control-to-obligation traceability matrix

Each row is one Control (a trust-layer mechanism). Read as: *Control → the Signal it emits → the Obligation
it is intended to support → the artifact/where it is observed → how to verify.*

| Control (source) | Signal emitted | Obligation(s) — verb | Evidence / where observed (app) | Verification |
|---|---|---|---|---|
| **Autonomy ladder + Gate** (`trust/autonomy.py`) | Gate Decision per Action; required human-in-loop flag | **EU AI Act Art. 14** — *Implements* (human oversight); IEC 62443 SR 2.1 — *Implements* (authorization); NIS2 Art. 21 — *Supports* | Decision-maker tab → **Autonomy gate timeline**; sidebar Autonomy Level + Guardrails | Change a Guardrail → a green (auto) decision flips to amber (human). Deterministic; unit-tested. |
| **Hash-chained audit trail** (`trust/audit.py`) | Append-only, integrity-verifiable decision log | **EU AI Act Art. 12** — *Evidences* (record-keeping); NIS2 Art. 23 — *Supports* (incident evidence); IEC 62443 SR 2.8 — *Evidences* (auditable events), SR 3.4 — *Evidences* (integrity) | Decision-maker tab → **Audit trail** + integrity badge; Case B: one chain for PdM + dispatch | `audit.verify()` recomputes the chain; badge shows intact/broken. |
| **Calibrated uncertainty + conformal intervals** (`trust/uncertainty.py`) | Calibrated probability; ECE; prediction interval with stated coverage | **EU AI Act Art. 15** — *Supports* (accuracy/robustness); **Art. 13** — *Supports* (limits disclosed) | Domain-expert tab → calibration curve / ECE (Case A); RUL conformal band (Case B) | Coverage validated empirically; conditionality stated (§9). |
| **Drift monitoring (PSI)** (`trust/drift.py`) | Per-input drift index + band; Gate escalation on drift | **EU AI Act Art. 15** — *Supports*; **Art. 72** — *Supports* (post-market monitoring); IEC 62443 SR 6.2 — *Supports*; NIS2 Art. 21 — *Supports* | Domain-expert tab → **Input drift (PSI)**; effect in gate timeline | Significant drift overrides auto-execute → human (§7.4). |
| **Explanations (SHAP)** (`trust/explain.py`) | Per-decision feature attributions (additive to model output) | **EU AI Act Art. 13** — *Supports* (transparency); **Art. 14** — *Supports* (meaningful oversight); **Art. 9** — *Supports* | Domain-expert tab → **SHAP drivers** | Additivity identity tested (`base + Σ = output`). |
| **Prognostics** *(Case B)* (`case_b_wind/model.py`) | Per-component pre-failure probability; conformal RUL | **IEC 61400-25** — *Supports*; **61400-4/CMS** — *Supports*; **61400-1** — *Supports* (protective lead time) | Domain-expert tab → per-component risk + RUL; drives §7.5 Actions | Held-out metrics; turbine-disjoint split. |
| **Energy-management control (EMS)** *(Case B)* (`case_b_wind/ems.py`) | Grid-code-bounded dispatch; risk-linked curtailment | **Grid code** (LFSM-O, ramp, voltage, availability) — *Implements*; IEC 61400-1 — *Supports* | System tab → dispatch / SoC / energy-yield | Limits enforced in co-simulation; property-tested. |
| **Governance map** (`trust/governance.py`) | Live coverage of in-scope Obligations | **EU AI Act Art. 9** — *Supports* (risk-management evidence) | Decision-maker tab → **Governance coverage** panel | Coverage recomputed each run from the registry. |

### 5a. EU AI Act article view (for counsel cross-referencing a specific Article)

| Article | Requirement (plain) | Primary Control(s) | Verb |
|---|---|---|---|
| **Art. 9** Risk management | Lifecycle risk process | Governance map; SHAP | Supports |
| **Art. 12** Record-keeping | Automatic, tamper-evident logging | Audit trail | **Evidences** |
| **Art. 13** Transparency | Capabilities & **limits** disclosed | Calibration/conformal; SHAP | Supports |
| **Art. 14** Human oversight | Oversee, intervene, stop | Autonomy ladder + Guardrails (+ drift override) | **Implements** |
| **Art. 15** Accuracy/robustness/cyber | Reliable; resists drift/attack | Calibration; drift; (NIS2/IEC 62443 controls) | Supports |
| **Art. 72** Post-market monitoring | Ongoing monitoring | PSI drift on live inputs | Supports |

---

## 6. The "agentic" distinction, stated precisely

The cited instruments do not contain a discrete "agentic AI" regime. The legally material point is
narrower and is the organising principle of both designs: **once a system performs Actions rather than
only producing outputs, the human-oversight (Art. 14), record-keeping (Art. 12) and risk-management
(Art. 9, Art. 15) obligations become the binding constraints.** Accordingly, both cases route **every
Action through the Gate (§7)** and **every decision into the audit trail**, so that autonomy is
*graduated, constrained, overridable, and recorded* by construction.

---

## 7. Guardrails — application & implementation *(the section for legal review)*

This section specifies, in tabular form, **exactly how the agents' authority to act is bounded**: the
Autonomy Levels, the Guardrail parameters and their default values, the deterministic rule each enforces,
the consequence of a breach, and the Obligation each is intended to implement/support. All behaviour below
is deterministic and unit-tested; the implementing source is `src/ops_pred/trust/autonomy.py` unless noted.

### 7.1 Autonomy Levels (the ladder)

The configured Autonomy Level sets the *baseline* authority before any Guardrail is evaluated.

| Level (value) | Authority | Gate Decision | Human required? |
|---|---|---|:--:|
| `OBSERVE` (0) | Monitor only; nothing is proposed or done | `OBSERVE_ONLY` | No (nothing acts) |
| `RECOMMEND` (1) | Surface a recommendation; a human decides | `RECOMMEND` | **Yes** |
| `APPROVE` (2) | Stage the Action; a human must sign off | `REQUIRE_APPROVAL` | **Yes** |
| `AUTO_BOUNDED` (3) — **default** | Execute autonomously **iff all Guardrails are met**, else escalate to a human with reasons | `EXECUTE` or `REQUIRE_APPROVAL` | Conditional (see §7.2) |
| `AUTO` (4) | Execute autonomously (still logged) | `EXECUTE` | No |

Both demos default to **`AUTO_BOUNDED`** — i.e. autonomy is *bounded by the Guardrails*; this is the level
at which §7.2 governs behaviour.

### 7.2 Guardrail parameters (the constraint envelope)

At `AUTO_BOUNDED`, an Action executes autonomously **only if it breaches none** of the following. Any breach
forces `REQUIRE_APPROVAL` (human sign-off) and the breached rule is recorded in the Gate reasons and the
audit entry. Source: `Guardrails` dataclass + `_guardrail_violations`.

| Guardrail | Default | Rule enforced (breach condition) | Consequence on breach | Obligation — verb | Configured at |
|---|---|---|---|---|---|
| **Minimum confidence** `min_confidence` | `0.70` | Action `confidence < min_confidence` | Escalate to human | AI Act Art. 14 — *Implements*; Art. 15 — *Supports* | Sidebar: "Min confidence to auto-act" |
| **Maximum auto severity** `max_auto_severity` | `3` (of 5) | Action `severity > max_auto_severity` | Escalate to human | AI Act Art. 14 — *Implements* | Sidebar: "Max auto severity" |
| **Irreversibility bar** `allow_irreversible_auto` | `False` | Action not reversible **and** irreversible-auto disallowed | Escalate to human | AI Act Art. 14 — *Implements* | Sidebar: "Allow irreversible auto-actions" |
| **Maximum auto cost** `max_auto_cost_eur` | `€5,000` | Action `est_cost_eur > max_auto_cost_eur` | Escalate to human | AI Act Art. 14 — *Implements* | Sidebar: "Max auto cost (€)" |

> **Counsel's reading.** The envelope is **conjunctive** (all must hold to auto-execute) and **fail-closed**
> (any breach → human). The thresholds are **operator-configurable at runtime** and the configuration is an
> input to the recorded decision, so the *authority allocation itself is auditable*.

### 7.3 Gate Decisions (outcomes)

| Gate Decision | Meaning | Human required? | Action executes? |
|---|---|:--:|:--:|
| `OBSERVE_ONLY` | No Action proposed | No | No |
| `RECOMMEND` | Recommendation surfaced for a human | **Yes** | No |
| `REQUIRE_APPROVAL` | Action staged; awaits human sign-off | **Yes** | No (until approved) |
| `EXECUTE` | Action authorised autonomously (logged) | No | Yes |
| `BLOCKED` | *Reserved* hard-deny outcome | — | No |

> `BLOCKED` is defined in the software for completeness but is **not currently emitted** by `evaluate()`;
> recorded here for accuracy. The operative escalation outcome today is `REQUIRE_APPROVAL`.

### 7.4 Mandatory overrides & fail-safes

These apply **on top of** §7.2 and can only *reduce* autonomy, never increase it.

| Trigger | Condition | Effect | Rationale | Obligation — verb |
|---|---|---|---|---|
| **Input-drift override** | Significant input drift detected while the Gate would `EXECUTE` | Downgrade to `REQUIRE_APPROVAL`; reason recorded | Out-of-distribution ⇒ withdraw autonomy | AI Act Art. 15 / 72 — *Implements/Supports* |
| **Non-finite risk fail-safe** *(Case B EMS)* | PdM risk signal is NaN/∞ | Treat as **maximum** risk (most protective dispatch); never silently proceed | A corrupted signal must fail safe, not open | AI Act Art. 15 — *Implements* |
| **Cost-driven escalation (emergent)** | A protective Action's `est_cost_eur` exceeds `max_auto_cost_eur` | Escalate to human (no special-case needed) | High-impact Actions get oversight by design | AI Act Art. 14 — *Implements* |

### 7.5 Action catalogue (what the agents may propose, and its default disposition)

Actions are modelled with the attributes the Gate evaluates. In the current demos **all Actions are
modelled as reversible**, so the irreversibility bar (§7.2) is available but **not exercised by default**;
the **cost** and **severity** Guardrails are the binding ones.

**Case A — O&G wells** (`case_a_wells/agent.py`)

| Action | Reversible | Indicative cost | Severity | Default disposition (`AUTO_BOUNDED`, default Guardrails) |
|---|:--:|---|---|---|
| `create_work_order` | Yes | €2,500 | from probability (1–5) | Auto-executes if confidence ≥ 0.70 **and** severity ≤ 3; else human |

**Case B — offshore wind** (`case_b_wind/agent.py`); Action chosen by RUL-interval lower bound (soonest plausible failure)

| Action | Reversible | Indicative cost | Severity | Default disposition |
|---|:--:|---|---|---|
| `create_work_order` (far from failure) | Yes | €3,000 | from risk (1–5) | Auto if confidence ≥ 0.70 and severity ≤ 3; else human |
| `derate_turbine` (closer) | Yes | €8,000 | ≥ 3 | **Human** — cost €8,000 > €5,000 ceiling |
| `curtail_turbine` (imminent) | Yes | €25,000 | ≥ 4 | **Human** — breaches *both* cost (€25,000 > €5,000) *and* severity (≥4 > 3) |

> Net effect for counsel: under the **default** envelope, only low-cost, low-severity, sufficiently-confident
> Actions auto-execute; every disruptive or expensive Action is **routed to a human** — and that routing is
> a deterministic consequence of the table above, not discretion.

### 7.6 Worked example (one auditable trace)

*Case B, default settings.* A turbine's imminent-failure risk yields a proposed `curtail_turbine`
(confidence 0.93, severity 4, cost €25,000, reversible). Gate evaluation at `AUTO_BOUNDED`:

1. confidence 0.93 ≥ 0.70 → ok; 2. severity 4 > 3 → **breach**; 3. reversible → ok; 4. cost €25,000 >
€5,000 → **breach**. → Gate Decision **`REQUIRE_APPROVAL`**, `requires_human = True`, reasons =
["severity 4 exceeds max auto severity 3", "cost €25,000 exceeds auto ceiling €5,000"]. One audit entry is
appended (actor, Action kind, gate outcome, requires-human, executed=false, reasons). **No Action is taken
until a human approves.** This trace is reproducible in the app and asserted in tests.

---

## 8. Records & auditability

- **What is recorded:** every decision (Action or no Action), its Gate outcome, the human-required flag,
  the executed flag, and the salient inputs (e.g. risk/probability, component, drift band, breached rules).
- **Integrity property:** the log is **append-only and hash-chained** — mutation, reordering, or deletion of
  any entry is detectable; trailing truncation is detectable against an externally-recorded anchor. The app
  displays an integrity badge.
- **Explicit non-claim:** the chain is **tamper-evident given a trusted writer**; it is **not**
  cryptographic **non-repudiation** (which would require signed entries with an out-of-band key). IEC 62443
  **SR 2.12 is therefore deliberately *not claimed*** and is excluded from the registry, not counted as
  covered.
- **Retention/operational controls** (retention period, access control, key custody for any future signing)
  are **deployment-level matters out of scope of this software artifact** and must be addressed in the
  operating environment.

---

## 9. Limitations, exclusions & reservations

1. **Not legal advice; not a conformity assessment.** Nothing here is a determination of compliance or a
   substitute for advice from qualified counsel or a notified body.
2. **Meaning of "covered" / "supported".** As defined in §4 — presence and demonstrability of a Control,
   ranging from *Supports* to *Implements*. Necessary inputs to a compliance case; **not** sufficient for it.
3. **Mapping is interpretive.** Clause references are a defensible starting map prepared for discussion; a
   different, equally reasonable mapping may exist, and instruments evolve (including guidance on
   general-purpose/agentic systems).
4. **No non-repudiation** (see §8).
5. **Data and metric caveats.** Demonstration data is **synthetic by default** and idealised; metric *scope*
   (held-out vs in-sample) is labelled in the app. Real data is a near-drop-in.
6. **Conditional guarantees.** The conformal prediction interval's coverage guarantee holds for
   **exchangeable** data and **degrades under distribution shift** — surfaced in the app, not hidden.
7. **Version-dependence.** This mapping describes the software at the version in §0. Any change to
   `governance.py`, `autonomy.py`, or the wired-mechanism lists supersedes it; re-review on change.
8. **No warranty.** Provided "as is" for workshop and discussion purposes.

---

## 10. Source of truth & change control

The authoritative definitions are in code: the requirement registry and Control→Obligation mappings in
`src/ops_pred/trust/governance.py`; the Guardrail parameters, Gate logic, and Autonomy Levels in
`src/ops_pred/trust/autonomy.py`; and each case's declared mechanisms/scope in its `pipeline.py`. The
operational-dynamics walkthroughs are in `docs/case_a_demo_narrative.md` and `docs/case_b_demo_narrative.md`.
**Any divergence between this document and the cited source is resolved in favour of the source**, and this
document must be re-reviewed.

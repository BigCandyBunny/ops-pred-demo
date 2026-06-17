# ops-pred — Build Plan

Two case apps for the **"Trusted Operational AI & Predictive Maintenance"** workshop (due **2026-06-14**).
Audience: engineers, domain experts, decision-makers. Python, uv-only.

## Architecture principle
UI-agnostic core. All analytics / models / agentic loop / trust instrumentation live in
`src/ops_pred/**` as plain Python that returns data structures and **Plotly figures**.
The UI (Streamlit now, **Plotly Dash later**) is a thin view over that core — swap = re-skin, not rewrite.

```
src/ops_pred/
  trust/        # SHARED trust layer (both apps)
    autonomy.py     staged autonomy ladder: Observe→Recommend→Approve→Auto-bounded→Auto
    audit.py        append-only, hash-chained audit trail
    uncertainty.py  calibrated confidence + prediction intervals
    drift.py        PSI-based input drift monitoring
    governance.py   EU AI Act / NIS2 / IEC 62443 conformance mapping
    explain.py      SHAP explanation wrappers
  case_a_wells/   # Case A — O&G predictive failure (3W dataset)
    schema.py data.py features.py model.py agent.py figures.py
  case_b_wind/    # Case B — offshore-wind energy system (EDP + derived) [later]
  common/
apps/             # thin Streamlit views (Dash-swappable)
tests/            # pytest, TDD-first for pure logic
```

## Trust layer = the spine (shared, EU-compliance aligned)
- **Staged autonomy ladder** — the closing autonomous action is *graduated & guardrailed*:
  Recommend → Human approves → Auto-execute within guardrails → Audit-logged. Demonstrates
  EU AI Act human-oversight + traceability.
- **Uncertainty** surfaced (intervals, not point estimates). **SHAP** for explainability.
- **Drift** monitor on inputs. **Audit trail** hash-chained for tamper-evidence.
- **Governance** panel maps each mechanism to AI Act / NIS2 / IEC 62443 requirements.

## Case A — Predictive Failure Agent, O&G wells
Data: **3W dataset** (Petrobras, real, labelled undesirable events). Perceive (sensor stream) →
reason (classify event + RUL + uncertainty + SHAP) → act (human-gated CMMS work order).
Before/after panel: reactive baseline vs predictive — unplanned downtime hrs, false-alarm rate, €/yr.
Three layered views: Engineer / Domain-expert / Decision-maker.

## Case B — Offshore-wind energy system (Hywind Tampen scenario) [full, after A]
(a) PdM/failure prediction on real **EDP Open Data** SCADA labels; (b) failure auto-handling;
(c) battery performance; (d) surplus-to-onshore-grid transfer. (c)+(d) derived/synthetic, labelled R/S.

## Status
- [x] Scaffold (git, uv, src layout, deps, toolchain verified)
- [x] Trust layer (autonomy → audit → uncertainty → drift → governance → explain) — 72 tests green
- [x] Case A core (schema → features → model → agent → figures → data loader) — 84 tests green
  - [x] schema (3W vocab: sensors, 0-9 classes, transient=+100 labels) + synthetic fixture
  - [x] features (windowed mean/std/min/max/slope per sensor; split_xy; binary target)
  - [x] model (XGBoost FailurePredictor + calibration + SHAP + evaluate + persistence)
  - [x] agent (perceive->reason->act: prediction+SHAP -> autonomy gate -> audit; drift escalation)
  - [x] figures (Plotly, UI-agnostic: sensor stream, feature trend, SHAP, reliability, drift, gate timeline, ROI)
  - [x] data loader (real 3W parquet -> schema; NaN/missing-sensor tolerant; synthetic fallback)
- [x] Case A Streamlit app + before/after ROI (3 audience tabs; sidebar guardrails + live ROI; `uv run streamlit run apps/case_a.py`)
- [x] Case B (full system) — plan in [docs/case_b_plan.md](docs/case_b_plan.md); trust layer reused as-is; `uv run streamlit run apps/case_b.py`
  - [x] B0 data — schema (SCADA signals, Component, horizon labelling) + synthetic farm + loader (logbook join, op-state filter, synthetic fallback); 30 tests
  - [x] B1 PdM core — features (windowed stats + power-curve residual + thermal-vs-ambient deltas; per-turbine windowing; turbine-split) + model (per-component one-vs-rest PreFailureClassifier on shared FailurePredictor; RULRegressor with split-conformal intervals — first real use of `uncertainty.conformal_half_width`); 24 tests
    - shared predictor extracted to `common/predictor.py` (Case A re-exports it, unchanged)
    - honest caveat tested: conformal coverage holds under exchangeable split, degrades under turbine-level shift
  - [x] B2 failure-handling agent — perceive (per-component risk + RUL conformal interval + SHAP) → reason (action ladder: work-order/derate/curtail, triggered on the RUL interval's *lower bound* = soonest plausible failure) → act (autonomy gate + drift escalation) → record (hash-chained audit); 10 tests
    - emergent trust property tested: a protective stop's production cost trips the auto-cost guardrail, so the most disruptive action requires a human on its own
  - [x] B3 system dynamics — `battery` (SoC + charge/discharge efficiency + power/SoC limits + lumped thermal + temperature-accelerated cycle ageing/SoH fade) + `grid` (export capacity, HVDC converter+resistive losses, ramp-rate limit, frequency/voltage curtailment with binding-constraint reporting) + `system` co-sim (turbine→battery→grid, explicit setpoints, no grid import); 31 tests
    - property-tested: terminal/transmission energy conservation, co-sim balance residual ~0 for arbitrary setpoints, all limits respected over random sweeps
    - modelling decisions documented: a protective freq/voltage curtailment (and bus-supply shortfall) overrides the ramp-down limit; physics-only, dispatch policy deferred to B4; provenance "S"
  - [x] B4 energy-management supervisory control — `ems` decides store/export/curtail setpoints over the tested co-sim plant; baseline holds export at demand (charge surplus / discharge deficit); **PdM risk ties into dispatch** — high risk cuts the export commitment and raises a SoC reserve floor that limits discharge ("de-risk export", bank energy to ride a likely trip); gated by autonomy + drift escalation + hash-chained audit; safe "hold steady" fallback when not approved; closed-loop `run()` over a series; 10 tests
    - same emergent trust property as B2: a large risk-driven curtailment is high-severity, so under bounded autonomy it escalates to a human
  - [x] B5 view — `figures` (power curve, degradation trend, SHAP, RUL conformal band, gate timeline, SoC trajectory, dispatch timeline, energy-yield breakdown) + `pipeline.build_case_b` (load→features→classifier+conformal RUL→gated agent→gated EMS co-sim→figures→governance; turbine-split classifier metrics, exchangeable-split RUL coverage, one shared audit chain for PdM + dispatch) + `apps/case_b.py` (3 audience tabs + system co-sim view) + **governance extension** (IEC 61400 + grid-code frameworks; `prognostics`/`ems` mechanisms; scope param keeps Case A at 100%); 24 tests, Case B covers all 5 frameworks
- [x] Deploy / homepage artifact — Streamlit **multipage** app: `app.py` (workshop landing) + `pages/` (Case A / Case B as sidebar pages). Each app body refactored to a `render()` the pages call (single source of truth; `apps/` is now a package); standalone `uv run streamlit run apps/case_*.py` still works. Entry: `uv run streamlit run app.py`. Booted headless (health 200, pages discovered, no tracebacks).

# Case B — Build Plan

**Offshore-wind energy system (Hywind Tampen scenario).** The "full-system" case: PdM/failure
prediction on real wind-turbine SCADA, failure auto-handling, and a battery + onshore-grid energy
system. Reuses the **entire trust layer** unchanged; mirrors Case A's TDD module decomposition; adds a
**dynamic system-simulation layer** (battery + grid + energy-management supervisory control) that Case A
didn't have.

## What's reused vs. new

- **Reused as-is:** the whole `src/ops_pred/trust/` spine — autonomy ladder, hash-chained audit,
  uncertainty (calibration **and**, finally exercised here, conformal **prediction intervals** for RUL),
  PSI drift, governance, SHAP explain. No rework expected; governance gets new *clauses*, not new code.
- **New for Case B:**
  - Regression + **prediction intervals** (RUL / time-to-failure), where Case A was binary classification.
  - **Horizon-based labelling** from a failure logbook (vs. 3W's per-sample labels).
  - **Operational-state filtering** and **power-curve residual** features (domain-specific).
  - A **dynamic co-simulation**: turbine → battery (SoC dynamics) → onshore-grid export, with an
    energy-management **supervisory controller** under the same autonomy/audit gate. (c)+(d) below are
    derived/synthetic, labelled **R/S** as the workshop brief requires.

## Data — EDP Open Data (real) + synthetic fallback

- **SCADA:** 10-min averages, turbines T01/T06/T07/T11, ~83 signals (thermals: gearbox oil/bearing,
  generator + generator-bearing, nacelle, transformer; plus wind speed, active power, rotor RPM, pitch).
- **Failure logbook:** start timestamps per **component** (GEARBOX, GENERATOR, GENERATOR_BEARING,
  TRANSFORMER, HYDRAULIC_GROUP). Refs: edp.com/en/innovation/data; OpenWindSCADA.
- **Labelling strategy:** a window is **pre-failure(component)** if its timestamp falls within a horizon
  `H` (e.g. 24–72 h) *before* a logged failure of that component; **healthy** otherwise; **excluded**
  during/after failure until repair. RUL target = time-to-next-failure (right-censored for healthy runs).
- Same `load_or_synthetic` pattern: drop EDP CSVs/parquet into `data/raw_wind/`, else a deterministic
  synthetic SCADA fixture with injected component degradation (e.g. a bearing-temperature ramp) +
  logbook events. Sidebar shows `Data source: real | synthetic`.

## Module decomposition (TDD-first, mirrors Case A)

```
src/ops_pred/case_b_wind/
  schema.py     SCADA signal set, Component taxonomy, horizon-labelling vocabulary, R/S provenance flag
  synthetic.py  synthetic SCADA + degradation + logbook fixture (deterministic, schema-conforming)
  data.py       EDP loader: SCADA+logbook join, horizon labelling, op-state filter; synthetic fallback
  features.py   reuse windowed stats + power-curve residual, thermal-vs-ambient deltas, op-state mask
  model.py      PdM: per-component fault-within-H classifier (reuses FailurePredictor pattern) AND
                RUL regressor with conformal intervals (uncertainty.conformal_interval)
  agent.py      failure-handling agent: derate / curtail / raise work order, gated by autonomy+audit,
                drift-escalation — same perceive->reason->act contract as Case A
  battery.py    [system] discrete-time SoC dynamics: charge/discharge efficiency, limits, degradation
  grid.py       [system] surplus-to-onshore export: HVAC/HVDC capacity + curtailment constraints
  ems.py        [system] energy-management supervisory controller: dispatch store/export/curtail,
                under the autonomy ladder + audit (the (b)+(d) "auto-handling" story)
  figures.py    power curve, thermal/degradation trends, RUL band, SoC trajectory, export+dispatch
                timeline, gate timeline, availability/energy-yield ROI
  pipeline.py   build_case_b(): co-simulation assembly into one render-ready result
apps/case_b.py  thin Streamlit view (audience tabs + a system-level co-sim view)
```

## Phasing (each phase: TDD, commit, runnable)

- **B0 — Data foundation.** `schema` + `synthetic` + `data` (SCADA+logbook join, horizon labelling,
  op-state filter, synthetic fallback). *Exit:* `load_or_synthetic` yields schema-conforming, labelled
  frames with both classes.
- **B1 — PdM core.** `features` (+ power-curve residual, thermal deltas) + `model` (per-component
  classifier **and** RUL regressor with **conformal prediction intervals** — first real use of the
  conformal code). *Exit:* honest held-out metrics; calibrated risk + an RUL band with target coverage.
- **B2 — Failure-handling agent.** `agent` reusing autonomy + audit + drift; actions = derate / curtail /
  work order, guard-railed and audited; drift→authority override. *Exit:* gated, audited decisions.
- **B3 — System dynamics.** `battery` (SoC dynamics) + `grid` (export constraints) as discrete-time
  models, R/S-labelled. *Exit:* a co-simulation step `turbine_power -> battery -> grid` that conserves
  energy and respects limits (property-tested).
- **B4 — Energy-management supervisory control.** `ems` dispatch (store/export/curtail) under the
  autonomy ladder + audit; ties PdM risk into dispatch (e.g. de-risk export when a component is near
  failure). *Exit:* a closed loop the simulation audience can scrutinise.
- **B5 — View.** `figures` + `pipeline` + `apps/case_b.py` (audience tabs + system co-sim view);
  **governance extension** adding wind/grid clauses. *Exit:* demoable end-to-end like Case A.

## Resolved decisions (2026-06-01)

1. **PdM target — BOTH.** Per-component fault-within-`H` classifier (calibrated P) **and** an RUL
   regressor emitting a point estimate + **conformal prediction interval** at target coverage `1-α`.
   First real use of `uncertainty.conformal_*`. (B1)
2. **System-sim fidelity — HIGHER-FIDELITY.** `battery`: SoC + thermal + cycle-ageing/degradation.
   `grid`: HVDC export losses, ramp-rate limits, and voltage/frequency export constraints. Build with
   testable seams but model the real dynamics from the start. This is the differentiating depth of
   Case B. (B3/B4)
3. **Governance — EXTEND.** Add **IEC 61400** (wind-turbine) and relevant **grid-code** (export /
   availability) requirements to the registry alongside EU AI Act / NIS2 / IEC 62443. (B5)
4. **(c)+(d) scope:** the **EMS dispatch** (store/export/curtail) is the headline of Case B's "system"
   story; battery + grid are full higher-fidelity models (R/S-labelled where derived). (B3/B4)

## Risks / watch-items (carried from the Case A gate)

- Real SCADA has **gaps/NaNs** and **operational-state heterogeneity** (idle/curtailed/producing) — the
  NaN-robust drift fix and op-state filtering matter here; do not train across regimes blindly.
- **Class imbalance / few failures** (a handful of logbook events) — stratification, time-aware splits,
  and honest small-sample caveats; AUC alone is misleading.
- **Leakage** via horizon labelling — split by turbine/time, never shuffle windows across a failure.
- Keep the trust layer **case-agnostic**; if Case B needs a tweak, generalise it rather than fork it.
```

# Case A — One-Page Slide Outline

*Predictive Failure Agent (O&G wells, 3W). Audience: simulation & control engineers. ~6 slides / 5 min.*

---

**1 · Title / frame** — *Trusted Operational AI: a perceive→reason→act agent on real well data*
- Loop = **sensing → state inference → supervisory control**.
- 3W labels speak our language: `0` steady normal · `k` steady fault (new attractor) · `100+k` the **transient** between basins.
- One line: *regime identification, not trend extrapolation.*

**2 · 🛠 Engineer — observe the plant**
- 8 instrumented vars (downhole/choke pressures, temps, gas-lift); shaded **transient (amber) → fault (red)**.
- Slugging = growing **limit-cycle oscillation** + mean shift.
- Features = a hand-built observer: `mean`=operating point, `std`=oscillation amplitude, **`slope`=rate (time derivative)** that leads the fault.
- Knob: lookback window = estimator bandwidth (latency ↔ noise rejection).

**3 · 🔬 Domain expert — interrogate the inference**
- **SHAP** = local sensitivity / FDI residual contributions; top drivers match the physics (`QGL` variability).
- **Calibration (ECE)** = honest UQ; temperature scaling so 0.8 *means* 80% → makes the confidence guardrail real.
- **PSI drift** = covariate shift / **model–plant mismatch**: "has the operating point left the validated envelope?"

**4 · 📊 Decision-maker — authority, economics, governance**
- **Autonomy ladder** = Sheridan's levels; guardrails = constraint/interlock envelope (confidence, severity, cost, reversibility).
- **Drift overrides auto-execute → human approval** (out-of-distribution ⇒ withdraw authority): a closed loop.
- **ROI** = transparent reactive-vs-predictive what-if (stated assumptions). **Governance + hash-chained audit** = V&V / provenance / conformance.

**5 · The thread** *(the table to land on)*

| Stage | Tab | Control-systems analogue |
|---|---|---|
| Perceive | Engineer | sensing + observer features (slope) |
| Reason | Domain expert | state inference + UQ + FDI sensitivity + model–plant mismatch |
| Act | Decision-maker | supervisory control: constraint envelope + objective + traceability |

- Close: *every number carries its uncertainty, its explanation, its in-distribution check, and a guard-railed, recorded decision.*

**6 · Honest caveats** *(say before asked)*
- Synthetic fixture is idealised (AUC≈1.0, in-sample) — real 3W is a zero-code drop-in.
- ROI is a what-if; audit is **tamper-evident, not non-repudiating** (no signing yet).
- Binary fault/normal now; multi-class event typing + RUL are scaffolded next.

---
*Live moves: change Max-auto-severity → green flips to amber · trigger drift → auto→human override · tune one ROI assumption.*

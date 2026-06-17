# Case B — One-Page Slide Outline

*Offshore-wind energy system (EDP SCADA + derived battery/grid). Audience: simulation & control engineers + decision-makers. ~7 slides / 6 min.*

---

**1 · Title / frame** — *Trusted Operational AI on a hybrid plant: monitor → prognose → protect → dispatch*
- The "full system" case: a turbine **+ battery (BESS) + HVDC export** — a hybrid dynamical system with a real plant model and a supervisory controller, not just a classifier.
- Four nested loops, all gated & audited: **condition monitoring → prognostics (RUL) → protective control → energy-management supervisory control**.
- One line: *PdM risk doesn't just raise an alarm — it steers the dispatch.*

**2 · 🛠 Engineer — observe the plant**
- 12 SCADA signals (drivetrain/generator/transformer thermals, wind, power, rotor, pitch, hydraulics); pre-failure windows shaded **red**.
- **Power curve** = the static input→output map; a degrading drivetrain **underperforms** → the **power-curve residual** (actual − expected(wind)) is a model-based fault residual.
- **Thermal-vs-ambient deltas** = disturbance rejection (subtract the weather) so "running hot" shows regardless of ambient. `slope` = rate that leads the failure.
- Knob: lookback window = estimator bandwidth (latency ↔ noise).

**3 · 🔬 Domain expert — interrogate the inference**
- **Per-component classifier** (one-vs-rest, calibrated P) — *which* component is degrading, not just "a fault."
- **RUL + conformal prediction interval** (split-conformal, target 90%) — prognostics with a **distribution-free** band, validated by empirical coverage. Honest UQ: coverage holds under exchangeability, **degrades under turbine shift — shown, not hidden.**
- **SHAP** = FDI residual contributions (match the degraded component's signal); **PSI drift** = covariate shift / model–plant mismatch. Metrics are **turbine-disjoint held-out** (leakage-aware).

**4 · 📊 Asset action — protective supervisory control**
- **Failure-handling agent**: action chosen by the **RUL interval's lower bound** (soonest plausible failure — conservative): far → *work order*, closer → *derate*, imminent → *curtail* (protective stop).
- **Autonomy ladder** + guardrails; **emergent**: a curtailment's production cost (€25k) exceeds the auto-cost ceiling (€5k) → **needs a human on its own**. Drift / non-finite risk → withdraw authority (fail safe).

**5 · ⚙️ System co-simulation — the differentiator** *(the plant control engineers came for)*
- **Battery** = discrete-time SoC dynamics + lumped thermal + temperature-accelerated cycle ageing. **Grid** = HVDC converter+I²R losses, ramp-rate limit, frequency/voltage curtailment. Both R/S-labelled.
- **Energy conservation is a property test**: `turbine == delivered + grid_loss + Δstored + battery_loss + curtailed` for *any* setpoints.
- **EMS** = supervisory controller (store/export/curtail). **PdM risk → dispatch**: high risk *cuts export* and *raises a SoC reserve floor* (de-risk export, bank energy to ride a trip) — gated + audited.

**6 · The thread** *(the table to land on)*

| Stage | Tab | Control-systems analogue |
|---|---|---|
| Perceive | Engineer | sensing + power-curve **residual** observer + ambient **disturbance rejection** |
| Reason | Domain expert | condition monitoring + **prognostics (RUL + conformal PI)** + FDI sensitivity (SHAP) + covariate shift (PSI) |
| Act (asset) | Decision-maker | protective supervisory control: derate / curtail / work-order under a constraint envelope |
| Act (system) | System co-sim | **plant model** (battery ODE + grid constraints) + **energy-management supervisory controller**; risk → dispatch |

- Close: *one tamper-evident chain records the PdM action **and** the dispatch — monitoring, prognosis, protection, and energy management as one auditable loop.*

**7 · Honest caveats** *(say before asked)*
- Synthetic farm is idealised; real EDP is a drop-in (alias columns → `data/raw_wind/`; loader names missing columns).
- RUL conformal coverage validated on an **exchangeable** split; turbine shift degrades it (stated in-app).
- battery/grid/EMS are **higher-fidelity but reduced-order** models (lumped thermal, linearised grid limits), not a validated digital twin.
- Audit is **tamper-evident, not non-repudiating** — IEC 62443 SR 2.12 deliberately unclaimed; governance spans 5 frameworks incl. **IEC 61400** + **grid code**.

---
*Live moves: tune Max-auto-severity / Export-demand → dispatch shifts · ramp PdM risk → export cut + reserve rises + curtailment escalates to human · read the energy-yield bars summing to generation.*

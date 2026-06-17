# Case B — Demo Narrative

**Offshore-wind energy system (EDP Open Data SCADA + a derived battery/grid co-simulation)**
*A walkthrough for an audience fluent in dynamic simulation and control systems.*

> Mental model for the room: Case A was a single **perceive → reason → act** loop on one asset.
> Case B is the **full system** — four nested, gated loops on a *hybrid plant*:
> **condition monitoring → prognostics → protective control → energy-management supervisory control.**
> The novelty for a control engineer is that the last two acts run against an actual **plant model**
> (a battery ODE + grid constraints), and the prognostic *risk signal steers the dispatch*. Everything
> analytic lives in a UI-agnostic core (`src/ops_pred/case_b_wind/`); the Streamlit view is a thin re-skin.
> The same trust spine as Case A (`src/ops_pred/trust/`) is reused unchanged — and, like Case A, the app
> opens on a **live replay** that runs the supervisory loop forward in time before the audience tabs dissect it.

---

## 0. The framing to open with (45 seconds)

An offshore turbine is a load-driven thermo-mechanical system: wind in, power out, with drivetrain,
generator, and transformer **temperatures** that rise with load and a **power curve** that maps wind
speed to electrical power. A developing fault (gearbox/generator-bearing wear, transformer or hydraulic
degradation) shows up two ways before it trips: the affected **thermal runs hot relative to ambient**,
and the turbine **underperforms its power curve**.

We bolt that turbine to a **battery (BESS)** and an **HVDC export link** to onshore — so the system has
real dynamics (state of charge, thermal, ageing; transmission losses, ramp and grid-code limits) and a
**supervisory controller** deciding, each step, whether to store, export, or curtail.

The labelling is **horizon-based**, from a failure logbook: a window is *pre-failure(component)* if it
falls within a horizon `H` (default 48 h) before that component's logged failure; *excluded* during
recovery; *healthy* otherwise — and it carries a **remaining-useful-life** target. So the PdM model is
an **event detector + prognoser**: it says *which* component is degrading, *how long* is left (with an
interval), *why*, and *whether it's still in-distribution* — and that risk then **feeds the dispatch**.

---

## 1. ▶ Live replay tab — *the supervisory loop, running in time*

**What's on screen:** the gated **energy-management dispatch** replayed one step at a time, in order, at
a speed you control — the supervisory control loop unrolled temporally.

The opener: press **▶ Play** and the **autonomy-gate timeline** (PdM risk on the y-axis) builds up
point-by-point as the EMS steps across the held-out turbine; a running tally counts **auto-executed /
escalated / observed**; and the panel calls out the current step's **PdM risk**, the **gate outcome**,
the **most-likely degrading component**, and a one-line action summary. **Pause**, **Restart**, and a
**speed** slider are the transport controls.

**Control-systems reading:** a **closed-loop trace** of the energy-management supervisory controller —
the same run the Decision-maker / System tab shows as a static gate timeline, stepped through in time so
you watch **risk-driven dispatch** and the **cost/severity escalations** happen live, decision-by-decision.

> Honest note to volunteer: a **deterministic replay of a recorded run** at a chosen playback speed — a
> time-series *playback*, not a live feed. Nothing is recomputed per tick; the co-simulation already ran.

> Live demo move: Play to hook the room, then **pause on a curtailment that escalated to a human** and
> jump to the System tab to show *why* (its production-loss cost exceeded the auto-cost guardrail).

---

## 2. 🛠 Engineer tab — *observing the plant*

**What's on screen:** the power curve coloured by health, and the most informative engineered feature
over time with pre-failure windows shaded.

### Power curve
Active power vs. wind speed, **healthy** points (blue) vs. **pre-failure** points (red). The healthy
cloud traces the turbine's characteristic curve (cubic ramp → rated plateau). The pre-failure points sit
**below** it: at a given wind speed the degrading machine makes less power.

**Control-systems reading:** the power curve is the plant's static input→output map. A fault shifts that
map (efficiency loss, derate). So our headline engineered feature is a **model-based residual** —
`power__curve_resid = actual − expected(wind)`, where `expected` is an empirical binned reference curve.
A drifting-negative residual is exactly an FDI residual crossing a threshold.

### Degradation trend
The model sees **windowed statistics** per signal over a lookback window — `mean, std, min, max, slope`
— plus two domain features:
- **`<thermal>__amb_delta`** = signal − ambient temperature. This is **disturbance rejection**: subtract
  the weather so a bearing "running hot" is visible regardless of a cold night or a warm afternoon.
- **`power__curve_resid`** stats — the residual above.

Read the window stats as a hand-built observer: `mean` = operating point, `std` = variability, **`slope`
= least-squares time derivative** — the rate that *leads* the failure. The plot highlights the single
most discriminating feature (typically a gearbox/generator-bearing thermal delta on the failing turbine).

> Talking point: we never ask the model to extrapolate a temperature trend to a trip time. We ask it to
> classify which **regime** the recent window belongs to, and *separately* to regress the time-to-failure
> with an interval. Lookback window = estimator bandwidth (latency ↔ noise), exposed as a sidebar knob.

> Engineering note on leakage: windows are built **per turbine** (never spanning two), and the train/test
> split is **turbine-disjoint** — a failure's pre-failure cluster never straddles train and test. That is
> why the held-out AUC in the next tab is honest rather than memorised.

---

## 3. 🔬 Domain expert tab — *interrogating the inference and whether to trust it*

Four questions a rigorous reviewer asks: *which component, how long, why, and is it in-distribution?*

### Per-component pre-failure risk — *which*
Rather than one binary "fault," we train **one calibrated one-vs-rest classifier per component that has
training failures** (the rest are skipped and recorded — never faked). Each emits a **calibrated**
probability that *that* component fails within the horizon; the aggregate risk is the max, and the
most-likely component is the argmax. Knowing *which* component matters because it picks the action in
the next tab.

The per-component **held-out metrics** table (AUC / accuracy / ECE) is computed on the **turbine-disjoint**
test split — generalisation to an unseen turbine, not in-sample fit.

### RUL + conformal band — *how long*
The remaining-useful-life regressor emits a point estimate **and a prediction interval**. The interval is
**split-conformal**: fit on a proper-training set, then size the half-width from the **calibration
residuals** at level `α` (default `α = 0.1` → a **90 %** target). The band carries a **distribution-free,
finite-sample coverage guarantee** — we *validate* it with empirical coverage.

**The honest UQ point to volunteer:** that guarantee holds only when calibration and deployment data are
**exchangeable**. Under a **turbine-level distribution shift** (train on some turbines, deploy on another)
coverage *degrades* — and the app says so. We therefore validate coverage on a random exchangeable split
(where it hits ~90 %) and keep the turbine-shift caveat visible. For a control engineer this is the
familiar lesson that a prediction interval is only as good as the regime it was identified in.

### SHAP drivers — *why*
Per-component SHAP contributions for the most at-risk window, additive back to the model margin
(`base + Σ contributions = margin`, tested). This is **local sensitivity analysis** of the decision
surface — the engineered states contributing to the residual that fired. On the synthetic fixture the top
drivers are the degrading component's thermal-delta features, which is physically coherent.

### Input drift (PSI) — *in-distribution?*
Per-signal Population Stability Index, reference (training-healthy) vs. live, with the 0.10 / 0.25
thresholds — **covariate shift / model–plant mismatch**. The same NaN-robust estimator as Case A: a dead
or absent sensor neither silently passes nor false-alarms. This feeds the autonomy de-escalation later.

---

## 4. 📊 Decision-maker / System tab — *protective control, the plant, and energy management*

This tab carries Case B's two distinctive acts: a **protective controller** on the asset, and a
**supervisory controller** on the system — both against the same gated, audited spine.

### Autonomy gate timeline — *graded automation over risk-driven dispatch*
Each step over the held-out turbine, coloured by outcome: **green = auto-executed**, **amber = escalated
to a human**, **grey = observe**. The y-axis is the PdM risk driving the dispatch. This is the **staged
autonomy ladder** (Observe → Recommend → Approve → Auto-bounded → Auto) — Sheridan's levels made
operational.

**The failure-handling agent** (the asset act) chooses an action by *urgency*, read from the **RUL
interval's lower bound** — the soonest plausible failure, a deliberately conservative trigger:
- far out → **create work order** (schedule maintenance),
- closer → **derate** (relieve thermal/mechanical load),
- imminent → **curtail** (protective stop).

> The emergent property worth pausing on: a curtailment's production-loss cost (~€25k) **exceeds the
> auto-cost guardrail (€5k)**, so the most disruptive action **escalates to a human on its own** — nobody
> hard-coded "stops need sign-off"; it falls out of the constraint envelope. And **significant input
> drift** (or a **non-finite risk signal**) overrides a would-be auto-execute down to human approval:
> out-of-distribution / bad-signal ⇒ withdraw authority, **fail safe**.

### Dispatch + state-of-charge — *the plant under control*
The dispatch timeline shows **turbine generation, accepted export, battery power (+charge / −discharge),
and curtailment** over the run; the SoC plot shows the battery trajectory with the risk reserve floor.

Under the hood is a genuine **discrete-time co-simulation**:
- **Battery** — SoC dynamics with charge/discharge efficiency and power/SoC limits, a **lumped thermal
  model** (loss heats the cell; Newtonian cooling to ambient), and **temperature-accelerated cycle
  ageing** fading state-of-health toward end-of-life. The terminal identity `power·dt = Δstored + loss`
  holds for any request.
- **Grid** — onshore export with link capacity, **HVDC converter + resistive (I²R) losses**, a grid-code
  **ramp-rate** limit, and **frequency/voltage curtailment** (over-frequency or out-of-band voltage ramps
  the export ceiling to zero). A protective curtailment overrides the ramp-down rate — safety beats
  smoothness.

**The property that makes this trustworthy to a simulation audience:** energy is conserved —
`turbine = delivered_onshore + grid_loss + Δstored + battery_loss + curtailed` for *arbitrary* setpoints,
asserted as a property test over random sweeps. Inputs are validated finite; a parked/motoring turbine
(negative power) is treated as zero generation so the balance stays exact and explicit.

### Energy-management supervisory control — *risk → dispatch*
The **EMS** is the supervisory controller. Baseline: hold export at demand, charging the surplus and
discharging to cover a deficit. The Case-B move is that **PdM risk modulates the dispatch**: as a
component's failure risk rises, the EMS **cuts the export commitment** and **raises a SoC reserve floor**
that limits discharge — *de-risk export*: bank energy now so the grid commitment can be met from storage
if the turbine trips. A large risk-driven curtailment is high-severity, so under bounded autonomy it
escalates to a human; when not approved, a **safe fallback** (hold the previous export steady, bank only
surplus, never discharge) keeps the plant running while a human decides.

### Energy yield, governance & audit
- **Energy-yield breakdown** — where the run's generation went (delivered / net stored / battery & grid
  losses / curtailed), in MWh. The bars sum to generation; that's the conservation law made visual.
- **Governance** — each mechanism mapped to the clauses it supports across **five** frameworks now:
  EU AI Act, NIS2, IEC 62443, **IEC 61400** (wind condition monitoring + protective shutdown), and
  **grid code** (over-frequency response, ramp-rate, voltage range, export availability). The panel shows
  the scope (how many requirements across how many frameworks) and is explicit that IEC 62443 **SR 2.12
  (non-repudiation)** is *deliberately not claimed*.
- **Audit** — one append-only, **hash-chained** log records **both** the PdM actions **and** the EMS
  dispatch decisions, with an integrity badge. Monitoring, prognosis, protection, and energy management
  land in a single tamper-evident chain.

---

## 5. The thread that ties it together

| Loop stage | Tab | Control-systems analogue |
|---|---|---|
| Perceive | Engineer | sensing + power-curve **residual** observer + ambient **disturbance rejection**; `slope` = rate |
| Reason | Domain expert | condition monitoring + **prognostics** (RUL + **conformal PI**) + FDI sensitivity (SHAP) + covariate shift (PSI) |
| Act — asset | Decision-maker | **protective supervisory control**: derate / curtail / work-order under a constraint envelope |
| Act — system | System co-sim | **plant model** (battery ODE + grid constraints) + **energy-management supervisory controller**; PdM risk → dispatch |

The **Live replay** tab is orthogonal to this table: it unrolls the EMS supervisory loop *in time*, so the
room watches risk-driven dispatch and its escalations step through the run before reading the system above.

The one sentence to land: **the prognostic doesn't just raise an alarm — it steers a real plant model
under a guard-railed, audited supervisory controller**, which is what turns "PdM" into "an operational
energy-management agent you can put in the loop."

---

## 6. Honest caveats to keep in your back pocket

State these *before* someone asks:

1. **The synthetic farm is idealised** (injected degradation ramps ⇒ strongly separable). It exists so the
   demo runs with zero download. Real EDP is a near-drop-in: alias the native column names to the canonical
   schema and drop `scada*.parquet` + `logbook*.parquet` into `data/raw_wind/`; the loader names any
   missing columns rather than crashing.
2. **Held-out metrics are turbine-disjoint** (honest generalisation). With real data, include turbines that
   actually have logged failures — the app **warns** if the held-out turbine has none, and flags when only
   one turbine fails (no honest split ⇒ in-sample, stated).
3. **RUL conformal coverage** is validated on an **exchangeable** split (~90 % at α=0.1); under turbine-level
   distribution shift it degrades — surfaced in-app, not hidden.
4. **The battery/grid/EMS are higher-fidelity but reduced-order models** — lumped thermal, an empirical
   power curve, linearised grid-code limits — R/S-labelled synthetic, *not* a validated digital twin.
5. **The audit chain is tamper-evident, not non-repudiating** (no signing yet); IEC 62443 SR 2.12 is
   deliberately unclaimed.
6. **Live replay is a playback**, not a live feed — a deterministic re-run of the recorded dispatch
   decisions at a chosen speed; nothing is recomputed per tick. Real-time ingestion is a clean extension.

---

## 7. Suggested 6-minute live sequence

1. **▶ Live replay** — hit **Play**; let the room watch the gate timeline build and dispatch decisions
   auto-execute / escalate in real time. Pause on a curtailment that escalated to a human. (30 s)
2. **Engineer tab** — point at the pre-failure points *under* the power curve, and the thermal-delta
   `slope`: *"a model-based residual, with the weather subtracted."* (45 s)
3. **Domain expert tab** — which-component risk; then the **RUL conformal band** (*how long, with honest
   coverage*); then SHAP (*why, matches the degraded component*) and PSI (*in-distribution check*). (110 s)
4. **Decision-maker / System** — gate timeline; then **ramp the export demand / a guardrail** and watch the
   dispatch shift; show the **curtailment escalating to a human** on cost. (90 s)
5. **System co-sim** — dispatch + SoC; then the **energy-yield bars summing to generation** (conservation);
   say the EMS *cuts export and banks a reserve when risk rises*. (75 s)
6. **Governance + audit** — five frameworks incl. IEC 61400 + grid code; one chain for PdM **and** dispatch;
   the SR 2.12 honesty. (40 s)
7. Close on the table in §5. (20 s)

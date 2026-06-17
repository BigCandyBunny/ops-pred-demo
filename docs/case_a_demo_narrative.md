# Case A — Demo Narrative

**Predictive Failure Agent for O&G wells (Petrobras 3W dataset)**
*A walkthrough for an audience fluent in steady-state & dynamic process simulation and control systems.*

> Mental model for the room: the app is a **perceive → reason → act** loop, which is just
> **sensing → state inference → supervisory control** wearing ML clothes. It opens on a **live replay**
> that runs that loop forward in time, then three audience tabs observe it at three altitudes — the
> *plant*, the *inference and its trustworthiness*, and the *supervisory authority + economics +
> governance*. Everything analytic lives in a UI-agnostic core (`src/ops_pred/`); the Streamlit view is
> a thin re-skin.

---

## 0. The framing to open with (30 seconds)

A well is a stiff, nonlinear DAE system. "Normal" is a stable operating point; an undesirable event
(severe slugging, flow instability, hydrate, spurious DHSV closure, BSW breakthrough) is a different
attractor — often a **limit cycle** or a drifting setpoint, sometimes reached through an unstable
transient. The 3W labelling encodes exactly this distinction we live by in dynamic simulation:

- `class = 0` — steady normal operating point.
- `class = k` (1–9) — steady-state *fault* regime (the new attractor).
- `class = 100 + k` — the **transient**: the trajectory *en route* to that attractor.

So the model is not "an AI that guesses failures." It is an **event detector / soft sensor** trained to
recognise the signature of a regime change from the measured process variables — and, crucially,
to say *how sure it is*, *why*, and *whether it is still operating inside its validated envelope*.

---

## 1. ▶ Live replay tab — *the loop, running in time*

**What's on screen:** the perceive → reason → act loop **unrolled temporally** — the agent's gated
decisions replayed one window at a time, in order, at a speed you control.

This is the opener: before we dissect *why* the agent fires, the room watches it **work**. Press
**▶ Play** and the **autonomy-gate timeline** builds up point-by-point as the agent steps across the
instance; a running tally counts **auto-executed / escalated / observed**; and the panel calls out the
current window's **P(fault)**, the **gate outcome**, and a one-line summary. **Pause**, **Restart**, and
a **speed** slider are the transport controls.

**Control-systems reading:** this is a **closed-loop trace** of the supervisory controller — the same
finite run the Decision-maker tab shows as a static gate timeline, but stepped through in time so you
*see* authority being granted or withdrawn decision-by-decision. It makes the staged-autonomy ladder
legible as behaviour, not just a scatter plot.

> Honest note to volunteer: this is a **deterministic replay of a recorded run** at a chosen playback
> speed — a time-series *playback*, not a live data feed (real-time ingestion is a natural extension, not
> what this is). Nothing is recomputed per tick: the agent already ran; we are unrolling its decisions.

> Live demo move: start on Play to hook the room, then **pause on the first amber point** and jump to the
> Domain-expert tab to answer "why did that one escalate?" — the replay motivates every later tab.

---

## 2. 🛠 Engineer tab — *observing the plant*

**What's on screen:** the instrumented process variables over time, and the engineered feature that
carries the most discriminating information.

### Sensor stream
Eight instrumented variables — downhole and choke-region **pressures** (`P-PDG`, `P-TPT`,
`P-MON-CKP`, `P-JUS-CKGL`), **temperatures** (`T-TPT`, `T-JUS-CKP`, `T-JUS-CKGL`), and **gas-lift
rate** (`QGL`) — plotted as a normalised (z-scored) multivariate stream. The shaded bands are the
ground-truth regime labels: **amber = transient** (`100+k`), **red = steady fault** (`k`).

**What we observe, and the control-systems reading:**
- The normal segment is a noisy steady state — a stationary stochastic process around an operating point.
- The amber band is the **transient excursion**: the trajectory leaving the normal basin. This is where
  the rate information lives.
- The red band is the **new regime**. For severe slugging (class 3, the default) you can read the
  pressure/`QGL` signature as a growing **limit-cycle oscillation** plus a mean shift — exactly the
  density-wave instability you'd see in a transient riser simulation.

> Talking point: *we are not asking the model to extrapolate a trend line; we are asking it to
> classify which dynamical regime the recent window belongs to.* That reframes "prediction" as
> **regime identification**, which is far more defensible to a control engineer.

### Feature trend
The model does not see raw samples; it sees **windowed statistics** per sensor over a lookback
window — `mean, std, min, max, slope`. Read these as a hand-built observer:
- `mean` → operating-point estimate.
- `std` → oscillation amplitude / variance (the slugging fingerprint).
- `slope` → least-squares **time derivative** over the window — the rate-of-change that leads the
  steady fault. This is the feature most analogous to a residual-rate in a model-based FDI scheme.

The plot highlights the single most informative feature (typically `QGL__std` or `QGL__max` on this
fixture) so the audience sees the variable the classifier is actually leaning on, with the fault
regions shaded for context.

> Talking point: the lookback window is the only real hyperparameter of the "observer." Widen it in
> the sidebar and you trade detection latency for noise rejection — the classic estimator bandwidth
> trade-off, made tangible.

---

## 3. 🔬 Domain expert tab — *interrogating the inference and whether to trust it*

This tab is the heart of the "trusted" claim. Three questions a rigorous reviewer always asks:
*why did it fire, is its confidence honest, and is it still in-distribution?*

### SHAP drivers — *why*
A horizontal bar chart of the per-feature contributions for the most fault-confident window, in the
model's log-odds (margin) space. Red bars push toward "fault," blue toward "normal," and they are
**additive**: `base value + Σ contributions = the model's margin` (we test this identity directly).

The control-systems reading: this is **local sensitivity analysis** of the decision surface — the
contribution of each engineered state to the residual that triggered the alarm. On this fixture the
top drivers are `QGL__std` and `QGL__max`, which is physically coherent: the injected slugging
fingerprint perturbs gas-lift variability hardest. Explanations that match the physics are how you
earn trust from a domain expert.

### Reliability (calibration) curve — *is the confidence honest*
Predicted confidence (x) vs. empirical frequency (y), against the 45° perfect-calibration line. A raw
classifier score of 0.8 rarely means "right 80% of the time"; we apply **temperature scaling** (a
one-parameter logistic recalibration, `p = σ(z/T)`) fit on a held-out split, and report **Expected
Calibration Error (ECE)** as the headline metric.

The reading for this audience: this is **uncertainty quantification** done honestly — the same instinct
as reporting calibrated probabilistic forecasts rather than bare point estimates from a simulation.
A calibrated probability is what makes the downstream **guardrail** (`confidence ≥ min_confidence`)
meaningful rather than theatre.

> Honest caveat to volunteer (it builds credibility): the *synthetic* fixture is almost linearly
> separable, so the optimiser drives `T` toward the low end and ECE is near-zero — flattering, but not
> representative. On real, noisy 3W data `T` lands in a normal range; the machinery (and a boundary
> warning if calibration can't fully correct an overconfident model) is what matters, not the demo's
> 0.99 AUC.

### Input drift (PSI) — *is it still in-distribution*
Per-sensor **Population Stability Index**: the reference (training) distribution vs. the live window,
binned on reference quantiles, with the industry 0.10 / 0.25 thresholds drawn in. This is precisely
**covariate shift / model–plant mismatch** detection — the data-driven analogue of asking "has the
operating point left the region where my linearised model is valid?"

> Talking point: a model is only trustworthy inside the envelope it was identified on. PSI is the
> trip-wire that says "the plant has moved; stop trusting the inference." It is also what feeds the
> autonomy de-escalation you'll see in the next tab. (Engineering note: the drift estimator is
> NaN-robust — real wells with a dead or absent sensor neither silently pass nor false-alarm.)

---

## 4. 📊 Decision-maker tab — *supervisory authority, economics, governance*

### Autonomy gate timeline — *graded automation*
Each decision over the run, coloured by outcome: **green = auto-executed within guardrails**,
**amber = escalated to a human**, **grey = observe-only**. This is a **staged autonomy ladder**
(Observe → Recommend → Approve → Auto-bounded → Auto) — i.e. Sheridan's levels of automation made
operational, with the authority allocation chosen explicitly rather than implicitly.

The guardrails are a **constraint envelope / interlock layer**: an action auto-executes only if
`confidence ≥ min`, `severity ≤ max`, cost `≤ ceiling`, and (optionally) it is reversible. Anything
outside the envelope is escalated, with the violated constraint named. And — the part this audience
will appreciate — **significant input drift overrides a would-be auto-execute down to human approval**:
out-of-distribution ⇒ withdraw authority. That is a closed loop between the monitoring layer and the
control-authority layer.

> Live demo move: in the sidebar set **Max auto severity = 3** (or **Autonomy = RECOMMEND**) and watch
> green flip to amber. You are tuning the human-in-the-loop boundary in real time — the supervisory
> control design decision, exposed as a knob.

### Before/after ROI — *the objective function*
A transparent reactive-vs-predictive what-if: run-to-failure downtime vs. predictive maintenance that
catches a fraction of events early (shorter planned outage) at the cost of some false alarms. Drag the
sidebar assumptions (events/yr, €/h downtime, detection rate, false-alarm cost) and the savings
recompute live. It is deliberately a **model**, not a measurement — say so; this audience respects a
clearly-stated assumption set far more than a hard-coded headline number.

### Governance & audit — *V&V, provenance, traceability*
- **Governance** maps each trust mechanism to the specific EU AI Act / NIS2 / IEC 62443 clauses it
  supports, with a coverage bar — the conformance evidence a regulated operator must produce.
- **Audit trail** is an append-only, **hash-chained** log of every decision, with an integrity badge.
  It detects mutation, reordering, and deletion; trailing truncation is detectable against an external
  anchor. We are explicit that an *unkeyed* chain is "tamper-evident given a trusted writer," **not**
  cryptographic non-repudiation — that honesty is itself the point in front of an auditor.

> Talking point: this is the provenance/traceability layer any large-scale simulation pipeline needs
> for V&V — reproducible inputs, recorded decisions, and a mapping from mechanism to requirement.

---

## 5. The thread that ties the tabs together

| Loop stage | Tab | Control-systems analogue |
|---|---|---|
| Perceive | Engineer | sensing + observer features (mean/std/**slope**) |
| Reason | Domain expert | state inference + **UQ** (calibration) + **FDI sensitivity** (SHAP) + **model–plant mismatch** (PSI) |
| Act | Decision-maker | **supervisory control** with a constraint envelope, an economic objective, and traceability |

The **Live replay** tab is orthogonal to this table: it unrolls the whole loop *in time*, so the room
watches perceive → reason → act step through the run before reading it at the three altitudes above.

The one sentence to land: **every number the agent surfaces is accompanied by its uncertainty, its
explanation, its in-distribution check, and a recorded, guard-railed decision** — which is what turns
"a model that predicts failures" into "an operational agent you can put in the loop."

---

## 6. Honest caveats to keep in your back pocket

State these *before* someone asks — it is how you keep a technical room on your side:

1. **The synthetic fixture is idealised** (near-separable ⇒ AUC ≈ 1.0, ECE ≈ 0). It exists so the demo
   runs with zero data download; it is not a benchmark. Dropping real 3W parquet into `data/raw/` is a
   zero-code-change swap (the sidebar flips to `Data source: real`).
2. **Metrics shown are in-sample** for the demo. Real evaluation uses held-out wells/instances.
3. **ROI is a what-if model**, driven by the sidebar assumptions — not measured savings.
4. **The audit chain is tamper-evident, not non-repudiating** (no signing yet). We deliberately do not
   over-claim the IEC 62443 non-repudiation control.
5. **Binary fault/normal** here; multi-class event typing (which of the 9) and remaining-useful-life
   estimation are natural, already-scaffolded extensions.
6. **Live replay is a playback**, not a live feed — a deterministic re-run of recorded decisions at a
   chosen speed; nothing is recomputed per tick. Real-time ingestion is a clean extension.

---

## 7. Suggested 5-minute live sequence

1. **▶ Live replay** — hit **Play**; let the room watch the gate timeline build and decisions
   auto-execute / escalate in real time. Pause on the first escalation as the hook. (30 s)
2. **Engineer tab** — point at the shaded transient→fault and the `slope`/`std` feature: *"regime
   identification, not trend extrapolation."* (45 s)
3. **Domain expert tab** — SHAP (*why* — and it matches the physics), then calibration (*honest
   confidence*), then PSI (*model–plant mismatch trip-wire*). (90 s)
4. **Decision-maker tab** — gate timeline; then **change a guardrail in the sidebar** and watch
   authority withdraw; then **bump a drift scenario** and show the auto→human override. (90 s)
5. **ROI + governance/audit** — tune one ROI assumption live; show the integrity badge and the
   conformance coverage. (60 s)
6. Close on the table in §5. (15 s)

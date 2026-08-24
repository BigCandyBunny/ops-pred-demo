# ops-pred-demo — Trusted Operational AI for Predictive Maintenance

**A predictive-maintenance model is the easy part. Being allowed to act on it is the hard part.**

An operations manager who wants a model to touch a real maintenance decision has to answer questions
the model itself does not: How confident is it, in numbers an engineer will accept? Why this call, on
this asset, today? What happens when the incoming data stops looking like the training data? Who
approved the action, and can that record survive being questioned a year later? Under the EU AI Act,
NIS2 and IEC 62443, those answers are not documentation you write afterwards — they are properties the
system has to have while it runs.

Most predictive-maintenance demonstrators show the prediction and stop. This one shows the prediction
**and everything that has to sit around it** before an operator is permitted to act: calibrated
confidence, per-decision explanations, drift monitoring, a staged human-oversight ladder, and a
tamper-evident audit trail — on two real industrial cases, running on your laptop in about five
minutes.

<!-- SCREENSHOT: the three audience tabs of Case A, side by side. See "Screenshot" in CONTRIBUTING notes. -->

## Run it in 5 minutes

No Python, no data, no configuration. The image bundles both cases and starts on synthetic data.

```bash
git clone https://github.com/BigCandyBunny/ops-pred-demo.git
cd ops-pred-demo
docker compose up
```

Open **http://localhost:8501**. Pick a case in the left sidebar. Nothing else to install.

To build from source instead of pulling the published image, use `docker compose up --build`.
`docker compose down` stops and removes it.

> The app binds `0.0.0.0` with no authentication. Keep the port on a trusted network; put a reverse
> proxy with auth and TLS in front of anything internet-facing.

## The two cases

**Case A — Oil & gas wells.** Undesirable-event detection on the Petrobras
[3W dataset](https://github.com/petrobras/3W), the public benchmark for offshore well failure modes.
A gated agent watches eight instrumented sensors, raises a fault probability, and either observes,
recommends, escalates for approval, or acts — depending on where you set the autonomy level.

**Case B — Offshore wind.** A Hywind Tampen-style floating wind scenario on EDP
[open SCADA data](https://www.edp.com/en/innovation/open-data): per-component pre-failure
classification with conformal remaining-useful-life intervals, a gated failure-handling agent, and a
battery-plus-grid co-simulation under a gated energy-management controller.

## What you are actually looking at

Each case opens with a **live replay** — the agent's run played back one decision per tick, with the
autonomy-gate timeline and the execute / escalate / observe tallies growing as it goes — and three
tabs written for three different people in the room:

| Tab | For | Answers |
| --- | --- | --- |
| **Engineer** | the person who has to trust the model | calibration curves, ECE, prediction intervals, drift |
| **Domain expert** | the person who knows the asset | which signals drove this call, on this asset, at this moment |
| **Decision-maker** | the person who signs off | what it would cost, what it would save, and under whose authority it acted |

The sidebar drives autonomy level, guardrails, fault threshold and ROI assumptions **live**, so the
question "what if we only let it recommend?" is answered by moving a control, not by rebuilding.

## The trust layer

Both cases share one instrumented core, and this is the part that is not standard in a PdM demo:

- **Staged autonomy ladder** — Observe → Recommend → Approve → Auto-bounded → Auto. The gate is
  explicit and set at runtime, not buried in a threshold.
- **Calibrated confidence** — temperature scaling with reliability curves and ECE, plus prediction
  intervals. A stated 80% means 80%.
- **Explanations** — SHAP attributions per decision, so "why this asset, why now" has an answer.
- **Drift monitoring** — PSI on the inputs, because a model is only as valid as the data it is still
  being fed.
- **Tamper-evident audit trail** — an append-only hash chain. Mutation, reordering, mid-chain deletion
  and truncation are all detectable against an external anchor.
- **Governance mapping** — each of the above mapped to the specific EU AI Act, NIS2 and IEC 62443
  clauses it addresses.

## What this is not

Stated plainly, because an industrial buyer will find these anyway and would rather be told:

- The synthetic fixtures are deliberately separable, so the headline metrics (AUC ≈ 1.0) are
  optimistic and in-sample. They demonstrate the machinery, not benchmark performance. Point it at the
  real 3W and EDP data — both supported, no code change — for honest numbers.
- The audit trail is an unkeyed hash chain: tamper-**evident** given a trusted writer, not
  cryptographic non-repudiation. Signed entries would be the next step.
- The ROI figures are a transparent what-if driven by the sidebar assumptions, not measured savings.
- Mapping to a regulation is not a conformity assessment. This shows the controls a high-risk system
  needs; it does not certify anyone's deployment.

## Using your own data

Both cases run on synthetic data by default and switch to real data by dropping files in — the sidebar
then reads `Data source: real`.

- **Case A**: 3W parquet instances under `data/raw/<class>/<instance>.parquet`. The loader normalises
  to the schema and tolerates a datetime index, missing sensor columns and NaN values.
- **Case B**: 10-minute SCADA as `data/raw_wind/scada*.parquet` plus `logbook*.parquet`. EDP's native
  column names must be aliased to the canonical schema first; an un-aliased file raises an error naming
  exactly which columns are missing.

Neither dataset is committed — both directories are gitignored.

## Architecture

UI-agnostic core. All analytics, models, the agentic loop and the trust instrumentation are plain
Python returning data structures and Plotly figures. The UI is a thin view over that core, so
replacing Streamlit with Dash is a re-skin rather than a rewrite.

```
src/ops_pred/
  trust/          autonomy · audit · uncertainty · drift · governance · explain
  case_a_wells/   schema · synthetic · data · features · model · agent · figures · roi · pipeline
  case_b_wind/    the same, plus battery · grid · system co-sim · ems
  common/         the trust-instrumented predictor shared by both cases
apps/ pages/      thin Streamlit views, one per case
tests/            pytest, test-first
```

Running it natively instead of in Docker needs Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --frozen --extra dev
uv run streamlit run app.py
uv run pytest
```

## Provenance and licence

Built by [just Results Consulting](https://justresults.no) — Leif Næss, whose work in process and
energy operations goes back to the Oseberg training simulator. The cases use public datasets
(Petrobras 3W, EDP Open Data) and synthetic generators; no operator data is included.

Licensed under [Apache-2.0](LICENSE) — including the express patent grant in section 3.

The development repository, with the full commit history and the `make check` gate, is
[BigCandyBunny/ops-pred](https://github.com/BigCandyBunny/ops-pred). This repository is the runnable
distribution.

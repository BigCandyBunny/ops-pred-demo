# ops-pred-demo — Trusted Operational AI & Predictive Maintenance

**This is the runnable demo distribution**: a Docker image of the two cases, meant to be
pulled and run on a laptop. The development repo is `BigCandyBunny/ops-pred`, which carries
the granular history and the `make check` gate; this repo is a snapshot of it plus the
Live Replay streaming mode and the GHCR publishing workflow.

Two case applications for the **"Trusted Operational AI & Predictive Maintenance"** workshop.
The theme is *trustworthy* operational AI: every prediction is calibrated, explained, drift-monitored,
gated by a staged human-oversight ladder, and written to a tamper-evident audit trail — mapped to
EU AI Act / NIS2 / IEC 62443 requirements.

- **Case A — Predictive Failure Agent (O&G wells)** on the Petrobras **3W** dataset. *(complete)*
- **Case B — Offshore-wind energy system** (Hywind Tampen scenario): PdM (per-component
  pre-failure classifier + conformal RUL), a gated failure-handling agent, and a
  higher-fidelity battery + grid co-simulation under a gated energy-management controller. *(complete)*

## Architecture principle

UI-agnostic core. All analytics, models, the agentic loop, and the trust instrumentation live in
`src/ops_pred/**` as plain Python that returns data structures and **Plotly figures**. The UI
(Streamlit now, Plotly Dash later) is a thin view over that core — swapping it is a re-skin, not a rewrite.

```
src/ops_pred/
  trust/          # shared trust layer (both cases)
    autonomy.py     staged autonomy ladder: Observe→Recommend→Approve→Auto-bounded→Auto
    audit.py        append-only, hash-chained audit trail (tamper-evident)
    uncertainty.py  temperature calibration + reliability/ECE + prediction intervals
    drift.py        PSI input-drift monitoring
    governance.py   EU AI Act / NIS2 / IEC 62443 conformance mapping
    explain.py      SHAP explanation wrappers
  case_a_wells/   # Case A core: schema, synthetic, data, features, model, agent, figures, roi, pipeline
  case_b_wind/    # Case B core: + battery, grid, system co-sim, ems (energy management)
  common/         # shared trust-instrumented predictor (both cases)
app.py            # multipage home (workshop landing)
pages/            # Case A / Case B as navigable Streamlit pages
apps/             # thin Streamlit views: case_a.render() / case_b.render() (Dash-swappable)
tests/            # pytest, TDD-first
```

## Prerequisites

- Python ≥ 3.13
- [uv](https://docs.astral.sh/uv/) for environment & dependency management (this project is **uv-only**)

## Quickstart

```bash
uv sync --frozen                # install pinned deps from uv.lock
uv run streamlit run app.py     # launch the workshop — both cases in the sidebar (Pages)
uv run pytest -q                # run the test suite
```

`app.py` is the home page; **Case A** and **Case B** appear as pages in the left sidebar.
(A single case can also be run on its own, e.g. `uv run streamlit run apps/case_a.py`.)

The Case A app opens with a **▶ Live replay** tab plus three audience tabs — **Engineer**,
**Domain expert**, **Decision-maker** — and a sidebar to drive the autonomy level, guardrails,
fault threshold, and ROI assumptions live. **Live replay** streams the gated agent's run back
one decision per tick (Play / Pause / Restart + a speed slider), with the autonomy-gate timeline
and exec/escalate/observe tallies growing live. It is a playback of a finite recorded run, not a
live data feed.

## Run with Docker

No local Python/uv needed — the image bundles both cases and runs on synthetic data out of the box.

```bash
docker compose up --build          # build + run, then open http://localhost:8501
```

Or pull the published image (GitHub Container Registry) and run without building:

```bash
IMAGE=ghcr.io/bigcandybunny/ops-pred-demo:latest docker compose up
```

The container serves Streamlit on port **8501**, runs as a non-root user, and exposes a
`/_stcore/health` healthcheck. To use **real** data, uncomment the `volumes:` block in
`docker-compose.yml` to mount `data/raw/` (3W) and/or `data/raw_wind/` (EDP) read-only.

> The app binds `0.0.0.0` with no authentication. Only publish the port on trusted
> networks; front it with a reverse proxy (auth/TLS) for anything internet-facing.

### Publishing the image

```bash
echo $CR_PAT | docker login ghcr.io -u BigCandyBunny --password-stdin   # PAT: write:packages
IMAGE=ghcr.io/bigcandybunny/ops-pred-demo
docker build -t $IMAGE:$(git rev-parse --short HEAD) -t $IMAGE:latest .
docker push $IMAGE:$(git rev-parse --short HEAD) && docker push $IMAGE:latest
```

## Data

Case A runs **with or without** the real dataset:

- **No data present →** the app generates a deterministic **synthetic** 3W-shaped fixture so everything
  is demoable immediately. The sidebar shows `Data source: synthetic`.
- **Real data →** drop 3W parquet instances under `data/raw/` in the dataset's
  `data/raw/<class>/<instance>.parquet` layout. The loader normalises them to the schema
  (timestamp, the 8 instrumented sensors, integer `class`) and tolerates a datetime index,
  missing sensor columns, and NaN sensor/label values. No code change needed — the sidebar then
  shows `Data source: real`.

The real 3W dataset (Petrobras) is large and **not** committed; `data/raw/` is gitignored.
Refs: [petrobras/3W](https://github.com/petrobras/3W), [3W Dataset 2.0.0 (arXiv:2507.01048)](https://arxiv.org/abs/2507.01048).

Case B runs the same way:

- **No data present →** a deterministic **synthetic** wind farm (4 turbines, injected
  component degradation + a failure logbook) so the demo runs immediately (`Data source: synthetic`).
- **Real data →** drop canonical-column parquet under `data/raw_wind/` as `scada*.parquet`
  (10-min SCADA) plus a `logbook*.parquet` (failure-start timestamps per component). EDP's
  native column names **must be aliased first** to the canonical schema — `timestamp`,
  `turbine_id`, and the curated signals (`wind_speed`, `power`, `rotor_rpm`,
  `gearbox_oil_temp`, … see `ops_pred.case_b_wind.schema.REQUIRED_COLUMNS`). Loading an
  un-aliased file raises a clear error naming the missing columns. For honest held-out PdM
  metrics, include turbines whose logbook actually contains failures.

The EDP Open Data is **not** committed; `data/raw_wind/` is gitignored.
Refs: [EDP Open Data](https://www.edp.com/en/innovation/open-data), OpenWindSCADA.

## Startup commands

| Goal | Command |
| --- | --- |
| Native dev (no Docker) | `uv run streamlit run app.py` |
| Build image + run (foreground) | `docker compose up --build` |
| Run detached (background) | `docker compose up -d` |
| Stop & remove | `docker compose down` |
| Tail logs | `docker compose logs -f` |

The app serves at **http://localhost:8501** on synthetic data out of the box; pick a case from
the sidebar (Pages). See [Run with Docker](#run-with-docker) for image build/pull details.

## Notes & limitations

- The synthetic fixture is intentionally separable, so demo metrics (AUC ≈ 1.0) are optimistic and
  in-sample; treat them as illustrative, not benchmark numbers.
- The audit trail is an unkeyed hash chain: **tamper-evident given a trusted writer** (detects
  mutation, reordering, mid-chain deletion, and trailing truncation against an external anchor).
  It does **not** provide cryptographic non-repudiation — that would require signed entries.
- ROI figures are a transparent what-if driven by the sidebar assumptions, not measured savings.

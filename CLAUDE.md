# CLAUDE — pred-mntnc (`ops-pred`)

**Project**: Trusted Operational AI & Predictive Maintenance — two workshop case apps where every
prediction is calibrated, explained, drift-monitored, gated by a human-oversight ladder, and written
to a tamper-evident audit trail. **Updated**: 2026-07-31

@~/.claude/house/python.md
@~/.claude/house/verification.md
@~/.claude/house/git.md

The house rules above are the common denominator across every repo of mine — one canonical copy each,
imported, never pasted. Everything below is **specific to this repo** and *adds* to them, except §0,
which says out loud where it deviates, because CLAUDE.md files are concatenated with no override
resolution.

Not imported, deliberately: `house/typescript.md` (the UI is Streamlit, no Vue/TS),
`house/data.md` (that is trade-flow's market lake; this repo carries its own datasets),
`house/sdd.md` (no `specs/` — `PLAN.md` and `docs/` hold the plan), `house/enforcement.md` (no
`.claude/guard.toml`).

## 0. Deviations from the house rules

- **Overrides `house/python.md`: the quality gate here is `pytest` only.** `pyproject.toml`
  configures neither `ruff` nor `pyright` — the house trio is a duo in this repo. Treat that as
  **debt, not licence**: write to the house style anyway (88 cols, type hints, Google docstrings), and
  adopting `ruff` + `pyright` is a welcome change rather than a deviation to defend. Nothing here
  makes them hard; they simply were never wired.
- **Overrides `house/python.md`: tests live under `tests/`, mirroring the package** —
  `tests/{case_a_wells,case_b_wind,common,trust}/` — not as siblings beside each module. Keep new
  tests in the mirror, not beside the code, so the two conventions do not interleave.

## 1. What this repo is — and is not

Two **case applications** for a workshop on trustworthy operational AI:

- **Case A — Predictive Failure Agent** for O&G wells, on the Petrobras **3W** dataset.
- **Case B — Offshore-wind energy system** (Hywind Tampen scenario): a per-component pre-failure
  classifier plus conformal RUL, a gated failure-handling agent, and a battery + grid co-simulation
  under a gated energy-management controller.

Both are **complete**. This is demonstration and teaching material with real analytics behind it —
not a production service, and not connected to any live plant, well or turbine. The regulatory
mapping (EU AI Act, NIS2, IEC 62443) is the point of the exercise, so claims made in the UI about
calibration, drift or oversight must stay true to what the code actually does.

## 2. The architecture principle — UI-agnostic core

**All analytics, models, the agentic loop and the trust instrumentation live in `src/ops_pred/**` as
plain Python that returns data structures and Plotly figures.** The Streamlit UI is a thin view over
that core; swapping it for Dash later must be a re-skin, not a rewrite.

That makes the rule concrete: **nothing in `app.py`, `pages/` or `apps/` may hold logic worth
testing.** If a page needs a computation, it belongs in `src/ops_pred/` with a test in the mirror —
this is `house/python.md`'s testable-seam rule, and it is the whole reason the layout looks like this.

## 3. Layout

```text
app.py                  Streamlit multipage entry (the home page)
pages/                  the case pages that appear in the sidebar
apps/                   single-case entry points (e.g. apps/case_a.py)
src/ops_pred/
├── case_a_wells/       O&G predictive maintenance
├── case_b_wind/        offshore-wind PdM, RUL, co-simulation
├── common/             shared analytics, incl. the Live Replay streaming logic
└── trust/              calibration, explanation, drift, oversight ladder, audit trail
tests/                  29 files, mirroring the package
docs/                   demo narratives, slide outlines, regulatory signals
deploy: Dockerfile + docker-compose.yml, image published to GHCR by GitHub Actions
```

## 4. Commands

```bash
uv sync --frozen                     # pinned deps from uv.lock — uv only, never pip
uv run streamlit run app.py          # both cases, in the sidebar
uv run streamlit run apps/case_a.py  # one case on its own
uv run --frozen pytest -q            # testpaths and -q come from pyproject
docker compose up --build            # no local Python needed; synthetic data out of the box
```

Python **3.13** (`requires-python = ">=3.13"`). Packaged with hatchling from `src/ops_pred`.

## 5. What to be careful with

- **The trust story is the product.** A change that makes a prediction less calibrated, drops a drift
  check, or bypasses the oversight gate breaks the thing being demonstrated, even if the app still
  runs. Say so rather than quietly relaxing it.
- **Synthetic data must stay obviously synthetic.** The Docker path runs on generated data so the
  demo works anywhere; do not let generated values leak into anything presented as measurement from
  the 3W dataset or an EDP/OpenWindSCADA source.
- **`main` is the working branch** and history is a plain linear series of feature commits. Branch
  before anything substantial (`house/git.md`), and keep the workshop demo runnable at every commit —
  it is shown live.

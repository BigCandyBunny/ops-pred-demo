# syntax=docker/dockerfile:1.7
# Multipage Streamlit app (Case A + Case B + home) — Trusted Operational AI / PdM.
# Multi-stage: uv resolves+installs into a venv (deps layer cached separately from
# source), then a slim runtime carries only the venv + app code, run as non-root.

# ----------------------------------------------------------------- builder
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# 1) Deps only — cached as long as pyproject.toml/uv.lock are unchanged.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

# 2) App source + install the project itself (regular, not dev).
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ----------------------------------------------------------------- runtime
FROM python:3.13-slim-bookworm AS runtime

# libgomp1: OpenMP runtime required by xgboost. curl: container HEALTHCHECK.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

# Bring over the resolved venv + app (the venv's editable .pth points at /app/src,
# which lands at the same path here, so `import ops_pred` resolves).
COPY --from=builder --chown=appuser:appuser /app /app

ENV PATH="/app/.venv/bin:${PATH}" \
    HOME=/home/appuser \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

USER appuser
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py"]

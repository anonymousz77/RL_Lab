# CPU image for reproducing runs and the report. GPU users: see README (CUDA torch wheel).
FROM python:3.11-slim-bookworm AS base
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    RL_LAB_RUNS=/work/runs RL_LAB_CACHE=/work/llm_cache.sqlite
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
COPY configs ./configs
RUN uv sync --locked --no-dev
RUN useradd --create-home --uid 10001 rl && mkdir -p /work && chown rl /work
USER rl
ENTRYPOINT ["/app/.venv/bin/rl-lab"]
CMD ["--help"]

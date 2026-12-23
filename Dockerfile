# EvalLab image: one image, two entrypoints (API and UI) selected in compose.yaml.
# Dependencies are installed from uv.lock exactly; the image runs as a non-root user.
FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Dependency layer first (cached unless the lockfile changes).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra ui --no-install-project

COPY src ./src
COPY configs ./configs
COPY prompts ./prompts
COPY data ./data
COPY ui ./ui
RUN uv sync --locked --no-dev --extra ui

RUN useradd --create-home --uid 10001 evallab \
    && mkdir -p /app/runtime && chown evallab:evallab /app/runtime
USER evallab

ENV EVALLAB_API_HOST=0.0.0.0 \
    EVALLAB_RUNTIME_DIR=/app/runtime

EXPOSE 8109 8509

# Readiness, not just liveness: /readyz checks dataset hashes, the store and configs.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8109/readyz', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "evallab.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8109"]

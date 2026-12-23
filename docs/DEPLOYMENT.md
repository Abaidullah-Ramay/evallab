# Deployment and operations

> **Status: not deployed.** The source is on GitHub, but EvalLab has been run only locally (uv) and as a local Docker Compose
> stack on loopback ports. It has not been deployed to any hosted environment.

## Requirements

| | |
|---|---|
| Runtime | Python 3.12 with [uv](https://docs.astral.sh/uv/) 0.13+, **or** Docker with Compose v2 |
| CPU / memory | Not benchmarked. Fixture mode runs comfortably on a laptop; a 50-example fixture run takes well under a second. |
| Disk | `runtime/`: grows with each run (one directory of JSON/JSONL per run) |
| Network | None in fixture mode. Live mode: outbound HTTPS to `api.anthropic.com` only. |
| Ports | API 8109, UI 8509 (configurable) |

## Configuration

All settings are environment variables. They are listed with defaults in
[`.env.example`](../.env.example). The ones that matter in operation:

| Variable | Default | Notes |
|---|---|---|
| `EVALLAB_API_HOST` / `EVALLAB_API_PORT` | `127.0.0.1` / `8109` | The container image sets host `0.0.0.0`; compose publishes on `127.0.0.1` only |
| `EVALLAB_API_URL` | `http://127.0.0.1:8109` | Used by the UI |
| `EVALLAB_RUNTIME_DIR` | `./runtime` | Run artifacts and SQLite index. Persist this. |
| `EVALLAB_LIVE_ENABLED` | `false` | Must be `true` before any paid call is allowed |
| `ANTHROPIC_API_KEY` | unset | Or use an `ant auth login` profile. Inject from a secret store; never bake it into an image. |
| `EVALLAB_LIVE_BUDGET_USD`, `..._MAX_EXAMPLES`, `..._MAX_TOKENS`, `..._MAX_CONCURRENCY`, `..._TIMEOUT_S`, `..._MAX_RETRIES`, `EVALLAB_RUN_DEADLINE_S` | 1.00, 20, 2048, 4, 60, 2, 900 | Per-run guardrails |

## Run locally (uv)

```bash
make install        # uv sync --extra ui --locked
make api            # terminal 1: http://127.0.0.1:8109  (OpenAPI at /docs)
make ui             # terminal 2: http://127.0.0.1:8509
```

## Run with Docker Compose (verified locally)

```bash
docker compose up --build -d
docker compose ps                       # both services should report "healthy"
curl -s http://127.0.0.1:8109/readyz    # {"status":"ready","checks":{...}}
docker compose down                     # add -v to also delete the runtime volume
```

* One image (`evallab:local`) serves both services. It is installed from `uv.lock` with
  `--locked`, runs as the non-root user `evallab` (uid 10001), and contains no `.env` or
  runtime data (see `.dockerignore`).
* Run artifacts live in the named volume `evallab-runtime`.
* To pass a key for live mode, export `ANTHROPIC_API_KEY` and `EVALLAB_LIVE_ENABLED=true` in
  your shell before running `docker compose up`. Compose forwards them; the image never stores
  them.

## Health and readiness

| Probe | Meaning | Use as |
|---|---|---|
| `GET /healthz` → 200 | Process is serving HTTP | liveness |
| `GET /readyz` → 200 / 503 | Dataset hashes verify, store answers, configs load | readiness, and the Docker `HEALTHCHECK` |
| UI `GET /_stcore/health` | Streamlit server up | UI liveness |

At startup, any run still marked `running` from a previous process is marked `interrupted`.
Restarting the process therefore never leaves runs that look like they are still active.

## Before exposing beyond loopback

The API has **no authentication** and can start runs. Before you put it on a shared network:

1. Put it behind an authenticating reverse proxy, or add auth to the app.
2. Keep `EVALLAB_LIVE_ENABLED=false` unless the network is trusted. With live mode on, anyone
   who can reach the API can spend money, up to the per-run budget, once per run.
3. Terminate TLS at the proxy.
4. Keep `EVALLAB_MAX_PARALLEL_RUNS=1` or raise it deliberately.

## Upgrades and rollback

* **Code/image:** tag images by version (`evallab:0.1.0`). To roll back, redeploy the previous
  tag. Run artifacts are immutable JSON/JSONL and the SQLite schema is created idempotently on
  start. No migrations exist yet.
* **Configs and prompts** are versioned files hashed into each run's provenance. Rolling back a
  pipeline means restoring the file. Old runs keep their recorded hash, so comparisons across
  versions remain traceable.
* **Dataset:** a new dataset version goes in a new directory (`v2/`). Never edit `v1/` in place.
  The loader would reject the hash mismatch anyway.

## Backups

Back up `EVALLAB_RUNTIME_DIR` (or the `evallab-runtime` volume). The `runs/` directories are
the source of truth, and the SQLite file is an index of them.

## CI

`.github/workflows/ci.yml` runs on push and pull request: locked install, dataset check, ruff,
mypy, pytest (the live test skips), the fixture demo gate, the API smoke against a real server,
and a Docker build. It makes no paid or external model calls and needs no secrets. Both jobs passed on
the first GitHub run (2026-12-23).

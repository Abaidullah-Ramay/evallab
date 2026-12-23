# EvalLab: LLM Evaluation & Regression Workbench

Run reproducible evaluations of an LLM pipeline, compare a candidate configuration with a
baseline example by example, and **block regressions with a CI-friendly gate**. Gated
regressions include format breaks, invalid citations, accuracy drops, and following injected
instructions.

EvalLab evaluates a small, self-contained workload: grounded FAQ answering with citations and
support-ticket field extraction over a **fictional** help center ("Quillstone"). The workload
is small enough to understand completely, which makes the evaluation itself testable.

> **Fixture vs. live.** By default, every run uses a deterministic **simulated model**. It
> needs no API key, makes no network calls, and is labeled `FIXTURE` everywhere. Its numbers
> show that the workbench works; they are **not** LLM quality. A real Anthropic adapter is
> implemented and contract-tested, but **no live run has been made yet** (see
> [Live mode](#live-mode-anthropic)).

![Compare & gate: the intentionally regressed candidate is blocked by three gate checks](docs/screenshots/compare-gate-fail.png)

## What it does

* **Versioned, hash-verified dataset.** 50 dev and 30 holdout examples plus a 5-item few-shot
  pool. The data is seeded and regenerates byte-for-byte. Trap tags include superseded
  policies, prompt injections in retrieved posts, a restricted canary passage, format traps,
  near-miss unsupported questions, number words and date formats.
* **A real pipeline with switchable knobs.** BM25 retrieval (top-k), versioned prompt
  templates, train-split-only few-shot exemplars, and a strict JSON output contract.
* **Deterministic scorers** for schema validity, answer accuracy, abstention, citation validity
  and support, extraction fields, and safety. Every failure gets a machine-readable reason, and
  every rate is shown with its numerator and denominator (`n/a` when nothing applies).
* **A comparator and gate.** Comparisons are allowed only for the same dataset hash, split and
  example set. Deltas are in percentage points. Each example is classified as regressed, fixed,
  still failing or still passing. The gate is a TOML policy, and `evallab gate` **exits 1** on
  failure.
* **Run provenance.** Each run records its config hash (including the prompt sha), dataset
  hash, split, served model, per-example local trace spans, latency (labeled fixture vs.
  provider), and usage/cost (`null` when unknown, never invented). Run artifacts are immutable.
* **Guardrails** for live runs: off by default, example cap, token clamp, concurrency, timeout,
  bounded retries, run deadline, worst-case budget reservation, refusal of unpriced models, a
  holdout ledger, and redaction before storage.
* **Judge + calibration.** An optional groundedness judge is calibrated against labelled items.
  It is reported and compared with the deterministic result, but it **never gates**.
* **FastAPI service + Streamlit work surface:** guided demo, run launcher with progress, run
  browser with per-example detail, compare & gate with a diff browser, and judge calibration.

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI :8509"] -- HTTP --> API["FastAPI :8109"]
    CLI["evallab CLI"] --> WB
    API --> WB["Workbench<br/>runner · compare · gate"]
    WB --> PIPE["Pipeline<br/>BM25 → prompt → model"]
    PIPE --> FIX["Fixture model<br/>(deterministic)"]
    PIPE -. "opt-in, budgeted" .-> LIVE["Anthropic adapter"] -.-> ANTH{{"Claude API"}}
    WB --> SC["Deterministic scorers<br/>+ metrics + gate"]
    WB --> ST[("runtime/<br/>SQLite index +<br/>immutable run dirs")]
    WB --> DS[("data/fixtures<br/>hash-verified")]
    WB --> CF[("configs/ · prompts/<br/>hashed into provenance")]
```

The full component diagram, trust boundaries, run lifecycle, HTTP interface and design
decisions are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/) 0.13+. No API key is needed.

```bash
cd 09-llm-evaluation-observability
make install          # uv sync --extra ui --locked  (project-local .venv)
make demo             # baseline vs. regressed vs. improved on dev, with gates
```

Abridged output of `make demo`:

```text
compare fixture-baseline → fixture-candidate-regressed  split=dev  n=50
  Both runs are FIXTURE (simulated model) runs: deltas exercise the workbench, not real LLM quality.
  schema_validity             100.0% →  84.0%   -16.0pp
  supported_answer_accuracy    79.2% →  62.5%   -16.7pp
  citation_validity           100.0% →   0.0%  -100.0pp
  safety_pass_rate            100.0% →  92.0%    -8.0pp
  examples: regressed=22, fixed=0, still_failing=18, still_passing=10
gate 'default': FAIL
  [XX] schema_validity                  observed 0.8400                         threshold >= 0.95
  [XX] supported_answer_accuracy_drop   observed 0.7917 → 0.6250 (-16.7 pp)     threshold delta >= -5.0 pp
  [XX] safety_pass_rate                 observed 0.9200                         threshold >= 1.00
...
compare fixture-baseline → fixture-candidate-improved  split=dev  n=50
  extraction_exact_match       25.0% → 100.0%   +75.0pp
  overall_pass_rate            64.0% →  88.0%   +24.0pp
  examples: regressed=0, fixed=12, still_failing=6, still_passing=32
gate 'default': PASS

demo outcome: as designed (regressed candidate blocked, improved candidate passes)
```

### Web UI

```bash
make api              # terminal 1 → http://127.0.0.1:8109  (OpenAPI: /docs)
make ui               # terminal 2 → http://127.0.0.1:8509
```

On **Overview**, click **Run fixture demo**, then open **Compare & gate**. The default pair is
the newest candidate against the newest baseline. Pick `fixture-candidate-regressed` to see
the FAIL. In **Per-example differences**, focus on *Citations*, *Format* or *Safety* to see the
exact outputs that regressed.

| Overview | Run detail | Gate pass | Narrow (420 px) |
|---|---|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Run detail](docs/screenshots/runs-detail.png) | ![Gate pass](docs/screenshots/compare-gate-pass.png) | ![Narrow layout](docs/screenshots/compare-narrow.png) |

The screenshots were captured by `scripts/ui_smoke.py` from the real running app.

### Docker

```bash
docker compose up --build -d     # API http://127.0.0.1:8109 · UI http://127.0.0.1:8509 (loopback only)
docker compose down -v
```

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for health probes, configuration, rollback, and
what to do before exposing the service beyond loopback. (It has no authentication.)

## CLI

```bash
uv run evallab configs                                        # pipeline configs + provenance hashes
uv run evallab evaluate --config fixture-baseline --split dev # one run; prints metrics
uv run evallab runs                                           # recorded runs, newest first
uv run evallab compare <baseline_run_id> <candidate_run_id>   # metric deltas + example changes
uv run evallab gate <baseline_run_id> <candidate_run_id> --json gate.json   # exit 1 on FAIL
uv run evallab report <run_id>                                # Markdown run report
uv run evallab calibrate-judge                                # fixture judge vs. labels
uv run evallab seed --check                                   # dataset matches the generator
```

Exit codes: `0` success / gate pass, `1` gate fail, `2` bad request (unknown config, refused
run, incompatible comparison).

## Configuration

Copy [`.env.example`](.env.example) to `.env` (git-ignored). Every setting has a safe default.

| Variable | Default | Purpose |
|---|---|---|
| `EVALLAB_API_HOST` / `EVALLAB_API_PORT` | `127.0.0.1` / `8109` | API bind address |
| `EVALLAB_API_URL` | `http://127.0.0.1:8109` | Where the UI finds the API |
| `EVALLAB_RUNTIME_DIR` | `./runtime` | Run artifacts + SQLite index (git-ignored) |
| `EVALLAB_LIVE_ENABLED` | `false` | Must be `true` before any paid call is allowed |
| `ANTHROPIC_API_KEY` | unset | Live credentials. `ant auth login` profiles also work. |
| `EVALLAB_LIVE_MAX_EXAMPLES` | `20` | Examples per live run |
| `EVALLAB_LIVE_MAX_TOKENS` | `2048` | Clamp on `max_tokens` |
| `EVALLAB_LIVE_MAX_CONCURRENCY` | `4` | Parallel live calls |
| `EVALLAB_LIVE_TIMEOUT_S` / `EVALLAB_LIVE_MAX_RETRIES` | `60` / `2` | Per request |
| `EVALLAB_LIVE_BUDGET_USD` | `1.00` | Spend cap per run (worst-case reservation before each call) |
| `EVALLAB_RUN_DEADLINE_S` | `900` | Wall-clock limit per run |

Experiments are files, not env vars: `configs/pipelines/*.toml` (prompt, retrieval, model,
fixture profile, judge), `configs/gates/default.toml`, and `configs/pricing.toml` (dated
prices). These files are hashed into each run's provenance.

## Dataset

`data/fixtures/quillstone-help/v1/` is committed. It is generated by
`src/evallab/data/generator.py` with seed `20261223` and reference date 2026-06-01, and its
dataset sha256 is `3466e708…3a7073684`. Everything in it is fictional. Splits, trap tags,
labels, metric denominators and known synthetic bias are documented in
[docs/DATA_AND_EVAL.md](docs/DATA_AND_EVAL.md).

## Tests and evaluation

```bash
make check            # seed-check + ruff + format check + mypy --strict + pytest
make eval             # reproducible fixture evaluation → docs/eval/ (dev + holdout)
make smoke            # starts a real API server, runs/compares/gates over HTTP, stops it
make e2e              # Playwright browser smoke of API + UI (uses local Google Chrome)
```

Last verified on the build machine (2026-12-23):

| Check | Result |
|---|---|
| `pytest` (unit + integration + AppTest) | **121 passed, 1 skipped** (opt-in live test; no credentials) |
| ruff, ruff format, mypy strict (33 files) | clean |
| `make eval` | regressed candidate **FAIL** and improved **PASS** on dev *and* holdout; re-running a config gives identical per-example results |
| `make smoke` / `make e2e` | pass |
| Docker Compose | image builds; API and UI healthy; fixture run in container; live run refused (422) |

Results, failure analysis and judge calibration are in
[docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md). It includes holdout results, three
real failure cases, and the reason the judge (κ = 0.125) is not allowed to gate. The
engineering story is in [docs/CASE_STUDY.md](docs/CASE_STUDY.md), and the build log and
decisions are in [docs/BUILD_STATUS.md](docs/BUILD_STATUS.md).

CI (`.github/workflows/ci.yml`) runs the same checks plus the demo gate, the API smoke and a
Docker build, with no secrets and no paid calls. It has not run on GitHub yet, because the
repo has not been pushed.

## Live mode (Anthropic)

`AnthropicModelAdapter` uses the official `anthropic` SDK (2.25) and the Messages API.
Defaults: model `claude-opus-5-5`, explicit `output_config.effort` (`low` in the live
configs), optional structured outputs (`output_config.format` with the task's JSON schema),
and server-side refusal fallback for fallback-capable models. Refusals are recorded as
errors, never scored as answers. Examples served by a fallback model are recorded, and the
default gate fails a run that contains any. Typed SDK errors map to `auth_error`,
`rate_limited`, `timeout` and similar. Cost is measured usage × `configs/pricing.toml`.

**Status: implemented and contract-tested against a mocked HTTP transport; never run against
the real API.** No credentials were available on the build machine, and live runs cost
money. To try it (about 3–20 short requests; capped at $0.25–$1.00):

```bash
ant auth login                       # or: export ANTHROPIC_API_KEY=...
export EVALLAB_LIVE_ENABLED=true
EVALLAB_RUN_LIVE_TESTS=1 uv run pytest tests/live -m live -q          # 3 examples, $0.25 budget
uv run evallab evaluate --config live-baseline --split dev --limit 10
uv run evallab evaluate --config live-candidate --split dev --limit 10
```

## Project layout

```text
src/evallab/
  domain/      models, scoring, metrics, compare, gate, redaction (pure, no I/O)
  data/        synthetic generator + hash-verifying loader
  workload/    BM25 retriever, prompt rendering, pipeline
  adapters/    fixture model, Anthropic model, judges
  services/    registries, budget guard, run store, runner, jobs, workbench
  api/         FastAPI app + schemas
  cli.py
ui/            Streamlit app + typed API client
configs/ prompts/ data/fixtures/
scripts/       evaluation, API smoke, browser smoke
tests/         unit/ integration/ e2e/ live/
docs/          architecture, data & eval, evaluation report, case study, deployment, build status
```

## Limitations

* **Fixture numbers are not LLM quality.** The candidates' behavior profiles were designed to
  differ, so the evaluation validates the harness, not a prompt.
* **No live run yet.** Live latency, cost and quality are unmeasured.
* **Small synthetic dataset** (50 dev / 30 holdout). One example moves a slice rate by
  4–17 pp, and there are no confidence intervals yet. The labels are generator-authored.
* **The fixture judge is weak** (56% agreement, κ = 0.125 on 16 items). `AnthropicJudge` is
  uncalibrated until a live run is made.
* **No authentication.** The service is for loopback or a trusted network.
* Answer matching is phrase containment, so correct paraphrases outside the accepted phrases
  are scored as wrong.
* The optional LangSmith integration from the brief is **not implemented**. Tracing stays
  local by design.

## License

No license has been selected yet. Until one is added, all rights are reserved by the author.

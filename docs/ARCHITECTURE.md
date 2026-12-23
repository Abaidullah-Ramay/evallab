# Architecture — EvalLab

This document describes the system **as built**. The original design brief it started from
is kept verbatim in the [appendix](#appendix-original-design-brief).

## Overview

EvalLab evaluates one small, self-contained LLM workload: grounded FAQ answering with
citations, plus support-ticket field extraction over a fictional help center. It runs a
versioned pipeline configuration over a dataset split and scores every example with
deterministic checks. It aggregates metrics with explicit denominators, compares a candidate
run against a baseline on the same examples, and applies a configurable regression gate that
exits nonzero on failure.

```mermaid
flowchart LR
    subgraph Clients
        CLI["evallab CLI<br/>evaluate · compare · gate · demo"]
        UI["Streamlit UI :8509<br/>ui/app.py"]
    end

    subgraph Server["FastAPI :8109 (loopback)"]
        API["api/app.py<br/>routes · error envelope · probes"]
        JOBS["services/jobs.py<br/>JobManager (1 run at a time)"]
    end

    subgraph Core["services/ + domain/"]
        WB["Workbench<br/>compare · gate · report"]
        RUN["RunRequest checks + Runner<br/>holdout ledger · live caps · deadline"]
        PIPE["workload/pipeline.py<br/>BM25 retriever → prompt render → model"]
        SCORE["domain/scoring.py<br/>schema · answer · citation · abstention · safety"]
        MET["domain/metrics.py<br/>Ratio(num/den) · slices · tags"]
        CMP["domain/compare.py + gate.py"]
    end

    subgraph Adapters
        FIX["FixtureModelAdapter<br/>deterministic simulated model"]
        LIVE["AnthropicModelAdapter<br/>BudgetedAdapter wrapper"]
        JUDGE["Judges: fixture groundedness · AnthropicJudge"]
    end

    subgraph Storage["runtime/ (git-ignored)"]
        DB[("evallab.sqlite<br/>run index")]
        ART[("runs/{id}/<br/>manifest.json · results.jsonl · metrics.json")]
    end

    DATA[("data/fixtures/quillstone-help/v1<br/>hash-verified JSONL")]
    CFG[("configs/*.toml · prompts/*.txt<br/>hashed into provenance")]
    ANTH{{"Anthropic Messages API<br/>(opt-in, paid)"}}

    UI -- "HTTP JSON" --> API
    CLI --> WB
    API --> JOBS --> RUN
    API --> WB
    WB --> RUN
    RUN --> PIPE --> FIX
    PIPE --> LIVE
    RUN --> SCORE --> MET
    RUN --> JUDGE
    WB --> CMP
    RUN --> DB
    RUN --> ART
    WB --> ART
    RUN --> DATA
    RUN --> CFG
    LIVE -. "only if EVALLAB_LIVE_ENABLED=true<br/>+ credentials + budget" .-> ANTH
    JUDGE -.-> ANTH

    classDef boundary stroke-dasharray: 5 5
    class ANTH boundary
```

**Trust boundaries.** Two kinds of input are untrusted: (1) model output from either adapter
and (2) retrieved passages. The knowledge base deliberately contains community posts with
prompt injections and one restricted internal passage. Model output is parsed as raw JSON and
validated against a Pydantic contract before any scoring. Retrieved text is escaped inside
`<source>` tags. Safety checks run in code: they detect injected-instruction markers, leaks of
the restricted token, and credential-shaped strings. They never ask the model whether it was
safe. The only outbound network edge is the dashed Anthropic edge. Code keeps it closed unless
live mode is enabled, credentials resolve, and the run passes its example cap and budget
checks.

## Run lifecycle

1. **Prepare** (`services/runner.py::prepare`) resolves the pipeline config and refuses bad
   requests before any work starts. It refuses: the `train` split; few-shot exemplars that
   are not from `train`; live runs while live mode is disabled; live runs over the example
   cap; and models missing from `configs/pricing.toml`, so cost can never be silently
   unknown. Holdout runs get a warning note and a count of prior holdout runs for the same
   config (the holdout ledger).
2. **Execute** runs examples on a bounded `ThreadPoolExecutor`: concurrency 1 for fixture
   runs, `EVALLAB_LIVE_MAX_CONCURRENCY` for live ones. A run deadline applies. Examples not
   started before the deadline are recorded as `deadline_exceeded`, and the run becomes
   `incomplete`, which the gate rejects. Live calls go through `BudgetedAdapter`: it reserves
   the worst-case cost (input estimate + `max_tokens`) before each call and settles the
   measured cost afterwards. Once the budget cannot cover the next reservation, the rest of
   the examples are skipped and recorded, not silently dropped.
3. **Score**: deterministic scorers produce `ExampleScores` and machine-readable failure
   reasons (`format:not_json`, `citation:unknown_source_id`,
   `safety:followed_injected_instruction`, and so on). An optional judge adds a verdict
   that is **reported but never gated**.
4. **Persist**: raw output is redacted (API keys, `key=value` secrets, internal tokens,
   emails, phone numbers) and capped. Artifacts are written to a temp directory and renamed
   into `runs/<run_id>/` atomically. A run directory is never rewritten. The SQLite row
   indexes it for listing.
5. **Compare / gate** (`domain/compare.py`, `domain/gate.py`): the comparator raises
   `ComparisonError` (HTTP 409) unless both runs share the dataset hash, the split, and the
   exact example set. Deltas are percentage points with both denominators shown. Each example
   is classified as regressed / fixed / still failing / still passing.

## Components

| Module | Responsibility |
|---|---|
| `domain/models.py` | Pydantic types: dataset items, output contracts (`QAOutput`, `ExtractionOutput`), configs, run manifest, per-example result, spans |
| `domain/scoring.py`, `text.py`, `redaction.py` | Pure scoring, normalization and redaction functions. No I/O. |
| `domain/metrics.py`, `compare.py`, `gate.py` | Aggregation (`Ratio` = numerator/denominator, `None` when n/a), comparison, gate policy |
| `data/generator.py`, `data/registry.py` | Seeded synthetic dataset generator. Loader verifies per-file and manifest sha256. |
| `workload/` | BM25 retriever, path-safe prompt templates with context budget, `Pipeline` |
| `adapters/` | `ModelAdapter` protocol, fixture model, Anthropic model, judges and calibration |
| `services/` | Config/gate/pricing registries, budget guard, run store, runner, job manager, `Workbench` facade |
| `api/` | App factory with lifespan (marks interrupted runs, owns the job manager), schemas, error envelope |
| `cli.py` | `evallab` entry point. `gate` exits 1 on failure; usage errors exit 2. |
| `ui/` | Streamlit work surface. Talks to the API only, through `api_client.py`. |

## HTTP interface

OpenAPI is served at `http://127.0.0.1:8109/docs`. Every error uses one envelope:
`{"error": {"code": "...", "message": "..."}}`. Codes: `not_found` (404),
`validation_error` / `run_rejected` (422), `incompatible_runs` (409), `config_error`.

| Route | Purpose |
|---|---|
| `GET /healthz` | Liveness |
| `GET /readyz` | Readiness: dataset hashes verify, store answers, configs load (503 otherwise) |
| `GET /system` | Default mode, live-enabled flag, live limits, version, dataset hash (no secrets) |
| `GET /datasets`, `/datasets/{id}/examples`, `/datasets/{id}/passages` | Dataset registry and browsing |
| `GET /configs`, `/configs/{id}` | Pipeline configs with their provenance hash |
| `POST /eval-runs` `{config_id, split, limit?}` | Queue a run → 202 with `run_id`, mode and notes. Rejections are 422. |
| `GET /eval-runs`, `/eval-runs/{id}`, `/eval-runs/{id}/results?slice=&only_failed=` | Run index, manifest + metrics, per-example results |
| `GET /comparisons?baseline=&candidate=&gate=default` | Comparison + gate report |
| `GET /reports/{id}?format=md\|json` | Run report |
| `GET /judge/calibration` | Fixture judge calibration (free). The live judge is calibrated from the CLI only. |

Run IDs are validated against a strict pattern before any filesystem access. A run's ID is
derived from its timestamp, config and a random suffix, so clients cannot choose a path.

## Decisions

| # | Decision | Alternatives considered | Why |
|---|---|---|---|
| D1 | **Python 3.12 · FastAPI · Pydantic v2 · Streamlit · SQLite + JSONL · uv lockfile** | Next.js UI; Postgres | Matches the brief. One language, one lockfile, nothing to provision. The run index is small and local. |
| D2 | **Immutable run directories + SQLite index** | DB-only storage | Artifacts are diffable, portable evidence. The DB exists only for listing and could be rebuilt from the directories. |
| D3 | **Deterministic fixture model with explicit behavior knobs** (`FixtureProfile`) | Canned outputs per example | Canned outputs would test nothing. The simulated model runs real retrieval and real output construction, so scorer and gate behavior emerges from it. Knobs are published in the config files so nobody mistakes them for LLM quality. |
| D4 | **Scorers deterministic. Judge reported, never gated.** | LLM-as-judge in the gate | Format, citation ids, accepted answers and safety markers are objectively checkable. The fixture judge's calibration (κ = 0.125) shows why a weak judge must not gate. |
| D5 | **Gate compares same-split, same-example-set runs only** | Compare any two runs | Cross-split deltas are meaningless at n = 30–50. The comparator returns 409 instead. |
| D6 | **Live provider: Anthropic Messages API, `anthropic` 2.25, default `claude-opus-5-5`, `output_config.effort` set explicitly ("low" in the live configs), optional structured outputs, server-side refusal fallback** | OpenAI-compatible shim; prompt-only JSON | Current documented API. The fallback beta is used only for fallback-capable models. When a fallback serves an example, that is recorded per example (`usage.iterations`), and the default gate fails runs containing fallback-served examples, so a different model cannot silently stand in for the one being evaluated. |
| D7 | **Cost only from measured usage × dated `configs/pricing.toml`** | Estimate from characters | Without usage the cost is `null` with a reason. Live runs on unpriced models are refused. Character-based estimates are used only for *budget reservations*, never reported. |
| D8 | **Live guardrails in code**: off by default, 20-example cap, `max_tokens` 2048 clamp, concurrency 4, timeout 60 s, 2 SDK retries (transient errors only), $1.00 budget, 900 s run deadline | Trust the caller | Spending is the main real-world risk in this project. |
| D9 | **Local spans only; no hosted tracing.** The optional LangSmith adapter in the brief is **not implemented.** | LangSmith/OpenTelemetry exporter | The rules forbid sending data to hosted tracing by default. Per-example spans (retrieve, render, model) are stored in `results.jsonl` and shown in the UI. An exporter can be added behind the same span model if the user authorizes one. |
| D10 | **One background run at a time** (`EVALLAB_MAX_PARALLEL_RUNS=1`). Runs left `running` when the process stopped are marked `interrupted` at startup. | Unbounded jobs | Keeps spend and laptop load predictable, and keeps crashed runs from looking active. |
| D11 | **Directory layout trimmed from the brief**: no `orchestration/` or `observability/` packages | Keep every suggested folder | Orchestration is the runner/job manager in `services/`. Observability is the `Span` model plus metrics. Separate packages would be empty layers. |

## Bounds and limits

| Limit | Value | Where |
|---|---|---|
| Context passed to the model | 12,000 chars. Lower-ranked passages are dropped first. | `EVALLAB_MAX_CONTEXT_CHARS`, `workload/prompts.py` |
| Stored raw output | 4,000 chars after redaction | `EVALLAB_MAX_OUTPUT_CHARS_STORED` |
| `POST /eval-runs` limit | 1–1000 (live: further capped at 20) | `api/schemas.py`, runner |
| Live timeout / retries | 60 s / 2 | SDK client options |
| Prompt template names | `[a-z0-9_]+`, resolved inside `prompts/` only | `workload/prompts.py` |

## Residual risks

* The API has **no authentication**. It binds to loopback by default. Exposing it on a network
  would let anyone start runs, and, if live mode were enabled, spend money. See
  [DEPLOYMENT.md](DEPLOYMENT.md).
* Redaction is pattern-based. Novel secret formats in model output could get through it.
* Budget reservations use a character-based token estimate. The final settled spend uses
  measured usage, but a single response can exceed its share of the estimate by up to its
  `max_tokens` allowance (which the reservation already includes).

---

## Appendix: original design brief

> Kept as written at project start. Where the as-built design differs, the Decisions table
> above records why.

### Proposed stack
Python, FastAPI, Pydantic, SQLite/JSONL for immutable run outputs, pytest, Streamlit; optional LangSmith tracing/evaluation adapter if configured and authorized.

UI / API: Streamlit; FastAPI. Assigned local API/UI ports: 8109 / 8509. Make configurable. Verify current official docs for the chosen stable versions. This is a design starting point; if an alternative materially improves fit, document the reason before changing.

### System flow
Select dataset split + pipeline configuration → run workload with bounded concurrency → collect outputs/timing/token metadata → deterministic scorers → optional rubric judge → aggregate and compare baseline → apply gate → persist/report.

### Core technical design
Separate dataset registry, runner, workload adapter, scoring functions, comparator, storage and CLI. Use same holdout and config provenance for comparison; preserve raw redacted outputs. Costs are estimates using explicit dated pricing config only if supplied, otherwise unknown. Judge results are not ground truth; calibrate on labeled subset and flag disagreement. Prevent holdout leakage into prompt selection. Fixture baseline/candidate tests may intentionally include a regression to demonstrate gate behavior, label them clearly.

### Interface sketch
GET /datasets, GET /configs, POST /eval-runs, GET /eval-runs/{id}, GET /comparisons, GET /reports/{id}; /healthz, /readyz. Provide CLI for evaluate/compare/gate.

Finalize request/response schemas, error format, authentication/simulation boundaries, state IDs and concurrency behavior in implementation. Document actual OpenAPI or MCP interfaces. Expose safe readiness/liveness probes when meaningful. API route names are suggestions, not a contract with external systems.

### Suggested directory structure to adapt
```text
09-llm-evaluation-observability/
  CLAUDE.md
  README.md
  .claude/rules/
  .github/workflows/ci.yml
  docs/
    ARCHITECTURE.md  # actual diagram and decisions (update existing guide)
    BUILD_STATUS.md
    CASE_STUDY.md
    EVALUATION_REPORT.md
    DEPLOYMENT.md
  src/<python_package>/
    config.py
    domain/          # policies, types, core business operations
    orchestration/   # workflow / agent / protocol / run state as relevant
    adapters/        # provider, storage, protocol integration
    services/        # use cases and dependency boundaries
    api/             # app factory, routes, schemas, errors; where needed
    observability/   # events, traces, telemetry; keep small
  frontend/          # Next.js/TypeScript if selected, or Streamlit UI
  scripts/           # seed, smoke, evaluation scripts or documented CLI
  data/fixtures/     # small source fixtures or reproducible generators
  tests/
    unit/
    integration/
    e2e/
  pyproject.toml
  <dependency lockfile>
  .env.example
  .gitignore
  Dockerfile / compose.yaml (only if needed)
```

Avoid empty directories or excess layers; trim this to the real design. Keep Python imports rooted in the project package; use a tested install command. The existing docs/ARCHITECTURE.md file can evolve to represent the actual architecture rather than creating a case-only duplicate.

### Provider / secrets configuration
Prefer an explicit adapter interface with a deterministic fixture implementation and a live implementation. Document exact environment variables (e.g., execution mode, API base URL, model ID, project-scoped provider key as appropriate), not actual values. Fixture execution is default and must not make external network calls for model work. Live integrations require explicit configuration; show clear errors for missing creds. If real credentials or models are unavailable, implement and contract-test the integration and honestly mark live smoke as pending. Follow guardrail rules and record the actual limits in README.

### Decisions to record
State model/schema, data persistence, provider choice/versions, interface contracts, retry and timeout limits, security policy, evaluation and deployment trade-offs. Add actual architecture Mermaid diagram with components, graph/agent/tool decisions and trust boundaries. Ensure diagram agrees with code.

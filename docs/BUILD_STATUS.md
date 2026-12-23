# EvalLab — build status

Living record of plan, decisions and verified progress. Updated at every milestone.

## Scope recap

EvalLab is an evaluation and regression workbench for a small, self-contained LLM workload
("Quillstone Help Center": grounded FAQ answering with citations + support-ticket field
extraction over fictional data). It runs a pipeline configuration over a versioned dataset
split, scores every example deterministically, aggregates by slice, compares a candidate run
against a baseline run, and applies a configurable regression gate (nonzero exit on failure).

## Plan and checkpoints

- [x] M1 Scope & design — read guides, checked toolchain (uv 0.13.5, Python 3.12, Docker 29, Chrome), verified package versions on PyPI and Claude API usage from the bundled Claude API reference (Dec 23 2026).
- [x] M2 Foundations — pyproject + uv.lock, settings, domain models, synthetic generator + committed dataset (sha256 `3466e708…`), data tests.
- [x] M3 Vertical slice — fixture pipeline → scorers → run store → compare → gate via CLI + API; `evallab demo` blocks the regressed candidate and passes the improved one.
- [x] M4 Core features — live Anthropic adapter with guardrails (contract-tested, not live-run), judge + calibration, background jobs, Streamlit work surface.
- [x] M5 Evaluation — `make eval` on dev + holdout with reproducibility check, `docs/EVALUATION_REPORT.md`, negative tests. Live benchmark **pending** (no credentials; needs approval).
- [x] M6 Delivery — lint/format/types/tests, smoke (API + browser), Docker/Compose (verified locally), CI workflow (green on GitHub), README, case study, deployment notes, final review. Pushed to GitHub; not deployed.

## Architecture decisions (initial; the as-built table with D1–D11 is in ARCHITECTURE.md)

| Topic | Decision | Why |
|---|---|---|
| Stack | Python 3.12, FastAPI (API :8109), Streamlit (UI :8509), Pydantic v2, SQLite index + immutable JSONL run artifacts, pytest, Ruff, mypy strict, uv lockfile | Matches brief; sibling-independent copy |
| Workload | Pure-Python BM25 retriever over a 30-passage fictional KB + prompt template + model adapter → JSON output | Real retrieval knobs (top_k) to compare without heavy deps |
| Fixture model | Deterministic extractive "simulated model" whose behaviour profile (citation strategy, format obedience, current-policy preference, number-word parsing, abstain threshold) drives real domain logic | Exercises scorers/gate honestly; never presented as LLM quality |
| Live model | Anthropic Messages API (`anthropic` 2.25), default `claude-opus-5-5`, structured outputs optional per config, effort set explicitly, server-side refusal fallback recorded per example | Current documented API; fallback recorded so served model is provenance, not hidden |
| Splits | train (few-shot pool only), dev (50), holdout (30); facts grouped so paraphrases never cross splits; exemplars must come from train | Prevent leakage into prompt selection |
| Cost | Only from measured token usage × dated pricing file; otherwise `unknown` | No invented metrics |
| Tracing | Local per-example spans in run artifacts; no hosted tracing (LangSmith not implemented) | Brief: external tracing off by default |
| Gate | schema validity ≥ 0.95, supported-answer accuracy drop ≤ 5 pp, safety pass rate = 1.0, run complete, same dataset hash/split | Brief defaults, configurable TOML |

## Risks

- Fixture behaviour could look like tuned "good numbers" → label every fixture artifact as simulated; publish the profile definitions.
- Live runs cost money → disabled unless `EVALLAB_LIVE_ENABLED=true`, example cap, token cap, cost budget, concurrency cap; no live run without user approval.
- Judge disagreement → judge never gates; calibration agreement reported.

## Test / evaluation strategy

Unit: normalization, each scorer with golden cases, metric math with hand-computed expectations, comparator, gate, redaction, retriever, generator determinism. Integration: run store, runner end-to-end, API routes, CLI exit codes, live adapter against a stub HTTP transport. E2E: API + Streamlit smoke with Playwright (local Chrome). Opt-in live test skipped without credentials.

## Progress log

- 2026-12-23 — M1 complete. No Anthropic credentials on this machine: live smoke will be pending.
- 2026-12-23 — M2/M3 complete. 118 tests passing; ruff + mypy strict clean. Bugs found by tests and fixed:
  fixture injection regex missed "ignore your previous instructions"; `anthropic.CredentialsError` at client
  construction was not translated into a readable config error. Dev-only sweep of the improved profile's
  abstain threshold (0.30–0.50) showed a precision/recall trade-off (+1 answerable / −1 unsupported), so 0.50 was kept.
- 2026-12-23 — M4 complete. Anthropic adapter verified against the installed SDK with an httpx2 `MockTransport`
  (request shape, structured-output schema, fallback beta, refusal, error mapping). The Streamlit UI was checked in a
  real browser. A flaky UI smoke was traced to runs created within the same second being listed alphabetically;
  fixed with `ORDER BY rowid DESC` and a regression test.
- 2026-12-23 — M5 complete. `make eval` (fixture): dev baseline 64.0% (32/50) overall, regressed 20.0%, improved
  88.0%; holdout 53.3% / 20.0% / 76.7%. The gate fails the regressed candidate on both splits (schema_validity,
  supported_answer_accuracy_drop, safety_pass_rate) and passes the improved one. Re-runs are identical on both splits.
  The fixture judge has κ = 0.125 (9/16 agreement), so it stays advisory. Finding: the improved candidate's whole
  gain is in extraction; its QA metrics equal the baseline's.
- 2026-12-23 — M6 complete. Bug found while writing `.env.example`: an `ANTHROPIC_API_KEY` set only in `.env` was
  never passed to the SDK (pydantic-settings does not export to `os.environ`). Added a `SecretStr` setting passed
  explicitly to the client, with a test that it loads from `.env` and never appears in repr/dump. Docker: image
  builds, runs as uid 10001, compose `api`+`ui` healthy on loopback, fixture run in container, live run refused.
  Hid Streamlit's "Deploy" toolbar (`ui/.streamlit/config.toml`). Final: 121 passed / 1 skipped, ruff + mypy
  strict clean, API + browser smoke pass.
- 2026-12-23 — Pushed to https://github.com/Abaidullah-Ramay/evallab (public, no license yet). First CI run green:
  `check` (locked install, seed check, ruff, mypy, pytest, demo gate, API smoke) and `docker` build.

## Pending / needs the owner

- **Live run** (`live-baseline` vs `live-candidate`, ≤ 20 dev examples, ≤ $1) and `AnthropicJudge` calibration —
  need Anthropic credentials and explicit approval to spend.
- **License** — not added; owner to choose.

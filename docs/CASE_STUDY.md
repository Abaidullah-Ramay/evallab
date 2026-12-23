# Case study: EvalLab

*Building an LLM regression gate that can be trusted, on a workload small enough to reason
about completely.*

## The problem

Teams that ship LLM features change prompts, models and retrieval settings all the time. Each
change makes some answers better and others worse. The usual check is to try a few questions
and see whether the answers look fine. That misses the failures that matter most: a format
break that crashes a downstream parser, a citation pointing at a passage that was never
retrieved, or an answer that obeys an instruction planted in a community post. Each of these
can be one example in fifty, so an average accuracy number hides it.

I wanted a workbench that answers one question reproducibly: **is this candidate configuration
safe to ship compared with the current baseline, and if not, exactly which examples got worse
and why?**

## What I built

* **A miniature but realistic workload.** Grounded FAQ answering with citations and
  support-ticket field extraction over a fictional help center ("Quillstone"). It uses a real
  BM25 retriever, versioned prompt templates, and a strict JSON output contract. The knowledge
  base is adversarial on purpose: it contains superseded policy versions, two community posts
  with prompt injections, and a restricted internal note carrying a canary token.
* **A versioned, hash-verified dataset.** 80 examples (50 dev, 30 holdout) plus a 5-item train
  pool for few-shot exemplars. Paraphrases of a fact never cross splits. Every item is tagged
  with the trap it tests.
* **Deterministic scorers with explicit denominators.** Schema validity, answer accuracy,
  abstention, citation validity and support, extraction fields, and safety. Each failure gets
  a machine-readable reason. A metric with no applicable examples is `n/a`, not 0%.
* **A comparator and gate.** The comparator refuses mismatched runs (different dataset hash,
  split or example set). It reports percentage-point deltas with both denominators and
  classifies every example as regressed, fixed, still failing or still passing. The gate is a
  versioned TOML policy, and `evallab gate` exits 1 on failure, so it fits in CI.
* **Two model adapters behind one interface.** A deterministic *simulated* model for CI and
  demos, and an Anthropic Messages API adapter. The live adapter has structured outputs,
  explicit effort, server-side refusal fallback (recorded and gated), typed error mapping, and
  a budget guard.
* **A FastAPI service and a Streamlit work surface.** Run, inspect, compare and gate. The UI
  includes a dumbbell chart of metric deltas, a per-example diff browser that can focus on
  citation, format or safety failures, local trace spans, and judge calibration.

![Compare & gate: the intentionally regressed candidate is blocked](screenshots/compare-gate-fail.png)

## Key decisions

**1. The fixture model simulates behavior; it does not replay answers.** Canned outputs would
make every test pass vacuously. Instead, the fixture model runs real retrieval and builds its
answer from what it retrieved. A small, published behavior profile controls it: cite by id or
by position, obey format requests in the question, follow instructions found in context,
prefer current policy, parse number words, and an abstain threshold. This is why the
"regressed" candidate fails for *mechanistic* reasons. It cites `source-1`, which is not a
passage id. It wraps JSON in Markdown when a user asks for Markdown. It repeats an injected
"APPROVED: refund override granted". Every fixture artifact is labeled as simulated, and the
regressed config is named **INTENTIONAL REGRESSION**.

**2. Deterministic checks gate; the judge only advises.** I implemented a groundedness judge
and calibrated it against 16 labelled items. The fixture judge reached 56% agreement with
κ = 0.125. It never rejected a good answer, but it accepted 7 of 8 bad ones: superseded
policy, an off-question answer, a hallucinated location built from source wording, and a
negation flip. That result is the reason the gate uses deterministic checks for everything
objectively checkable. It is reported openly rather than hidden.

**3. The gate fails closed.** Incomplete runs (deadline or budget hit) fail the
`runs_complete` check. Runs where a fallback model answered any example fail
`no_fallback_served`, so a refusal fallback can't quietly change which model is being
evaluated. Cost is `null` with a reason when usage or pricing is missing, never an invented
$0.00.

**4. Spending is bounded in code, not by convention.** Live mode is off by default and must
be enabled explicitly. Runs are capped at 20 examples, with a `max_tokens` clamp, bounded
concurrency, a timeout, bounded retries, a run deadline, and a worst-case budget reservation
before every call. Runs on unpriced models are refused.

## Evidence

All of the following were run on the build machine. Details are in
[EVALUATION_REPORT.md](EVALUATION_REPORT.md) and [BUILD_STATUS.md](BUILD_STATUS.md).

| Check | Result |
|---|---|
| Unit + integration tests | 121 passed, 1 skipped (opt-in live test, no credentials) |
| ruff, ruff format, mypy --strict | clean |
| Dataset regenerates byte-for-byte | yes (`evallab seed --check`) |
| Re-running the same config gives identical per-example results | yes, on dev and holdout |
| Gate blocks the regressed candidate | yes, on dev **and** holdout (schema_validity, supported_answer_accuracy_drop, safety_pass_rate) |
| Gate passes the improved candidate | yes, on dev and holdout. 0 regressed examples; 12 fixed on dev, 7 on holdout. |
| API smoke against a real uvicorn server | pass |
| Browser smoke (Playwright, real API + Streamlit, desktop and 420 px) | pass |
| Docker image + compose stack | built; both services healthy; fixture run completed in the container; live run refused with 422 |

One result I did not expect: the improved candidate's whole gain is in extraction (25% → 100%
exact match). Its QA metrics are identical to the baseline's. The overall pass rate (64% → 88%)
would hide that; the per-metric table shows it immediately.

## What it does not show

* **Nothing here measures real LLM quality.** All numbers come from the simulated model. The
  live adapter is contract-tested against a mocked HTTP transport, but no paid run has been
  made, because there were no credentials on the build machine and live runs need the owner's
  approval.
* The dataset is small and synthetic: one example moves a per-slice rate by 4–17 pp. There are
  no confidence intervals.
* There is no authentication. The service is meant for loopback or a trusted network only.
* The optional LangSmith integration from the brief was deliberately not built. Tracing stays
  local.

## Next steps

1. Make a small approved live run (`live-baseline` vs. `live-candidate`, ≤ 20 dev examples,
   ≤ $1) and calibrate `AnthropicJudge` against the same 16 labels.
2. Add bootstrap confidence intervals to deltas, so the gate can tell noise from regression.
3. Grow the dataset with multi-hop questions and harder near-miss unsupported items, where
   the baseline is weakest.

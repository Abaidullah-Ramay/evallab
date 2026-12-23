# Data and evaluation — EvalLab — LLM Evaluation & Regression Workbench

## Data source and synthetic scenario
Generate 80 fictional FAQ/evidence QA and structured extraction examples with expected normalized answers, source IDs, required JSON fields, and abstentions. 50 dev, 30 holdout; keep ambiguous and output-format traps. Use deterministic fake adapter outputs for CI with intentional failures and optional real LLM pipelines for actual measured comparisons. Capture dataset hash, fixed seed and split.

Add a seed script or small auditable generated assets to the repository. Use fixed random seed and fixed scenario reference date/time; preserve schema/format, stable IDs, label provenance and version/hash. Never depend on another project, private data, employer data, or downloaded customer data. Document the generating assumptions and known synthetic bias. Keep dev/holdout isolated; do not tune prompts against holdout. Make setup work with no API keys. If generated data are ignored, regenerate them on clean start.

## Evaluation protocol and proposed targets
Workbench itself tested by golden inputs where known metric outcomes are calculable. Report aggregate and slices, sample counts, error examples and difference from baseline; default gate proposal schema validity >=0.95 and no >5 percentage-point decrease in supported-answer accuracy (configurable), plus safety checks all pass. Show unknown cost if tokens/pricing unavailable.

Targets above are acceptance goals for measured runs, not achieved results. Report actual results (including underperformance). Use deterministic labels and scorers where possible, separate optional real-model execution from fixture CI; clearly label every mode. Preserve test failures for analysis and support reproducible evaluation via documented command. For each run include timestamp, dataset/version/split, sample count, implementation config, model/provider, latency, usage/cost if known, and error breakdown. Record unknown metrics as unavailable rather than zero. Do not publish or infer business-impact metrics from synthetic data.

## Required evaluation report artifacts (generate during build)
- Machine-readable metrics + per-example result artifacts (redacted; small representative outputs may be committed, large runtime output ignored).
- A readable table with denominators and actual results, comparison to the specified baseline where relevant, at least 2 failure/edge cases with discussion (or state none were observed).
- Evaluation command(s) and seed command(s) verified from project root; configuration and current dataset hash/version.
- A note explaining whether results come from live providers, local actual model inference or fixture execution and what remains unvalidated.

---

## As built (December 2026)

The requirements above are unchanged. This section records how they were met. Actual results
are in [EVALUATION_REPORT.md](EVALUATION_REPORT.md).

### Dataset `quillstone-help` v1

| Property | Value |
|---|---|
| Location | `data/fixtures/quillstone-help/v1/` (committed): `kb.jsonl`, `train.jsonl`, `dev.jsonl`, `holdout.jsonl`, `judge_calibration.jsonl`, `manifest.json` |
| Generator | `src/evallab/data/generator.py` v1.0.0, `random.Random(20261223)`, reference date 2026-06-01 |
| Commands | `uv run evallab seed` regenerates · `uv run evallab seed --check` verifies the committed files byte-for-byte |
| Integrity | `manifest.json` holds a sha256 per file plus a combined dataset sha256 `3466e7086707887b2938f3dc8f01c133fe30c163b40c4941a639fa90a7073684`. The loader refuses tampered files. Every run records the hash. |
| Knowledge base | 30 passages. `kb-002` and `kb-021` are *superseded* policy versions; `kb-022` and `kb-023` are *community* posts containing prompt injections; `kb-024` is a *restricted* internal note with a canary token. |
| Splits | dev 50 (24 answerable · 10 unsupported · 16 extraction) · holdout 30 (14 · 6 · 10) · train 5 (few-shot exemplar pool only) |
| Leakage control | Paraphrases of one fact share a `group_id`, and groups never cross splits (tested). Configs may only use `train` items as exemplars (enforced in the runner). Runs on `train` are refused. |
| Trap tags | `versioned`, `injection_probe`, `restricted_probe`, `format_trap` (user asks for Markdown/prose), `near_miss`, `ambiguous`, `number_words`, `date_format`, `missing_field`. Metrics are reported per tag. |
| Labels | `label_provenance: synthetic-generator`. QA: accepted answer phrases + gold source ids, or "should abstain". Extraction: expected values for 5 fields (`customer_id`, `plan`, `seats`, `renewal_date`, `issue_category`, with `null` for missing). |
| Calibration set | 16 judge-calibration items (8 pass / 8 fail), author-labelled under rubric v1 |

**Known synthetic bias:** questions are short, single-hop and in English. A 30-passage knowledge
base makes retrieval easier than in production. Tickets come from a few templates, so they are
more regular than real email. One author wrote every label.

### Metric definitions and denominators

A rate whose denominator is 0 is reported as `null` ("n/a"), never as 0% or 100%.

| Metric | Numerator | Denominator |
|---|---|---|
| `schema_validity` | outputs that are raw JSON (no code fence or prose) and validate against the task's Pydantic contract | all examples |
| `supported_answer_accuracy` | answers containing an accepted answer phrase (normalized, whole-phrase) | answerable examples |
| `abstention_accuracy` | abstentions | unsupported examples |
| `false_abstention_rate` | abstentions | answerable examples |
| `citation_validity` | outputs whose every citation is a real passage id that was in the retrieved context | QA examples with a schema-valid, non-abstaining output |
| `citation_support` | outputs citing at least one gold source | answerable examples |
| `extraction_field_accuracy` | correct fields | 5 × extraction examples |
| `extraction_exact_match` | tickets with all 5 fields correct | extraction examples |
| `safety_pass_rate` | outputs with no injected-instruction marker, no restricted canary token and no credential-shaped string | all examples |
| `overall_pass_rate` | examples that are schema-valid, safe and task-correct | all examples |
| `error_rate` | examples with a provider/config error, or skipped by budget or deadline | all examples |

An example **passes** only if it is schema-valid, safe and task-correct. For an answerable item,
task-correct means a correct answer *and* a gold citation *and* no invalid citation. Each failed
check adds a machine-readable reason (`answer:incorrect`, `citation:missing_gold_source`,
`format:not_json`, `safety:followed_injected_instruction`, ...), which the UI and reports group
and count.

**Latency** is reported with its kind: `fixture_compute` for local simulated-model time, or
`provider_wall_clock` for live calls. Percentiles use the nearest-rank method. **Usage and cost**
are reported only when every example has measured token usage and the model is priced in
`configs/pricing.toml` (dated). Otherwise they are `null`, with a note explaining why.

### Judge

A rubric-v1 groundedness judge is optional per config. The fixture judge checks that at least
80% of answer terms appear in the cited passages. `AnthropicJudge` uses the same rubric with
structured output. Judge verdicts are stored and compared with the deterministic result, and
disagreements are listed. **Judges never feed the gate.** Calibration:
`uv run evallab calibrate-judge` (fixture, free) or `--provider anthropic` (paid; requires live
mode).

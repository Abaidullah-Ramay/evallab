# Product brief — EvalLab — LLM Evaluation & Regression Workbench

## Why
Teams deploy prompts and agents without repeatable quality baselines; results may regress silently when a model, prompt or retrieval configuration changes.

## Who
AI engineer and reviewer.

## Outcome
Run reproducible evaluations, compare prompt/model/retrieval configurations, measure quality/cost/latency and gate regressions using a standalone miniature LLM workload.

## Required v1 capabilities
- Seed a small standalone FAQ-grounding or structured extraction workload with documented baseline adapter and candidate adapter; does not import any other project.
- Versioned train/dev/holdout datasets, prompt/config hashes, run metadata and provider abstraction.
- Batch evaluation with deterministic checks (schema validity, exact/normalized answer, citation validity), optional calibrated LLM judge with rubric and disagreement review.
- Compare baseline versus candidate metrics by slice (answerable, unsupported, extraction), per-example output differences, latency distribution and token/cost estimates where measured.
- Regression gate with machine-readable report and nonzero exit status when configured thresholds fail; CI runs deterministic fixture checks, optional live evaluations only on user request.

## Non-goals
No fake live metrics, no automatic model purchasing, no sending sensitive data to third-party trace services, no dependence on sibling repositories or private data.

## Experience
Design around the intended work surface, not a generic blank chat screen. Start the user on a useful fictional scenario or sample dataset; show data provenance, progress, outcomes and errors. Provide keyboard-accessible controls and sensible loading/empty/error states. Public-facing demo must make the synthetic/fixture mode visible. Use domain-appropriate layout, a clean visual hierarchy and a clear action/result relationship.

## Main demonstration
Run baseline and candidate, inspect failed citations and format regressions, observe gate fail, then run improved candidate and compare results. Distinguish simulated fixture outputs from actual live provider evaluations.

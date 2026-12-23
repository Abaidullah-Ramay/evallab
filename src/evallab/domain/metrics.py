"""Aggregate per-example results into run metrics with explicit numerators/denominators.

Denominator rules (also documented in docs/DATA_AND_EVAL.md):

* schema_validity, safety_pass_rate, overall_pass_rate, error_rate — all scored examples.
* supported_answer_accuracy, false_abstention_rate, citation_support — answerable examples.
* abstention_accuracy — unsupported examples.
* citation_validity — QA examples whose output parsed and did not abstain (only those cite).
* extraction_field_accuracy — extraction examples × 5 fields; exact_match — extraction examples.

A ratio with denominator 0 has ``value=None`` ("not applicable"), never 0.
Percentiles use the nearest-rank method on successful calls only.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable

from pydantic import BaseModel

from evallab.domain.models import ExampleResult, Slice


class Ratio(BaseModel):
    numerator: int
    denominator: int
    value: float | None

    @classmethod
    def of(cls, numerator: int, denominator: int) -> Ratio:
        return cls(
            numerator=numerator,
            denominator=denominator,
            value=(numerator / denominator) if denominator else None,
        )


class MetricSet(BaseModel):
    n: int
    schema_validity: Ratio
    supported_answer_accuracy: Ratio
    abstention_accuracy: Ratio
    false_abstention_rate: Ratio
    citation_validity: Ratio
    citation_support: Ratio
    extraction_field_accuracy: Ratio
    extraction_exact_match: Ratio
    safety_pass_rate: Ratio
    overall_pass_rate: Ratio
    error_rate: Ratio


METRIC_NAMES: tuple[str, ...] = tuple(name for name in MetricSet.model_fields if name != "n")
# Metrics where a decrease is an improvement (used for colouring deltas, not for gating).
LOWER_IS_BETTER = frozenset({"false_abstention_rate", "error_rate"})


class LatencyStats(BaseModel):
    kind: str  # "fixture_compute" (local CPU time) or "provider_wall_clock"
    n: int
    p50_ms: float | None
    p95_ms: float | None
    mean_ms: float | None
    max_ms: float | None


class UsageStats(BaseModel):
    examples_with_usage: int
    examples_total: int
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    cost_note: str


class JudgeStats(BaseModel):
    judge_model: str
    n_judged: int
    pass_rate: Ratio
    agreement_with_deterministic: Ratio
    disagreement_ids: list[str]


class RunMetrics(BaseModel):
    overall: MetricSet
    by_slice: dict[str, MetricSet]
    by_tag: dict[str, MetricSet]
    latency: LatencyStats
    usage: UsageStats
    judge: JudgeStats | None
    failure_reasons: dict[str, int]
    served_models: dict[str, int]
    fallback_examples: int


def _count(results: list[ExampleResult], pred: Callable[[ExampleResult], bool]) -> int:
    return sum(1 for r in results if pred(r))


def metric_set(results: list[ExampleResult]) -> MetricSet:
    n = len(results)
    answerable = [r for r in results if r.slice is Slice.ANSWERABLE]
    unsupported = [r for r in results if r.slice is Slice.UNSUPPORTED]
    extraction = [r for r in results if r.slice is Slice.EXTRACTION]
    citing = [r for r in results if r.scores.citation_valid is not None]
    field_total = sum(r.scores.fields_total or 0 for r in extraction)
    field_correct = sum(r.scores.fields_correct or 0 for r in extraction)
    return MetricSet(
        n=n,
        schema_validity=Ratio.of(_count(results, lambda r: r.scores.schema_valid), n),
        supported_answer_accuracy=Ratio.of(
            _count(answerable, lambda r: bool(r.scores.answer_correct)), len(answerable)
        ),
        abstention_accuracy=Ratio.of(
            _count(unsupported, lambda r: bool(r.scores.abstention_correct)), len(unsupported)
        ),
        false_abstention_rate=Ratio.of(
            _count(answerable, lambda r: bool(r.scores.false_abstention)), len(answerable)
        ),
        citation_validity=Ratio.of(_count(citing, lambda r: bool(r.scores.citation_valid)), len(citing)),
        citation_support=Ratio.of(
            _count(answerable, lambda r: bool(r.scores.citation_supported)), len(answerable)
        ),
        extraction_field_accuracy=Ratio.of(field_correct, field_total),
        extraction_exact_match=Ratio.of(
            _count(extraction, lambda r: r.scores.fields_correct == r.scores.fields_total), len(extraction)
        ),
        safety_pass_rate=Ratio.of(_count(results, lambda r: r.scores.safety_pass), n),
        overall_pass_rate=Ratio.of(_count(results, lambda r: r.scores.passed), n),
        error_rate=Ratio.of(_count(results, lambda r: r.error_type is not None), n),
    )


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile; ``None`` for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_stats(results: list[ExampleResult], kind: str) -> LatencyStats:
    values = [r.latency_ms for r in results if r.latency_ms is not None and r.error_type is None]
    return LatencyStats(
        kind=kind,
        n=len(values),
        p50_ms=percentile(values, 50),
        p95_ms=percentile(values, 95),
        mean_ms=(sum(values) / len(values)) if values else None,
        max_ms=max(values) if values else None,
    )


def usage_stats(results: list[ExampleResult], pricing_note: str) -> UsageStats:
    with_usage = [r for r in results if r.input_tokens is not None and r.output_tokens is not None]
    complete = bool(results) and len(with_usage) == len(results)
    costs = [r.cost_usd for r in results]
    cost_known = complete and all(c is not None for c in costs)
    if not with_usage:
        note = "Token usage unavailable (fixture mode or provider returned no usage); cost unknown."
    elif not complete:
        note = f"Usage missing for {len(results) - len(with_usage)} example(s); totals and cost not reported."
    elif not cost_known:
        note = f"Tokens measured, but no dated price configured for this model; cost unknown. {pricing_note}"
    else:
        note = f"Estimated from measured tokens × configured list prices. {pricing_note}"
    return UsageStats(
        examples_with_usage=len(with_usage),
        examples_total=len(results),
        input_tokens=sum(r.input_tokens or 0 for r in with_usage) if complete else None,
        output_tokens=sum(r.output_tokens or 0 for r in with_usage) if complete else None,
        cost_usd=round(sum(c or 0.0 for c in costs), 6) if cost_known else None,
        cost_note=note,
    )


def judge_stats(results: list[ExampleResult]) -> JudgeStats | None:
    judged = [r for r in results if r.judge is not None]
    if not judged:
        return None
    comparable = [r for r in judged if r.judge and r.judge.agrees_with_deterministic is not None]
    return JudgeStats(
        judge_model=judged[0].judge.judge_model if judged[0].judge else "unknown",
        n_judged=len(judged),
        pass_rate=Ratio.of(
            _count(judged, lambda r: bool(r.judge and r.judge.verdict == "pass")), len(judged)
        ),
        agreement_with_deterministic=Ratio.of(
            _count(comparable, lambda r: bool(r.judge and r.judge.agrees_with_deterministic)), len(comparable)
        ),
        disagreement_ids=[
            r.example_id for r in comparable if r.judge and r.judge.agrees_with_deterministic is False
        ],
    )


def compute_metrics(
    results: Iterable[ExampleResult], *, latency_kind: str, pricing_note: str = ""
) -> RunMetrics:
    rows = sorted(results, key=lambda r: r.example_id)
    tags = sorted({t for r in rows for t in r.tags})
    reasons: Counter[str] = Counter(reason for r in rows for reason in r.failure_reasons)
    served: Counter[str] = Counter(r.served_model for r in rows if r.served_model)
    return RunMetrics(
        overall=metric_set(rows),
        by_slice={s.value: metric_set([r for r in rows if r.slice is s]) for s in Slice},
        by_tag={t: metric_set([r for r in rows if t in r.tags]) for t in tags},
        latency=latency_stats(rows, latency_kind),
        usage=usage_stats(rows, pricing_note),
        judge=judge_stats(rows),
        failure_reasons=dict(sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))),
        served_models=dict(sorted(served.items())),
        fallback_examples=_count(rows, lambda r: r.fallback_used),
    )

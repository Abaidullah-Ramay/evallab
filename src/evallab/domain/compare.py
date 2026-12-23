"""Baseline-vs-candidate comparison.

Comparisons are only meaningful on the same examples, so incompatible runs are rejected
(different dataset hash, split, or example set) instead of producing a misleading delta.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from evallab.domain.metrics import METRIC_NAMES, MetricSet, RunMetrics
from evallab.domain.models import ExampleResult, RunManifest


class ComparisonError(ValueError):
    """Runs cannot be compared (different data, split or example set)."""


class MetricDelta(BaseModel):
    metric: str
    baseline: float | None
    candidate: float | None
    delta_pp: float | None  # percentage points; None if either side is not applicable
    baseline_den: int
    candidate_den: int


ExampleChange = Literal["regressed", "fixed", "still_failing", "still_passing"]


class ExampleDiff(BaseModel):
    example_id: str
    slice: str
    tags: tuple[str, ...]
    change: ExampleChange
    baseline_passed: bool
    candidate_passed: bool
    baseline_reasons: list[str]
    candidate_reasons: list[str]
    baseline_output: str | None
    candidate_output: str | None
    output_changed: bool


class Comparison(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    baseline_config_id: str
    candidate_config_id: str
    dataset_id: str
    dataset_sha256: str
    split: str
    n_examples: int
    mode_note: str
    overall: list[MetricDelta]
    by_slice: dict[str, list[MetricDelta]]
    change_counts: dict[str, int]
    examples: list[ExampleDiff]


def _deltas(base: MetricSet, cand: MetricSet) -> list[MetricDelta]:
    out = []
    for name in METRIC_NAMES:
        b, c = getattr(base, name), getattr(cand, name)
        delta = None if b.value is None or c.value is None else round((c.value - b.value) * 100, 4)
        out.append(
            MetricDelta(
                metric=name,
                baseline=b.value,
                candidate=c.value,
                delta_pp=delta,
                baseline_den=b.denominator,
                candidate_den=c.denominator,
            )
        )
    return out


def check_compatible(base: RunManifest, cand: RunManifest) -> None:
    if base.dataset.sha256 != cand.dataset.sha256 or base.dataset.dataset_id != cand.dataset.dataset_id:
        raise ComparisonError("runs used different dataset versions; re-run both on the same dataset")
    if base.dataset.split != cand.dataset.split:
        raise ComparisonError(f"split mismatch: {base.dataset.split} vs {cand.dataset.split}")


def compare_runs(
    base_manifest: RunManifest,
    base_metrics: RunMetrics,
    base_results: list[ExampleResult],
    cand_manifest: RunManifest,
    cand_metrics: RunMetrics,
    cand_results: list[ExampleResult],
) -> Comparison:
    check_compatible(base_manifest, cand_manifest)
    base_by_id = {r.example_id: r for r in base_results}
    cand_by_id = {r.example_id: r for r in cand_results}
    if set(base_by_id) != set(cand_by_id):
        raise ComparisonError(
            "runs scored different example sets (was one run limited or incomplete?); "
            f"baseline={len(base_by_id)} candidate={len(cand_by_id)}"
        )

    diffs: list[ExampleDiff] = []
    for ex_id in sorted(base_by_id):
        b, c = base_by_id[ex_id], cand_by_id[ex_id]
        bp, cp = b.scores.passed, c.scores.passed
        change: ExampleChange = (
            "regressed"
            if bp and not cp
            else "fixed"
            if cp and not bp
            else "still_passing"
            if bp
            else "still_failing"
        )
        diffs.append(
            ExampleDiff(
                example_id=ex_id,
                slice=b.slice.value,
                tags=b.tags,
                change=change,
                baseline_passed=bp,
                candidate_passed=cp,
                baseline_reasons=b.failure_reasons,
                candidate_reasons=c.failure_reasons,
                baseline_output=b.raw_output,
                candidate_output=c.raw_output,
                output_changed=b.raw_output != c.raw_output,
            )
        )

    counts = dict.fromkeys(("regressed", "fixed", "still_failing", "still_passing"), 0)
    for d in diffs:
        counts[d.change] += 1

    modes = {base_manifest.mode, cand_manifest.mode}
    mode_note = (
        "Both runs are FIXTURE (simulated model) runs: deltas exercise the workbench, not real LLM quality."
        if modes == {"fixture"}
        else "Both runs are LIVE provider runs."
        if modes == {"live"}
        else "WARNING: comparing a fixture run with a live run — deltas mix simulated and measured outputs."
    )
    return Comparison(
        baseline_run_id=base_manifest.run_id,
        candidate_run_id=cand_manifest.run_id,
        baseline_config_id=base_manifest.config_id,
        candidate_config_id=cand_manifest.config_id,
        dataset_id=base_manifest.dataset.dataset_id,
        dataset_sha256=base_manifest.dataset.sha256,
        split=base_manifest.dataset.split.value,
        n_examples=len(diffs),
        mode_note=mode_note,
        overall=_deltas(base_metrics.overall, cand_metrics.overall),
        by_slice={
            s: _deltas(base_metrics.by_slice[s], cand_metrics.by_slice[s]) for s in base_metrics.by_slice
        },
        change_counts=counts,
        examples=diffs,
    )

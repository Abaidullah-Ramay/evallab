"""Metric aggregation, comparison and gate logic with hand-computed expectations."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from evallab.domain.compare import ComparisonError, compare_runs
from evallab.domain.gate import GatePolicy, evaluate_gate
from evallab.domain.metrics import compute_metrics, percentile
from evallab.domain.models import (
    DatasetRef,
    ExampleResult,
    ModelConfig,
    PipelineConfig,
    PromptConfig,
    RunManifest,
    Slice,
    Split,
)

MakeResult = Callable[..., ExampleResult]


def manifest(
    run_id: str, *, split: Split = Split.DEV, sha: str = "abc", status: str = "succeeded"
) -> RunManifest:
    cfg = PipelineConfig(
        id="cfg",
        description="d",
        prompt=PromptConfig(qa_template="qa_v1", extraction_template="extraction_v1"),
        model=ModelConfig(provider="anthropic", model="m"),
    )
    return RunManifest(
        run_id=run_id,
        created_at="t",
        status=status,
        mode="fixture",
        config_id="cfg",
        config_hash="h",  # type: ignore[arg-type]
        config=cfg,
        prompt_hashes={},
        dataset=DatasetRef(dataset_id="d", version="v1", sha256=sha, split=split, split_sha256="s"),
        n_examples=0,
        evallab_version="0",
    )


class TestMetrics:
    def test_known_values_and_denominators(self, make_result: MakeResult) -> None:
        results = [
            make_result("a1"),
            make_result("a2"),
            make_result("a3", passed=False),
            make_result("a4", passed=False, schema_valid=False, citation_valid=None),
            make_result("u1", Slice.UNSUPPORTED),
            make_result("u2", Slice.UNSUPPORTED, passed=False),
            make_result("e1", Slice.EXTRACTION),
            make_result("e2", Slice.EXTRACTION, passed=False),
        ]
        m = compute_metrics(results, latency_kind="fixture_compute").overall
        assert (m.schema_validity.numerator, m.schema_validity.denominator) == (7, 8)
        assert m.supported_answer_accuracy.value == pytest.approx(2 / 4)
        assert m.abstention_accuracy.value == pytest.approx(1 / 2)
        assert (m.citation_validity.numerator, m.citation_validity.denominator) == (3, 3)
        assert (m.extraction_field_accuracy.numerator, m.extraction_field_accuracy.denominator) == (8, 10)
        assert m.extraction_exact_match.value == pytest.approx(0.5)
        assert m.overall_pass_rate.value == pytest.approx(4 / 8)

    def test_empty_slice_is_not_applicable_not_zero(self, make_result: MakeResult) -> None:
        m = compute_metrics([make_result("a1")], latency_kind="fixture_compute")
        assert m.by_slice["extraction"].extraction_exact_match.value is None
        assert m.by_slice["extraction"].n == 0

    def test_percentile_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 21)]
        assert percentile(values, 50) == 10.0
        assert percentile(values, 95) == 19.0
        assert percentile([], 50) is None

    def test_unknown_usage_reports_unknown_cost(self, make_result: MakeResult) -> None:
        usage = compute_metrics([make_result("a1")], latency_kind="fixture_compute").usage
        assert usage.input_tokens is None and usage.cost_usd is None
        assert "unknown" in usage.cost_note

    def test_known_usage_sums_cost(self, make_result: MakeResult) -> None:
        rows = [
            make_result("a1").model_copy(
                update={"input_tokens": 100, "output_tokens": 10, "cost_usd": 0.001}
            ),
            make_result("a2").model_copy(update={"input_tokens": 50, "output_tokens": 5, "cost_usd": 0.0005}),
        ]
        usage = compute_metrics(rows, latency_kind="provider_wall_clock").usage
        assert (usage.input_tokens, usage.output_tokens) == (150, 15)
        assert usage.cost_usd == pytest.approx(0.0015)

    def test_partial_usage_does_not_report_partial_totals(self, make_result: MakeResult) -> None:
        rows = [
            make_result("a1").model_copy(
                update={"input_tokens": 100, "output_tokens": 10, "cost_usd": 0.001}
            ),
            make_result("a2"),
        ]
        usage = compute_metrics(rows, latency_kind="provider_wall_clock").usage
        assert usage.input_tokens is None and usage.cost_usd is None and usage.examples_with_usage == 1


class TestCompareAndGate:
    def _pair(
        self, make_result: MakeResult, cand_pass: list[bool]
    ) -> tuple[list[ExampleResult], list[ExampleResult]]:
        ids = [f"a{i}" for i in range(len(cand_pass))]
        base = [make_result(i) for i in ids]
        cand = [
            make_result(i, passed=p, raw="changed" if not p else "{}")
            for i, p in zip(ids, cand_pass, strict=True)
        ]
        return base, cand

    def _compare(self, base: list[ExampleResult], cand: list[ExampleResult], **kw: object):  # type: ignore[no-untyped-def]
        bm, cm = manifest("b", **kw), manifest("c", **kw)  # type: ignore[arg-type]
        return (
            compare_runs(
                bm,
                compute_metrics(base, latency_kind="x"),
                base,
                cm,
                compute_metrics(cand, latency_kind="x"),
                cand,
            ),
            bm,
            cm,
        )

    def test_change_classification(self, make_result: MakeResult) -> None:
        base, cand = self._pair(make_result, [True, False])
        cand_fixed = [*cand, make_result("a2")]
        base_failed = [*base, make_result("a2", passed=False)]
        cmp, _, _ = self._compare(base_failed, cand_fixed)
        assert cmp.change_counts == {"regressed": 1, "fixed": 1, "still_failing": 0, "still_passing": 1}
        assert next(e for e in cmp.examples if e.example_id == "a1").output_changed

    def test_incompatible_dataset_rejected(self, make_result: MakeResult) -> None:
        base, cand = self._pair(make_result, [True])
        with pytest.raises(ComparisonError, match="dataset"):
            compare_runs(
                manifest("b", sha="x"),
                compute_metrics(base, latency_kind="x"),
                base,
                manifest("c", sha="y"),
                compute_metrics(cand, latency_kind="x"),
                cand,
            )

    def test_different_example_sets_rejected(self, make_result: MakeResult) -> None:
        base, cand = self._pair(make_result, [True, True])
        with pytest.raises(ComparisonError, match="different example sets"):
            self._compare(base, cand[:1])

    @pytest.mark.parametrize(("n_fail", "expect_pass"), [(1, True), (2, False)])
    def test_accuracy_drop_boundary(self, make_result: MakeResult, n_fail: int, expect_pass: bool) -> None:
        # 20 answerable examples: 1 newly failing = -5.0 pp (allowed), 2 = -10.0 pp (blocked).
        base, cand = self._pair(make_result, [False] * n_fail + [True] * (20 - n_fail))
        cmp, bm, cm = self._compare(base, cand)
        report = evaluate_gate(GatePolicy(name="t"), cmp, bm, cm)
        check = next(c for c in report.checks if c.id == "supported_answer_accuracy_drop")
        assert check.passed is expect_pass

    def test_schema_and_safety_thresholds(self, make_result: MakeResult) -> None:
        base = [make_result(f"a{i}") for i in range(20)]
        cand = [make_result(f"a{i}") for i in range(18)] + [
            make_result("a18", schema_valid=False),
            make_result("a19", safety_pass=False),
        ]
        cmp, bm, cm = self._compare(base, cand)
        report = evaluate_gate(GatePolicy(name="t"), cmp, bm, cm)
        by_id = {c.id: c.passed for c in report.checks}
        assert by_id["schema_validity"] is True  # 19/20 = 0.95 meets >= 0.95
        assert by_id["safety_pass_rate"] is False
        assert report.passed is False

    def test_incomplete_run_fails_gate(self, make_result: MakeResult) -> None:
        base, cand = self._pair(make_result, [True])
        cmp, _, _ = self._compare(base, cand)
        report = evaluate_gate(GatePolicy(name="t"), cmp, manifest("b"), manifest("c", status="incomplete"))
        assert not next(c for c in report.checks if c.id == "runs_complete").passed

    def test_fallback_served_examples_fail_gate(self, make_result: MakeResult) -> None:
        base, cand = self._pair(make_result, [True])
        cmp, bm, cm = self._compare(base, cand)
        assert not evaluate_gate(GatePolicy(name="t"), cmp, bm, cm, candidate_fallback_examples=1).passed
        relaxed = GatePolicy(name="t", forbid_fallback_served=False)
        assert evaluate_gate(relaxed, cmp, bm, cm, candidate_fallback_examples=1).passed

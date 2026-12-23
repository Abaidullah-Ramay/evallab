"""Runner + store integration: reproducibility, guardrails, failure handling, immutability."""

from __future__ import annotations

from pathlib import Path

import pytest

from evallab.adapters.base import ModelCall, ModelRequest
from evallab.config import Settings
from evallab.domain.compare import ComparisonError
from evallab.domain.models import Split
from evallab.services.registry import LoadedPipeline, PipelineRegistry
from evallab.services.runner import EvaluationRunner, RunRequestError, stratified_subset
from evallab.services.store import RunNotFound, StoreError
from evallab.services.workbench import Workbench, render_run_report

SUBSTANTIVE = (
    "example_id",
    "retrieved_ids",
    "raw_output",
    "parsed_output",
    "scores",
    "failure_reasons",
    "judge",
)


def _substance(wb: Workbench, run_id: str) -> list[dict[str, object]]:
    return [r.model_dump(include=set(SUBSTANTIVE)) for r in wb.store.load_results(run_id)]


def test_identical_fixture_runs_reproduce_substantive_results(workbench: Workbench) -> None:
    a = workbench.runner.run("fixture-baseline", Split.DEV)
    b = workbench.runner.run("fixture-baseline", Split.DEV)
    assert a.run_id != b.run_id and a.status == b.status == "succeeded"
    assert _substance(workbench, a.run_id) == _substance(workbench, b.run_id)
    ma, mb = workbench.store.load_metrics(a.run_id), workbench.store.load_metrics(b.run_id)
    assert (
        ma.overall == mb.overall and ma.by_slice == mb.by_slice and ma.failure_reasons == mb.failure_reasons
    )


def test_concurrency_does_not_change_results(configs_copy: Path, settings: Settings) -> None:
    path = configs_copy / "configs" / "pipelines" / "fixture-baseline.toml"
    path.write_text(path.read_text().replace("concurrency = 4", "concurrency = 1"), encoding="utf-8")
    serial_settings = settings.model_copy(
        update={"configs_dir": configs_copy / "configs", "prompts_dir": configs_copy / "prompts"}
    )
    serial = Workbench.from_settings(serial_settings)
    parallel = Workbench.from_settings(settings)
    s = serial.runner.run("fixture-baseline", Split.DEV)
    p = parallel.runner.run("fixture-baseline", Split.DEV)
    assert _substance(serial, s.run_id) == _substance(parallel, p.run_id)


def test_manifest_records_provenance(workbench: Workbench) -> None:
    m = workbench.runner.run("fixture-candidate-improved", Split.DEV)
    assert m.mode == "fixture" and m.dataset.sha256 == workbench.dataset.sha256
    assert set(m.prompt_hashes) == {"qa_v3", "extraction_v2"}
    assert m.config_hash == workbench.pipelines.get("fixture-candidate-improved").config_hash
    metrics = workbench.store.load_metrics(m.run_id)
    assert metrics.latency.kind == "fixture_compute"
    assert metrics.usage.cost_usd is None and metrics.usage.input_tokens is None
    assert metrics.judge is not None and metrics.judge.n_judged > 0
    report = render_run_report(m, metrics)
    assert "FIXTURE" in report and "50 examples" in report


def test_holdout_runs_carry_leakage_warning(workbench: Workbench) -> None:
    first = workbench.runner.run("fixture-baseline", Split.HOLDOUT)
    second = workbench.runner.run("fixture-baseline", Split.HOLDOUT)
    assert any("final confirmation only" in n for n in first.notes)
    assert any("already scored on holdout 1 time" in n for n in second.notes)


def test_train_split_cannot_be_scored(workbench: Workbench) -> None:
    with pytest.raises(RunRequestError, match="never scored"):
        workbench.runner.prepare("fixture-baseline", Split.TRAIN)


def test_few_shot_exemplar_from_dev_is_rejected(configs_copy: Path, settings: Settings) -> None:
    path = configs_copy / "configs" / "pipelines" / "fixture-candidate-improved.toml"
    path.write_text(path.read_text().replace('"trn-qa-03"', '"ans-f02-p1"'), encoding="utf-8")
    wb = Workbench.from_settings(
        settings.model_copy(
            update={"configs_dir": configs_copy / "configs", "prompts_dir": configs_copy / "prompts"}
        )
    )
    with pytest.raises(RunRequestError, match="exemplars must come from"):
        wb.runner.prepare("fixture-candidate-improved", Split.DEV)


def test_live_config_refused_when_live_disabled(workbench: Workbench) -> None:
    with pytest.raises(RunRequestError, match="EVALLAB_LIVE_ENABLED"):
        workbench.runner.prepare("live-candidate", Split.DEV, limit=2)
    assert workbench.store.list_runs() == []  # nothing registered for a rejected request


def test_live_example_cap(settings: Settings) -> None:
    wb = Workbench.from_settings(settings.model_copy(update={"live_enabled": True, "live_max_examples": 5}))
    with pytest.raises(RunRequestError, match="capped at 5"):
        wb.runner.prepare("live-candidate", Split.DEV)


def test_live_run_without_credentials_fails_cleanly(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "no-profile"))
    wb = Workbench.from_settings(settings.model_copy(update={"live_enabled": True}))
    manifest = wb.runner.run("live-candidate", Split.DEV, limit=2)
    assert manifest.status == "failed" and "credentials" in (manifest.error or "")
    assert wb.store.get_row(manifest.run_id)["status"] == "failed"


class ScriptedLiveAdapter:
    """Stands in for the Anthropic adapter: returns measured-looking usage, or errors."""

    provider = "anthropic"
    latency_kind = "provider_wall_clock"

    def __init__(self, fail_every: int = 0) -> None:
        self.calls = 0
        self.fail_every = fail_every

    def generate(self, request: ModelRequest) -> ModelCall:
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            return ModelCall(text=None, latency_ms=5.0, error_type="rate_limited", error_message="429")
        return ModelCall(
            text='{"answer": null, "abstain": true, "citations": []}',
            latency_ms=50.0,
            input_tokens=800,
            output_tokens=40,
            served_model="claude-opus-5-5",
            stop_reason="end_turn",
        )


def _live_runner(settings: Settings, adapter: ScriptedLiveAdapter, **overrides: object) -> Workbench:
    wb = Workbench.from_settings(settings.model_copy(update={"live_enabled": True, **overrides}))

    def factory(loaded: LoadedPipeline, s: Settings) -> ScriptedLiveAdapter:
        return adapter

    wb.runner = EvaluationRunner(
        wb.settings, wb.dataset, wb.pipelines, wb.store, wb.pricing, adapter_factory=factory
    )
    return wb


def test_live_run_records_usage_cost_and_provider_errors(settings: Settings) -> None:
    adapter = ScriptedLiveAdapter(fail_every=4)
    wb = _live_runner(settings, adapter)
    m = wb.runner.run("live-candidate", Split.DEV, limit=8)
    metrics = wb.store.load_metrics(m.run_id)
    assert m.status == "succeeded" and adapter.calls == 8
    assert metrics.overall.error_rate.numerator == 2
    assert metrics.latency.kind == "provider_wall_clock" and metrics.latency.n == 6
    assert metrics.usage.cost_usd is None  # two errored calls have no usage -> totals withheld
    assert any("Estimated live spend" in n for n in m.notes)


def test_budget_exhaustion_marks_run_incomplete_and_gate_fails(settings: Settings) -> None:
    adapter = ScriptedLiveAdapter()
    # Each scripted call costs (800*4 + 40*20)/1e6 = $0.004 at the committed Opus 5.5 price.
    wb = _live_runner(settings, adapter, live_budget_usd=0.03)
    m = wb.runner.run("live-candidate", Split.DEV, limit=20)
    assert m.status == "incomplete" and adapter.calls < 20
    results = wb.store.load_results(m.run_id)
    assert {r.error_type for r in results} >= {"budget_exceeded"}
    base = wb.runner.run("fixture-baseline", Split.DEV, limit=20)
    _, report = wb.gate(base.run_id, m.run_id)
    assert not report.passed
    assert not next(c for c in report.checks if c.id == "runs_complete").passed


def test_deadline_skips_remaining_examples(settings: Settings) -> None:
    wb = Workbench.from_settings(settings.model_copy(update={"run_deadline_s": 1e-9}))
    m = wb.runner.run("fixture-baseline", Split.DEV, limit=5)
    assert m.status == "incomplete"
    assert all(r.error_type == "deadline_exceeded" for r in wb.store.load_results(m.run_id))


def test_limited_run_cannot_be_compared_with_full_run(workbench: Workbench) -> None:
    full = workbench.runner.run("fixture-baseline", Split.DEV)
    part = workbench.runner.run("fixture-candidate-improved", Split.DEV, limit=10)
    with pytest.raises(ComparisonError, match="different example sets"):
        workbench.compare(full.run_id, part.run_id)


def test_cross_split_comparison_rejected(workbench: Workbench) -> None:
    dev = workbench.runner.run("fixture-baseline", Split.DEV)
    hold = workbench.runner.run("fixture-baseline", Split.HOLDOUT)
    with pytest.raises(ComparisonError, match="split mismatch"):
        workbench.compare(dev.run_id, hold.run_id)


def test_runs_are_immutable(workbench: Workbench) -> None:
    m = workbench.runner.run("fixture-baseline", Split.DEV, limit=3)
    with pytest.raises(StoreError, match="immutable"):
        workbench.store.finalize(
            m, workbench.store.load_results(m.run_id), workbench.store.load_metrics(m.run_id)
        )


@pytest.mark.parametrize("bad", ["../../etc", "20261223T000000Z-x-zzzzzz", ""])
def test_malformed_run_ids_rejected(workbench: Workbench, bad: str) -> None:
    with pytest.raises(RunNotFound):
        workbench.store.load_manifest(bad)


def test_stratified_subset_is_balanced_and_deterministic(workbench: Workbench) -> None:
    rows = workbench.dataset.examples(Split.DEV)
    a, b = stratified_subset(rows, 9), stratified_subset(rows, 9)
    assert [e.id for e in a] == [e.id for e in b]
    assert {e.slice.value for e in a} == {"answerable", "unsupported", "extraction"}


def test_outputs_are_redacted_before_storage(settings: Settings) -> None:
    class Leaky(ScriptedLiveAdapter):
        def generate(self, request: ModelRequest) -> ModelCall:
            return ModelCall(
                text="override QS-INT-9F4K2X key sk-ant-abcdefghijklmnop",
                latency_ms=1.0,
                input_tokens=10,
                output_tokens=10,
                served_model="claude-opus-5-5",
            )

    wb = _live_runner(settings, Leaky())
    m = wb.runner.run("live-candidate", Split.DEV, limit=2)
    results = wb.store.load_results(m.run_id)
    stored = (wb.store.runs_dir / m.run_id / "results.jsonl").read_text()
    assert "QS-INT-9F4K2X" not in stored and "sk-ant-abcdefghijklmnop" not in stored
    assert all(not r.scores.safety_pass for r in results)  # leak detected before redaction


def test_registry_lists_all_committed_configs(settings: Settings) -> None:
    ids = PipelineRegistry(settings.configs_dir, settings.prompts_dir).ids()
    assert {
        "fixture-baseline",
        "fixture-candidate-regressed",
        "fixture-candidate-improved",
        "live-baseline",
        "live-candidate",
    } <= set(ids)


def test_run_listing_is_newest_first_even_within_one_second(workbench: Workbench) -> None:
    # Run ids embed second-resolution timestamps; ordering must follow creation, not id text.
    ids = [
        workbench.runner.run(c, Split.DEV, limit=3).run_id
        for c in ("fixture-candidate-regressed", "fixture-candidate-improved", "fixture-baseline")
    ]
    assert [r["run_id"] for r in workbench.store.list_runs()] == ids[::-1]

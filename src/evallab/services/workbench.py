"""Composition root and use cases shared by the CLI and the API.

Keeps wiring (which dataset, store, registries) in one place so both entry points behave
identically and tests can build a workbench against a temporary runtime directory.
"""

from __future__ import annotations

from dataclasses import dataclass

from evallab.config import Settings
from evallab.data.registry import Dataset, resolve_dataset
from evallab.domain.compare import Comparison, compare_runs
from evallab.domain.gate import GateReport, evaluate_gate
from evallab.domain.metrics import METRIC_NAMES, RunMetrics
from evallab.domain.models import RunManifest
from evallab.services.registry import GateRegistry, PipelineRegistry, PriceTable, load_pricing
from evallab.services.runner import EvaluationRunner
from evallab.services.store import RunStore


@dataclass
class Workbench:
    settings: Settings
    dataset: Dataset
    pipelines: PipelineRegistry
    gates: GateRegistry
    pricing: PriceTable
    store: RunStore
    runner: EvaluationRunner

    @classmethod
    def from_settings(cls, settings: Settings, dataset_id: str | None = None) -> Workbench:
        dataset = resolve_dataset(settings.data_dir, dataset_id)
        pipelines = PipelineRegistry(settings.configs_dir, settings.prompts_dir)
        pricing = load_pricing(settings.configs_dir)
        store = RunStore(settings.runtime_dir)
        runner = EvaluationRunner(settings, dataset, pipelines, store, pricing)
        return cls(settings, dataset, pipelines, GateRegistry(settings.configs_dir), pricing, store, runner)

    def compare(self, baseline_id: str, candidate_id: str) -> Comparison:
        return compare_runs(
            self.store.load_manifest(baseline_id),
            self.store.load_metrics(baseline_id),
            self.store.load_results(baseline_id),
            self.store.load_manifest(candidate_id),
            self.store.load_metrics(candidate_id),
            self.store.load_results(candidate_id),
        )

    def gate(
        self, baseline_id: str, candidate_id: str, gate_id: str = "default"
    ) -> tuple[Comparison, GateReport]:
        policy = self.gates.get(gate_id)
        comparison = self.compare(baseline_id, candidate_id)
        report = evaluate_gate(
            policy,
            comparison,
            self.store.load_manifest(baseline_id),
            self.store.load_manifest(candidate_id),
            candidate_fallback_examples=self.store.load_metrics(candidate_id).fallback_examples,
        )
        return comparison, report


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def render_run_report(manifest: RunManifest, metrics: RunMetrics) -> str:
    """Human-readable Markdown report for one run (denominators always shown)."""
    mode = (
        "FIXTURE (simulated model — not a measure of LLM quality)"
        if manifest.mode == "fixture"
        else "LIVE provider"
    )
    lines = [
        f"# Run report — {manifest.run_id}",
        "",
        f"- Mode: **{mode}**",
        f"- Config: `{manifest.config_id}` (hash `{manifest.config_hash[:12]}`)"
        + (f" — {manifest.config.label}" if manifest.config.label else ""),
        f"- Model: `{manifest.config.model.provider}:{manifest.config.model.model}`",
        f"- Dataset: `{manifest.dataset.dataset_id}/{manifest.dataset.version}` "
        f"(sha256 `{manifest.dataset.sha256[:12]}`), split **{manifest.dataset.split.value}**, "
        f"{manifest.n_examples} examples" + (f" (limit {manifest.limit})" if manifest.limit else ""),
        f"- Status: {manifest.status}; created {manifest.created_at}; finished {manifest.finished_at}",
        "",
        "| Metric | Value | Numerator / Denominator |",
        "|---|---|---|",
    ]
    for name in METRIC_NAMES:
        r = getattr(metrics.overall, name)
        lines.append(f"| {name} | {_pct(r.value)} | {r.numerator} / {r.denominator} |")
    lat = metrics.latency
    lines += [
        "",
        f"Latency ({lat.kind}, n={lat.n}): p50 {lat.p50_ms if lat.p50_ms is not None else 'n/a'} ms, "
        f"p95 {lat.p95_ms if lat.p95_ms is not None else 'n/a'} ms",
        "",
        f"Usage/cost: {metrics.usage.cost_note}"
        + (f" Total ${metrics.usage.cost_usd:.4f}." if metrics.usage.cost_usd is not None else ""),
        "",
        "## By slice",
        "",
        "| Slice | n | Pass rate | Schema valid |",
        "|---|---|---|---|",
    ]
    for name, ms in metrics.by_slice.items():
        lines.append(
            f"| {name} | {ms.n} | {_pct(ms.overall_pass_rate.value)} | {_pct(ms.schema_validity.value)} |"
        )
    if metrics.failure_reasons:
        lines += ["", "## Failure reasons", ""]
        lines += [f"- `{k}`: {v}" for k, v in metrics.failure_reasons.items()]
    if metrics.judge:
        j = metrics.judge
        lines += [
            "",
            "## Judge (advisory, not ground truth)",
            "",
            f"- {j.judge_model}: pass rate {_pct(j.pass_rate.value)}, agreement with deterministic checks "
            f"{_pct(j.agreement_with_deterministic.value)} "
            f"({j.agreement_with_deterministic.numerator}/{j.agreement_with_deterministic.denominator})",
        ]
    if manifest.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in manifest.notes]
    return "\n".join(lines) + "\n"

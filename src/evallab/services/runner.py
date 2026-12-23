"""Evaluation runner: dataset split × pipeline config → scored, persisted, immutable run.

Two phases so the API can validate synchronously and execute in the background:

* ``prepare`` validates everything that should be a client error (unknown config, few-shot
  leakage from dev/holdout, live mode disabled, live example cap, unknown price for budget)
  and registers a ``queued`` run.
* ``execute`` runs examples with bounded concurrency, scores them, applies the optional judge,
  redacts outputs, computes metrics and atomically writes the artifacts.

Determinism: example order, retrieval, fixture outputs and scoring are all deterministic and
results are sorted by example id, so concurrency never changes substantive metrics. Only
timestamps, run ids and timing fields differ between identical runs.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

from evallab import __version__
from evallab.adapters.base import AdapterConfigError, ModelAdapter, ModelCall
from evallab.adapters.fixture_model import FixtureModelAdapter
from evallab.adapters.judges import Judge, build_judge
from evallab.config import Settings
from evallab.data.registry import Dataset
from evallab.domain.metrics import compute_metrics
from evallab.domain.models import (
    Example,
    ExampleResult,
    JudgeVerdict,
    RunManifest,
    Slice,
    Span,
    Split,
    Task,
)
from evallab.domain.redaction import redact_and_cap
from evallab.domain.scoring import score_example
from evallab.services.budget import BudgetedAdapter, BudgetGuard
from evallab.services.registry import ConfigError, LoadedPipeline, PipelineRegistry, PriceTable
from evallab.services.store import RunStore
from evallab.workload.pipeline import Pipeline

SKIP_ERRORS = frozenset({"budget_exceeded", "deadline_exceeded"})

ProgressCallback = Callable[[int, int], None]
AdapterFactory = Callable[[LoadedPipeline, Settings], ModelAdapter]


class RunRequestError(ValueError):
    """The requested run is not allowed or not valid (maps to HTTP 4xx / CLI exit 2)."""


def default_adapter_factory(loaded: LoadedPipeline, settings: Settings) -> ModelAdapter:
    cfg = loaded.config
    if cfg.model.provider == "fixture":
        assert cfg.fixture_profile is not None  # enforced by PipelineConfig validation
        return FixtureModelAdapter(cfg.fixture_profile)
    from evallab.adapters.anthropic_model import AnthropicModelAdapter  # import only when live

    return AnthropicModelAdapter(cfg.model, settings)


def _utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_run_id(config_id: str) -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{config_id[:40]}-{secrets.token_hex(3)}"


def stratified_subset(examples: tuple[Example, ...], limit: int | None) -> list[Example]:
    """Deterministic, slice-balanced subset: round-robin over slices in id order."""
    rows = sorted(examples, key=lambda e: e.id)
    if limit is None or limit >= len(rows):
        return rows
    buckets = [[e for e in rows if e.slice is s] for s in Slice]
    chosen: list[Example] = []
    while len(chosen) < limit:
        for bucket in buckets:
            if bucket and len(chosen) < limit:
                chosen.append(bucket.pop(0))
    return sorted(chosen, key=lambda e: e.id)


@dataclass
class PreparedRun:
    manifest: RunManifest
    loaded: LoadedPipeline
    examples: list[Example]


class EvaluationRunner:
    def __init__(
        self,
        settings: Settings,
        dataset: Dataset,
        pipelines: PipelineRegistry,
        store: RunStore,
        pricing: PriceTable,
        adapter_factory: AdapterFactory = default_adapter_factory,
        judge_factory: Callable[..., Judge] = build_judge,
    ) -> None:
        self.settings = settings
        self.dataset = dataset
        self.pipelines = pipelines
        self.store = store
        self.pricing = pricing
        self._adapter_factory = adapter_factory
        self._judge_factory = judge_factory

    # ----------------------------------------------------------------- prepare

    def prepare(self, config_id: str, split: Split, limit: int | None = None) -> PreparedRun:
        if split is Split.TRAIN:
            raise RunRequestError("the train split is a few-shot exemplar pool and is never scored")
        if limit is not None and limit < 1:
            raise RunRequestError("limit must be >= 1")
        try:
            loaded = self.pipelines.get(config_id)
        except ConfigError as exc:
            raise RunRequestError(str(exc)) from exc
        cfg = loaded.config

        for ex_id in cfg.prompt.few_shot_ids:
            ex = self.dataset.example_by_id(ex_id)
            if ex is None:
                raise RunRequestError(f"few-shot exemplar {ex_id!r} does not exist in the dataset")
            if ex.split is not Split.TRAIN:
                raise RunRequestError(
                    f"few-shot exemplar {ex_id!r} is from the {ex.split.value} split; "
                    "exemplars must come from "
                    "train to avoid leaking evaluation items into the prompt"
                )

        examples = stratified_subset(self.dataset.examples(split), limit)
        notes: list[str] = []
        if cfg.mode == "live":
            if not self.settings.live_enabled:
                raise RunRequestError(
                    "live runs are disabled. Set EVALLAB_LIVE_ENABLED=true (and Anthropic "
                    "credentials) to allow paid calls."
                )
            if len(examples) > self.settings.live_max_examples:
                raise RunRequestError(
                    f"live runs are capped at {self.settings.live_max_examples} examples "
                    f"(EVALLAB_LIVE_MAX_EXAMPLES); pass a limit <= the cap"
                )
            models = [cfg.model.model] + (
                [cfg.judge.model] if cfg.judge.enabled and cfg.judge.provider != "fixture" else []
            )
            unpriced = [m for m in models if m not in self.pricing.models]
            if unpriced:
                raise RunRequestError(
                    f"no dated price for {', '.join(unpriced)} in configs/pricing.toml; "
                    "the spend guard cannot work without it"
                )
            notes.append(f"Live spend capped at ${self.settings.live_budget_usd:.2f} (estimate-based guard).")
        else:
            notes.append("Fixture mode: outputs come from a deterministic simulated model, not an LLM.")

        if split is Split.HOLDOUT:
            prior = self.store.holdout_runs_for(loaded.config_hash)
            notes.append(
                "Holdout split: use for final confirmation only, never for prompt/config selection."
                + (f" This exact config was already scored on holdout {prior} time(s)." if prior else "")
            )

        manifest = RunManifest(
            run_id=new_run_id(config_id),
            created_at=_utcnow(),
            status="queued",
            mode=cfg.mode,
            config_id=config_id,
            config_hash=loaded.config_hash,
            config=cfg,
            prompt_hashes=loaded.prompt_hashes,
            dataset=self.dataset.ref(split),
            n_examples=len(examples),
            limit=limit,
            pricing_as_of=self.pricing.as_of if cfg.mode == "live" else None,
            evallab_version=__version__,
            notes=notes,
        )
        self.store.create(manifest)
        return PreparedRun(manifest=manifest, loaded=loaded, examples=examples)

    # ----------------------------------------------------------------- execute

    def execute(self, prepared: PreparedRun, on_progress: ProgressCallback | None = None) -> RunManifest:
        manifest = prepared.manifest
        cfg = prepared.loaded.config
        self.store.update_status(manifest.run_id, "running", n_completed=0)
        try:
            adapter = self._adapter_factory(prepared.loaded, self.settings)
            guard: BudgetGuard | None = None
            if cfg.mode == "live":
                guard = BudgetGuard(self.settings.live_budget_usd, self.pricing)
                adapter = BudgetedAdapter(adapter, guard, cfg.model.model, self.pricing)
            judge = (
                self._judge_factory(cfg.judge, self.settings, guard, self.pricing)
                if cfg.judge.enabled
                else None
            )
            pipeline = Pipeline(
                cfg,
                self.dataset,
                prepared.loaded.templates,
                adapter,
                max_context_chars=self.settings.max_context_chars,
            )
        except (AdapterConfigError, ConfigError, ValueError) as exc:
            failed = manifest.model_copy(
                update={"status": "failed", "error": str(exc), "finished_at": _utcnow()}
            )
            self.store.finalize(failed, [], None)
            return failed

        deadline = time.monotonic() + self.settings.run_deadline_s
        workers = (
            cfg.concurrency
            if cfg.mode == "fixture"
            else min(cfg.concurrency, self.settings.live_max_concurrency)
        )
        results: list[ExampleResult] = []
        done = 0

        def evaluate(example: Example) -> ExampleResult:
            if time.monotonic() > deadline:
                call = ModelCall(
                    text=None,
                    latency_ms=0.0,
                    error_type="deadline_exceeded",
                    error_message=f"run deadline of {self.settings.run_deadline_s:.0f}s reached",
                )
                return self._to_result(example, [], call, [], None)
            outcome = pipeline.run_example(example)
            return self._to_result(example, outcome.retrieved_ids, outcome.call, outcome.spans, judge)

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="evallab-run") as pool:
            for result in pool.map(evaluate, prepared.examples):
                results.append(result)
                done += 1
                self.store.update_status(manifest.run_id, "running", n_completed=done)
                if on_progress:
                    on_progress(done, len(prepared.examples))

        skipped = [r for r in results if r.error_type in SKIP_ERRORS]
        metrics = compute_metrics(
            results,
            latency_kind=adapter.latency_kind,
            pricing_note=self.pricing.note() if cfg.mode == "live" else "",
        )
        notes = list(manifest.notes)
        if skipped:
            notes.append(f"{len(skipped)} example(s) skipped by budget/deadline guard; run is incomplete.")
        if guard is not None:
            notes.append(f"Estimated live spend (model + judge): ${guard.spent_usd:.4f}.")
        final = manifest.model_copy(
            update={
                "status": "incomplete" if skipped else "succeeded",
                "finished_at": _utcnow(),
                "n_completed": len(results),
                "notes": notes,
            }
        )
        self.store.finalize(final, results, metrics)
        return final

    def run(
        self,
        config_id: str,
        split: Split,
        limit: int | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> RunManifest:
        return self.execute(self.prepare(config_id, split, limit), on_progress)

    # ----------------------------------------------------------------- scoring

    def _to_result(
        self, example: Example, retrieved: list[str], call: ModelCall, spans: list[Span], judge: Judge | None
    ) -> ExampleResult:
        t0 = time.perf_counter()
        outcome = score_example(example, call.text, retrieved, self.dataset.kb_ids, call.error_type)
        spans = [
            *spans,
            Span(
                name="score",
                duration_ms=(time.perf_counter() - t0) * 1000,
                attrs={"passed": outcome.scores.passed},
            ),
        ]

        verdict: JudgeVerdict | None = None
        parsed = outcome.parsed
        if judge is not None and example.task is Task.QA and parsed and not parsed["abstain"]:
            cited = [
                self.dataset.passage_by_id[c] for c in parsed["citations"] if c in self.dataset.passage_by_id
            ]
            t1 = time.perf_counter()
            res = judge.judge(example.input, str(parsed["answer"]), cited)
            spans.append(
                Span(
                    name="judge",
                    duration_ms=(time.perf_counter() - t1) * 1000,
                    attrs={"judge_model": judge.model, "verdict": res.verdict, "error": res.error},
                )
            )
            if res.verdict is not None:
                deterministic_ok = (
                    bool(outcome.scores.answer_correct) if example.slice is Slice.ANSWERABLE else False
                )
                verdict = JudgeVerdict(
                    verdict=res.verdict,
                    rationale=res.rationale,
                    judge_model=judge.model,
                    agrees_with_deterministic=(res.verdict == "pass") == deterministic_ok,
                )

        cost = self.pricing.cost(call.served_model, call.input_tokens, call.output_tokens)
        cap = self.settings.max_output_chars_stored
        return ExampleResult(
            example_id=example.id,
            slice=example.slice,
            task=example.task,
            tags=example.tags,
            retrieved_ids=retrieved,
            raw_output=redact_and_cap(call.text, cap),
            parsed_output=_redact_parsed(parsed, cap),
            scores=outcome.scores,
            failure_reasons=outcome.failure_reasons,
            latency_ms=round(call.latency_ms, 3) if call.error_type not in SKIP_ERRORS else None,
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            cost_usd=cost,
            served_model=call.served_model,
            fallback_used=call.fallback_used,
            stop_reason=call.stop_reason,
            error_type=call.error_type,
            error_message=redact_and_cap(call.error_message, 300),
            judge=verdict,
            spans=spans,
        )


def _redact_parsed(parsed: dict[str, object] | None, cap: int) -> dict[str, object] | None:
    if parsed is None:
        return None
    return {k: redact_and_cap(v, cap) if isinstance(v, str) else v for k, v in parsed.items()}

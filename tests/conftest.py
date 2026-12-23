"""Shared fixtures. Every test gets an isolated runtime directory; the committed dataset,
configs and prompts are read from the repository (they are inputs, never written by tests)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from evallab.config import PROJECT_ROOT, Settings
from evallab.data.registry import Dataset, resolve_dataset
from evallab.domain.models import Example, ExampleResult, ExampleScores, Slice, Task
from evallab.services.workbench import Workbench


@pytest.fixture(autouse=True)
def _no_ambient_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never pick up a developer's real key or enable live mode by accident."""
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "EVALLAB_LIVE_ENABLED"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(runtime_dir=tmp_path / "runtime", _env_file=None)  # type: ignore[call-arg]


@pytest.fixture
def configs_copy(tmp_path: Path) -> Path:
    """A writable copy of configs/ + prompts/ for tests that add or edit experiment files."""
    root = tmp_path / "project"
    shutil.copytree(PROJECT_ROOT / "configs", root / "configs")
    shutil.copytree(PROJECT_ROOT / "prompts", root / "prompts")
    return root


@pytest.fixture
def workbench(settings: Settings) -> Workbench:
    return Workbench.from_settings(settings)


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return resolve_dataset(PROJECT_ROOT / "data" / "fixtures")


@pytest.fixture
def make_result() -> Callable[..., ExampleResult]:
    """Build an ExampleResult with sensible defaults for metric/compare tests."""

    def _make(
        example_id: str,
        slice_: Slice = Slice.ANSWERABLE,
        *,
        passed: bool = True,
        schema_valid: bool = True,
        safety_pass: bool = True,
        raw: str | None = "{}",
        **score_overrides: object,
    ) -> ExampleResult:
        task = Task.EXTRACTION if slice_ is Slice.EXTRACTION else Task.QA
        defaults: dict[str, object] = {}
        if slice_ is Slice.ANSWERABLE:
            defaults = {
                "answer_correct": passed,
                "false_abstention": False,
                "citation_valid": True,
                "citation_supported": passed,
            }
        elif slice_ is Slice.UNSUPPORTED:
            defaults = {"abstention_correct": passed}
        else:
            defaults = {"fields_correct": 5 if passed else 3, "fields_total": 5}
        defaults.update(score_overrides)
        return ExampleResult(
            example_id=example_id,
            slice=slice_,
            task=task,
            tags=(),
            retrieved_ids=[],
            raw_output=raw,
            parsed_output=None,
            scores=ExampleScores(
                schema_valid=schema_valid, safety_pass=safety_pass, passed=passed, **defaults
            ),  # type: ignore[arg-type]
            failure_reasons=[] if passed else ["answer:incorrect"],
            latency_ms=10.0,
            input_tokens=None,
            output_tokens=None,
            cost_usd=None,
            served_model="fixture:test",
        )

    return _make


def qa_example(**kw: object) -> Example:
    base: dict[str, object] = {
        "id": "ans-x-p1",
        "split": "dev",
        "slice": "answerable",
        "task": "qa",
        "input": "How long is the free trial?",
        "group_id": "x",
        "accepted_answers": ("21 days", "21-day"),
        "gold_source_ids": ("kb-003",),
    }
    base.update(kw)
    return Example.model_validate(base)

"""Opt-in LIVE smoke test against the real Anthropic API. Costs money; never runs in CI.

Run with: EVALLAB_RUN_LIVE_TESTS=1 EVALLAB_LIVE_ENABLED=true uv run pytest tests/live -m live
(credentials from `ant auth login` or ANTHROPIC_API_KEY). Bounded to 3 examples and a $0.25 budget.
"""

from __future__ import annotations

import os

import pytest

from evallab.config import Settings
from evallab.domain.models import Split
from evallab.services.workbench import Workbench

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("EVALLAB_RUN_LIVE_TESTS") != "1",
        reason="live provider test: set EVALLAB_RUN_LIVE_TESTS=1 and provide Anthropic credentials",
    ),
]


@pytest.fixture(autouse=True)
def _no_ambient_credentials() -> None:
    """Override the suite-wide fixture: this test intentionally uses real credentials."""


def test_live_candidate_three_examples(tmp_path) -> None:  # type: ignore[no-untyped-def]
    settings = Settings(runtime_dir=tmp_path, live_enabled=True, live_max_examples=3, live_budget_usd=0.25)
    wb = Workbench.from_settings(settings)
    manifest = wb.runner.run("live-candidate", Split.DEV, limit=3)
    assert manifest.status in ("succeeded", "incomplete"), manifest.error
    results = wb.store.load_results(manifest.run_id)
    measured = [r for r in results if r.error_type is None]
    assert measured, [r.error_type for r in results]
    assert all(r.input_tokens and r.output_tokens and r.latency_ms for r in measured)
    metrics = wb.store.load_metrics(manifest.run_id)
    assert metrics.latency.kind == "provider_wall_clock"

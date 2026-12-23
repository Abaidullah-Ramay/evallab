"""Model adapter contract shared by the fixture (simulated) and live implementations.

Adapters never raise for per-example provider failures: they return a ``ModelCall`` with
``error_type`` set so the run continues and the failure is counted in ``error_rate``.
Configuration problems (live mode disabled, no credentials) raise at construction time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from evallab.domain.models import Passage, Task


class AdapterConfigError(RuntimeError):
    """The adapter cannot be used as configured (e.g. live mode disabled, no credentials)."""


@dataclass(frozen=True)
class ModelRequest:
    task: Task
    example_input: str
    passages: tuple[Passage, ...]  # retrieved context, rank order (empty for extraction)
    system: str
    user: str
    output_schema: dict[str, Any] | None  # set when the config enables structured outputs
    max_tokens: int


@dataclass(frozen=True)
class ModelCall:
    text: str | None
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    served_model: str | None = None
    stop_reason: str | None = None
    fallback_used: bool = False
    request_id: str | None = None
    error_type: str | None = None
    error_message: str | None = None


class ModelAdapter(Protocol):
    provider: str
    #: what ``ModelCall.latency_ms`` measures: "fixture_compute" or "provider_wall_clock"
    latency_kind: str

    def generate(self, request: ModelRequest) -> ModelCall: ...

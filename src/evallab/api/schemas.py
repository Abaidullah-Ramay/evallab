"""HTTP request/response schemas that are not already domain models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from evallab.domain.compare import Comparison
from evallab.domain.gate import GateReport
from evallab.domain.metrics import RunMetrics
from evallab.domain.models import RunManifest


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class RunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    split: Literal["dev", "holdout"] = "dev"
    limit: int | None = Field(default=None, ge=1, le=1000)


class RunAccepted(BaseModel):
    run_id: str
    status: str
    mode: str
    n_examples: int
    notes: list[str]


class RunDetail(BaseModel):
    run_id: str
    status: str
    mode: str
    config_id: str
    split: str
    n_examples: int
    n_completed: int
    created_at: str
    finished_at: str | None
    error: str | None
    manifest: RunManifest | None = None
    metrics: RunMetrics | None = None


class ComparisonResponse(BaseModel):
    comparison: Comparison
    gate: GateReport


class SystemInfo(BaseModel):
    service: str
    version: str
    default_mode: Literal["fixture"]
    live_enabled: bool
    live_limits: dict[str, Any]
    hosted_tracing: Literal["disabled"]
    dataset: dict[str, Any]

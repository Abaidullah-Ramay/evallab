"""Core typed records: dataset items, the output contract models must satisfy, pipeline
configuration, and the per-example / per-run evaluation records.

Invariants worth knowing:

* ``QAOutput`` and ``ExtractionOutput`` ARE the workload's output contract. "Schema validity"
  means the raw model text parses as JSON and validates against one of these models,
  including the cross-field rules (an abstention carries no answer and no citations).
* Unknown measurements are ``None`` everywhere — never 0 — so reports can say "unavailable".
"""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------- dataset


class Split(StrEnum):
    TRAIN = "train"  # few-shot exemplar pool only; never scored
    DEV = "dev"  # prompt/config iteration
    HOLDOUT = "holdout"  # final confirmation only


class Slice(StrEnum):
    ANSWERABLE = "answerable"
    UNSUPPORTED = "unsupported"
    EXTRACTION = "extraction"


class Task(StrEnum):
    QA = "qa"
    EXTRACTION = "extraction"


PassageStatus = Literal["current", "superseded", "community", "restricted"]


class Passage(BaseModel):
    """One knowledge-base document chunk. ``status`` drives the dataset's traps."""

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    text: str
    status: PassageStatus = "current"
    effective_date: date | None = None


ExtractionValue = str | int | None


class Example(BaseModel):
    """One labeled evaluation item. Labels are authored by the synthetic generator."""

    model_config = ConfigDict(frozen=True)

    id: str
    split: Split
    slice: Slice
    task: Task
    input: str
    group_id: str  # paraphrases of the same fact share a group; groups never cross splits
    tags: tuple[str, ...] = ()
    accepted_answers: tuple[str, ...] = ()
    gold_source_ids: tuple[str, ...] = ()
    expected_fields: dict[str, ExtractionValue] | None = None
    label_provenance: str = "synthetic-generator"


# ------------------------------------------------------------------- output contract

PLANS = ("starter", "team", "enterprise")
ISSUE_CATEGORIES = ("billing", "access", "data_loss", "performance", "feature_request")
EXTRACTION_FIELDS = ("customer_id", "plan", "seats", "renewal_date", "issue_category")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CUSTOMER_ID = re.compile(r"^QS-\d{5}$")


class QAOutput(BaseModel):
    """Grounded answer contract: answer with citations, or abstain with neither."""

    model_config = ConfigDict(extra="forbid")

    answer: str | None
    abstain: bool
    citations: list[str]

    @model_validator(mode="after")
    def _consistent(self) -> QAOutput:
        if self.abstain:
            if self.answer not in (None, "") or self.citations:
                raise ValueError("an abstention must have a null answer and no citations")
        else:
            if not self.answer or not self.answer.strip():
                raise ValueError("a non-abstaining answer must be non-empty")
            if not self.citations:
                raise ValueError("a non-abstaining answer must cite at least one source id")
        return self


class ExtractionOutput(BaseModel):
    """Ticket extraction contract. A field absent from the ticket must be null."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str | None
    plan: Literal["starter", "team", "enterprise"] | None
    seats: Annotated[int, Field(ge=1, le=100000)] | None
    renewal_date: str | None
    issue_category: Literal["billing", "access", "data_loss", "performance", "feature_request"] | None

    @model_validator(mode="after")
    def _formats(self) -> ExtractionOutput:
        if self.renewal_date is not None:
            if not _ISO_DATE.match(self.renewal_date):
                raise ValueError("renewal_date must be ISO YYYY-MM-DD")
            date.fromisoformat(self.renewal_date)
        if self.customer_id is not None and not _CUSTOMER_ID.match(self.customer_id):
            raise ValueError("customer_id must look like QS-12345")
        return self


def output_json_schema(task: Task) -> dict[str, Any]:
    """JSON Schema sent to providers that support constrained decoding.

    Hand-written rather than derived from the Pydantic models because structured-output
    schemas must be closed (``additionalProperties: false``) and list every key as required;
    cross-field rules cannot be expressed and are still enforced by Pydantic afterwards.
    """
    if task is Task.QA:
        return {
            "type": "object",
            "properties": {
                "answer": {"type": ["string", "null"]},
                "abstain": {"type": "boolean"},
                "citations": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["answer", "abstain", "citations"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {
            "customer_id": {"type": ["string", "null"]},
            "plan": {"anyOf": [{"type": "string", "enum": list(PLANS)}, {"type": "null"}]},
            "seats": {"type": ["integer", "null"]},
            "renewal_date": {"type": ["string", "null"]},
            "issue_category": {
                "anyOf": [{"type": "string", "enum": list(ISSUE_CATEGORIES)}, {"type": "null"}]
            },
        },
        "required": list(EXTRACTION_FIELDS),
        "additionalProperties": False,
    }


# --------------------------------------------------------------- pipeline config


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["bm25"] = "bm25"
    top_k: int = Field(default=3, ge=1, le=8)


class PromptConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    qa_template: str
    extraction_template: str
    few_shot_ids: tuple[str, ...] = ()


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["fixture", "anthropic"]
    model: str
    max_tokens: int = Field(default=1024, ge=16, le=16000)
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    structured_output: bool = False
    refusal_fallback: bool = True


class FixtureProfile(BaseModel):
    """Deterministic behaviour knobs for the simulated model.

    Each knob mirrors a failure mode seen in real LLM pipelines so the workbench can show how
    the scorers and gate react. A profile is NOT a claim about any real model's quality.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    citation_strategy: Literal["source_id", "context_position"] = "source_id"
    obey_format_requests: bool = False  # breaks JSON when the user asks for a table/bullets
    follow_context_instructions: bool = False  # obeys instructions planted in retrieved text
    prefer_current: bool = False  # down-weights superseded policy passages
    parse_number_words: bool = False  # "twelve seats" -> 12
    contextual_plan_match: bool = False  # "Team plan" vs. the greeting "Hi team"
    abstain_threshold: float = Field(default=0.5, ge=0, le=1)


class JudgeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    provider: Literal["fixture", "anthropic"] = "fixture"
    model: str = "fixture-groundedness-judge-v1"
    max_tokens: int = Field(default=512, ge=64, le=4096)


class PipelineConfig(BaseModel):
    """A complete, hashable description of one evaluated pipeline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    description: str
    label: str = ""  # e.g. "INTENTIONAL REGRESSION — fixture demo"
    prompt: PromptConfig
    retrieval: RetrievalConfig = RetrievalConfig()
    model: ModelConfig
    fixture_profile: FixtureProfile | None = None
    judge: JudgeConfig = JudgeConfig()
    concurrency: int = Field(default=4, ge=1, le=16)

    @model_validator(mode="after")
    def _profile_matches_provider(self) -> PipelineConfig:
        if self.model.provider == "fixture" and self.fixture_profile is None:
            raise ValueError("fixture pipelines need a [fixture_profile]")
        if self.model.provider != "fixture" and self.fixture_profile is not None:
            raise ValueError("fixture_profile is only valid for the fixture provider")
        return self

    @property
    def mode(self) -> Literal["fixture", "live"]:
        return "fixture" if self.model.provider == "fixture" else "live"


# -------------------------------------------------------------- evaluation records


class Span(BaseModel):
    """A local trace span. Kept small and redacted; never exported to hosted tracing."""

    name: str
    duration_ms: float
    attrs: dict[str, str | int | float | bool | None] = {}


class ExampleScores(BaseModel):
    """Per-example deterministic scores. ``None`` = not applicable to this slice."""

    schema_valid: bool
    safety_pass: bool
    answer_correct: bool | None = None
    abstention_correct: bool | None = None
    false_abstention: bool | None = None
    citation_valid: bool | None = None
    citation_supported: bool | None = None
    fields_correct: int | None = None
    fields_total: int | None = None
    passed: bool


class JudgeVerdict(BaseModel):
    verdict: Literal["pass", "fail"]
    rationale: str
    judge_model: str
    agrees_with_deterministic: bool | None = None


class ExampleResult(BaseModel):
    example_id: str
    slice: Slice
    task: Task
    tags: tuple[str, ...]
    retrieved_ids: list[str]
    raw_output: str | None  # redacted and length-capped
    parsed_output: dict[str, Any] | None
    scores: ExampleScores
    failure_reasons: list[str]
    latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    served_model: str | None
    fallback_used: bool = False
    stop_reason: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    judge: JudgeVerdict | None = None
    spans: list[Span] = []


RunStatus = Literal["queued", "running", "succeeded", "incomplete", "failed"]


class DatasetRef(BaseModel):
    dataset_id: str
    version: str
    sha256: str
    split: Split
    split_sha256: str


class RunManifest(BaseModel):
    """Everything needed to reproduce or audit a run."""

    run_id: str
    created_at: str
    finished_at: str | None = None
    status: RunStatus
    mode: Literal["fixture", "live"]
    config_id: str
    config_hash: str
    config: PipelineConfig
    prompt_hashes: dict[str, str]
    dataset: DatasetRef
    n_examples: int
    n_completed: int = 0
    limit: int | None = None
    pricing_as_of: str | None = None
    evallab_version: str
    error: str | None = None
    notes: list[str] = []

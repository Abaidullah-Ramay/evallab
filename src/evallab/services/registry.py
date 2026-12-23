"""Loads versioned experiment definitions from ``configs/``: pipelines, gate policies, pricing.

The config hash covers every behaviour-affecting field plus the exact bytes of the prompt
templates it references, so editing a prompt file changes the hash even if the TOML did not
change. ``description`` and ``label`` are excluded: rewording documentation is not a new
experiment.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evallab.domain.gate import GatePolicy
from evallab.domain.models import PipelineConfig
from evallab.workload.prompts import PromptTemplate, load_template

_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")


class ConfigError(ValueError):
    """A configuration file is missing or invalid."""


@dataclass(frozen=True)
class LoadedPipeline:
    config: PipelineConfig
    templates: dict[str, PromptTemplate]
    config_hash: str
    path: Path

    @property
    def prompt_hashes(self) -> dict[str, str]:
        return {name: t.sha256 for name, t in sorted(self.templates.items())}


def _read_toml(path: Path) -> dict[str, object]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path.name}: invalid TOML ({exc})") from exc


def config_hash(config: PipelineConfig, templates: dict[str, PromptTemplate]) -> str:
    payload = {
        "config": config.model_dump(mode="json", exclude={"description", "label"}),
        "prompts": {name: t.sha256 for name, t in sorted(templates.items())},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class PipelineRegistry:
    def __init__(self, configs_dir: Path, prompts_dir: Path) -> None:
        self._dir = configs_dir / "pipelines"
        self._prompts_dir = prompts_dir

    def ids(self) -> list[str]:
        return sorted(p.stem for p in self._dir.glob("*.toml")) if self._dir.is_dir() else []

    def get(self, config_id: str) -> LoadedPipeline:
        if not _ID.match(config_id):  # also blocks path traversal via the id
            raise ConfigError(f"invalid config id {config_id!r}")
        path = self._dir / f"{config_id}.toml"
        if not path.is_file():
            raise ConfigError(f"unknown pipeline config {config_id!r}")
        try:
            config = PipelineConfig.model_validate(_read_toml(path))
        except ValidationError as exc:
            raise ConfigError(f"{path.name}: {exc.errors()[0]['msg']} at {exc.errors()[0]['loc']}") from exc
        if config.id != config_id:
            raise ConfigError(f"{path.name}: id {config.id!r} must match the file name")
        names = {config.prompt.qa_template, config.prompt.extraction_template}
        try:
            templates = {n: load_template(self._prompts_dir, n) for n in sorted(names)}
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        return LoadedPipeline(
            config=config, templates=templates, config_hash=config_hash(config, templates), path=path
        )

    def all(self) -> list[LoadedPipeline]:
        return [self.get(i) for i in self.ids()]


class GateRegistry:
    def __init__(self, configs_dir: Path) -> None:
        self._dir = configs_dir / "gates"

    def ids(self) -> list[str]:
        return sorted(p.stem for p in self._dir.glob("*.toml")) if self._dir.is_dir() else []

    def get(self, gate_id: str) -> GatePolicy:
        if not _ID.match(gate_id):
            raise ConfigError(f"invalid gate id {gate_id!r}")
        path = self._dir / f"{gate_id}.toml"
        if not path.is_file():
            raise ConfigError(f"unknown gate policy {gate_id!r}")
        try:
            return GatePolicy.model_validate(_read_toml(path))
        except ValidationError as exc:
            raise ConfigError(f"{path.name}: {exc.errors()[0]['msg']}") from exc


class ModelPrice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_usd_per_mtok: float = Field(ge=0)
    output_usd_per_mtok: float = Field(ge=0)


class PriceTable(BaseModel):
    """Dated list prices. Costs computed from it are estimates (no caching/batch discounts)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    as_of: str
    source: str
    currency: str = "USD"
    models: dict[str, ModelPrice] = {}

    def cost(self, model: str | None, input_tokens: int | None, output_tokens: int | None) -> float | None:
        if model is None or input_tokens is None or output_tokens is None or model not in self.models:
            return None
        price = self.models[model]
        return (
            input_tokens * price.input_usd_per_mtok + output_tokens * price.output_usd_per_mtok
        ) / 1_000_000

    def note(self) -> str:
        return f"Prices as of {self.as_of} ({self.source})."


def load_pricing(configs_dir: Path) -> PriceTable:
    path = configs_dir / "pricing.toml"
    if not path.is_file():
        return PriceTable(as_of="unknown", source="no pricing.toml; all costs unknown")
    try:
        return PriceTable.model_validate(_read_toml(path))
    except ValidationError as exc:
        raise ConfigError(f"pricing.toml: {exc.errors()[0]['msg']}") from exc

"""Runtime settings loaded from environment variables (prefix ``EVALLAB_``) or a project ``.env``.

Only infrastructure and safety limits live here. Experiment definitions (pipelines, gates,
pricing) are versioned TOML files under ``configs/`` so they are hashed into run provenance.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Process-wide settings. Every live-provider limit has a conservative default."""

    model_config = SettingsConfigDict(
        env_prefix="EVALLAB_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data" / "fixtures"
    configs_dir: Path = PROJECT_ROOT / "configs"
    prompts_dir: Path = PROJECT_ROOT / "prompts"
    runtime_dir: Path = PROJECT_ROOT / "runtime"

    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8109, ge=1, le=65535)
    api_url: str = "http://127.0.0.1:8109"

    # Background evaluation jobs started through the API. One at a time keeps a laptop
    # responsive and makes live spend easy to reason about.
    max_parallel_runs: int = Field(default=1, ge=1, le=4)

    # --- Live provider guardrails -------------------------------------------------
    # Live runs are refused unless this is explicitly true, even if credentials exist.
    live_enabled: bool = False
    # Read from ANTHROPIC_API_KEY (environment or .env; no EVALLAB_ prefix). SecretStr keeps it
    # out of reprs and logs. When unset, the SDK's own resolution applies (e.g. `ant auth login`).
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY"), repr=False
    )
    live_max_examples: int = Field(default=20, ge=1, le=200)
    live_max_tokens: int = Field(default=2048, ge=64, le=16000)
    live_max_concurrency: int = Field(default=4, ge=1, le=8)
    live_timeout_s: float = Field(default=60.0, gt=0, le=600)
    live_max_retries: int = Field(default=2, ge=0, le=5)
    live_budget_usd: float = Field(default=1.00, ge=0)
    run_deadline_s: float = Field(default=900.0, gt=0)

    # Input bounds applied to every pipeline (fixture or live).
    max_context_chars: int = Field(default=12000, ge=500)
    max_output_chars_stored: int = Field(default=4000, ge=200)

    @field_validator("data_dir", "configs_dir", "prompts_dir", "runtime_dir", "project_root")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return value.expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings for the API process; tests construct ``Settings`` directly."""
    return Settings()

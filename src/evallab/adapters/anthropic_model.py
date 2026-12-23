"""Live model adapter: Anthropic Messages API via the official ``anthropic`` SDK (2.x).

Guardrails enforced here (in code, not in prompts):

* Refuses to construct unless ``EVALLAB_LIVE_ENABLED=true`` and credentials resolve.
* ``max_tokens`` is clamped to ``EVALLAB_LIVE_MAX_TOKENS``; SDK timeout and retry count come
  from settings (the SDK retries only transient failures, with backoff).
* ``stop_reason`` is checked before reading content; a refusal is recorded as an error, not
  scored as an answer.
* With ``refusal_fallback`` the server-side fallback beta is used and the model that actually
  answered is recorded per example, so a fallback never silently changes what was measured.

API surface verified against the installed SDK (``output_config.effort/format``, beta
``fallbacks``, ``usage.iterations``) on 2026-12-23.
"""

from __future__ import annotations

import time
from typing import Any

import anthropic

from evallab.adapters.base import AdapterConfigError, ModelCall, ModelRequest
from evallab.config import Settings
from evallab.domain.models import ModelConfig

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models documented as accepting ``fallbacks: "default"``. Others run without fallback.
FALLBACK_CAPABLE = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)


def build_client(settings: Settings) -> anthropic.Anthropic:
    if not settings.live_enabled:
        raise AdapterConfigError(
            "live provider runs are disabled; set EVALLAB_LIVE_ENABLED=true to allow paid API calls"
        )
    explicit_key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    try:
        client = anthropic.Anthropic(
            api_key=explicit_key, timeout=settings.live_timeout_s, max_retries=settings.live_max_retries
        )
    except anthropic.CredentialsError as exc:  # e.g. a named profile that does not exist
        raise AdapterConfigError(f"Anthropic credentials could not be loaded: {exc}") from exc
    if not (client.api_key or client.auth_token or client.credentials):
        raise AdapterConfigError(
            "no Anthropic credentials found; run `ant auth login` or set ANTHROPIC_API_KEY in .env"
        )
    return client


def _error_type(exc: Exception) -> str:
    # Most specific first; class names are stable SDK API.
    mapping: tuple[tuple[type[Exception], str], ...] = (
        (anthropic.AuthenticationError, "auth_error"),
        (anthropic.PermissionDeniedError, "permission_denied"),
        (anthropic.NotFoundError, "model_not_found"),
        (anthropic.RateLimitError, "rate_limited"),
        (anthropic.BadRequestError, "bad_request"),
        (anthropic.APITimeoutError, "timeout"),
        (anthropic.APIConnectionError, "connection_error"),
        (anthropic.APIStatusError, "api_error"),
    )
    for cls, name in mapping:
        if isinstance(exc, cls):
            return name
    return "provider_error"


class AnthropicModelAdapter:
    provider = "anthropic"
    latency_kind = "provider_wall_clock"

    def __init__(
        self, model: ModelConfig, settings: Settings, client: anthropic.Anthropic | None = None
    ) -> None:
        self._cfg = model
        self._max_tokens = min(model.max_tokens, settings.live_max_tokens)
        self._client = client or build_client(settings)
        self._use_fallback = model.refusal_fallback and model.model in FALLBACK_CAPABLE

    def _kwargs(self, request: ModelRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._cfg.model,
            "max_tokens": min(request.max_tokens, self._max_tokens),
            "system": request.system,
            "messages": [{"role": "user", "content": request.user}],
        }
        output_config: dict[str, Any] = {}
        if self._cfg.effort:
            output_config["effort"] = self._cfg.effort
        if request.output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.output_schema}
        if output_config:
            kwargs["output_config"] = output_config
        return kwargs

    def generate(self, request: ModelRequest) -> ModelCall:
        kwargs = self._kwargs(request)
        start = time.perf_counter()
        try:
            if self._use_fallback:
                response: Any = self._client.beta.messages.create(
                    betas=[FALLBACK_BETA], fallbacks="default", **kwargs
                )
            else:
                response = self._client.messages.create(**kwargs)
        except anthropic.APIError as exc:
            return ModelCall(
                text=None,
                latency_ms=(time.perf_counter() - start) * 1000,
                error_type=_error_type(exc),
                error_message=str(getattr(exc, "message", exc))[:300],
            )
        latency = (time.perf_counter() - start) * 1000

        usage = response.usage
        iterations = getattr(usage, "iterations", None) or []
        fallback_used = any(getattr(it, "type", None) == "fallback_message" for it in iterations)
        common: dict[str, Any] = {
            "latency_ms": latency,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "served_model": response.model,
            "stop_reason": response.stop_reason,
            "fallback_used": fallback_used,
            "request_id": getattr(response, "_request_id", None),
        }
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            return ModelCall(text=None, error_type="refusal", error_message=f"category={category}", **common)

        text = "".join(block.text for block in response.content if block.type == "text")
        # A max_tokens stop keeps the (probably truncated) text: it is scored and will fail
        # schema validation, which is the honest outcome.
        return ModelCall(text=text, **common)

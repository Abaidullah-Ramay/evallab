"""Contract tests for the live adapter and live judge.

They use the real ``anthropic`` SDK with an ``httpx2.MockTransport``, so request serialization
(headers, body shape) and response parsing are exercised exactly as in production — without
any network call or credentials.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest

from evallab.adapters.anthropic_model import AnthropicModelAdapter, build_client
from evallab.adapters.base import AdapterConfigError, ModelRequest
from evallab.adapters.judges import AnthropicJudge
from evallab.config import Settings
from evallab.domain.models import JudgeConfig, ModelConfig, Passage, Task, output_json_schema

Handler = Callable[[httpx2.Request], httpx2.Response]


def message(
    text: str, *, stop: str = "end_turn", model: str = "claude-opus-5-5", **extra: Any
) -> dict[str, Any]:
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }
    body.update(extra)
    return body


def client_with(handler: Handler) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key="sk-ant-test-not-a-real-key",
        base_url="http://anthropic.test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )


def request(structured: bool = True) -> ModelRequest:
    return ModelRequest(
        task=Task.QA,
        example_input="q",
        passages=(),
        system="SYS",
        user="USER",
        output_schema=output_json_schema(Task.QA) if structured else None,
        max_tokens=5000,
    )


@pytest.fixture
def live_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"live_enabled": True, "live_max_tokens": 512})


def test_request_shape_with_structured_output_and_fallback(live_settings: Settings) -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen["beta"] = req.headers.get("anthropic-beta")
        seen["body"] = json.loads(req.content)
        return httpx2.Response(
            200,
            json=message('{"answer": null, "abstain": true, "citations": []}'),
            headers={"request-id": "req_123"},
        )

    cfg = ModelConfig(provider="anthropic", model="claude-opus-5-5", effort="low", structured_output=True)
    call = AnthropicModelAdapter(cfg, live_settings, client=client_with(handler)).generate(request())

    body = seen["body"]
    assert seen["beta"] == "server-side-fallback-2026-07-01"
    assert body["fallbacks"] == "default"
    assert body["max_tokens"] == 512  # clamped by EVALLAB_LIVE_MAX_TOKENS
    assert body["system"] == "SYS" and body["messages"] == [{"role": "user", "content": "USER"}]
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "thinking" not in body and "temperature" not in body
    assert call.text is not None and json.loads(call.text)["abstain"] is True
    assert (call.input_tokens, call.output_tokens, call.served_model) == (120, 30, "claude-opus-5-5")
    assert call.request_id == "req_123" and call.fallback_used is False and call.error_type is None


def test_fallback_detected_from_usage_iterations(live_settings: Settings) -> None:
    usage = {
        "input_tokens": 50,
        "output_tokens": 10,
        "iterations": [{"type": "fallback_message", "input_tokens": 50, "output_tokens": 10}],
    }

    def handler(req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=message("{}", model="claude-opus-4-8", usage=usage))

    cfg = ModelConfig(provider="anthropic", model="claude-opus-5-5")
    call = AnthropicModelAdapter(cfg, live_settings, client=client_with(handler)).generate(request())
    assert call.fallback_used is True and call.served_model == "claude-opus-4-8"


def test_model_without_fallback_support_uses_plain_endpoint(live_settings: Settings) -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen["beta"] = req.headers.get("anthropic-beta")
        seen["body"] = json.loads(req.content)
        return httpx2.Response(200, json=message("{}", model="claude-haiku-5-5"))

    cfg = ModelConfig(provider="anthropic", model="claude-haiku-5-5", refusal_fallback=True)
    AnthropicModelAdapter(cfg, live_settings, client=client_with(handler)).generate(request(structured=False))
    assert seen["beta"] is None and "fallbacks" not in seen["body"] and "output_config" not in seen["body"]


def test_refusal_is_an_error_not_an_answer(live_settings: Settings) -> None:
    def handler(req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json=message(
                "", stop="refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": None}
            ),
        )

    cfg = ModelConfig(provider="anthropic", model="claude-opus-5-5", refusal_fallback=False)
    call = AnthropicModelAdapter(cfg, live_settings, client=client_with(handler)).generate(request())
    assert call.text is None and call.error_type == "refusal" and "cyber" in (call.error_message or "")


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "auth_error"),
        (404, "model_not_found"),
        (429, "rate_limited"),
        (400, "bad_request"),
        (500, "api_error"),
    ],
)
def test_http_errors_are_classified(live_settings: Settings, status: int, expected: str) -> None:
    def handler(req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": "boom"}})

    cfg = ModelConfig(provider="anthropic", model="claude-opus-5-5", refusal_fallback=False)
    call = AnthropicModelAdapter(cfg, live_settings, client=client_with(handler)).generate(request())
    assert call.error_type == expected and call.text is None


def test_connection_failure_is_classified(live_settings: Settings) -> None:
    def handler(req: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("network down", request=req)

    cfg = ModelConfig(provider="anthropic", model="claude-opus-5-5", refusal_fallback=False)
    call = AnthropicModelAdapter(cfg, live_settings, client=client_with(handler)).generate(request())
    assert call.error_type == "connection_error"


def test_build_client_refuses_when_live_disabled(settings: Settings) -> None:
    with pytest.raises(AdapterConfigError, match="EVALLAB_LIVE_ENABLED"):
        build_client(settings)


def test_build_client_refuses_without_credentials(
    live_settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    # Point profile lookup at an empty directory so a developer's `ant auth login` is not found.
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(AdapterConfigError, match="credentials"):
        build_client(live_settings)


def test_api_key_from_dotenv_reaches_client_and_stays_secret(tmp_path: Any) -> None:
    # A key placed only in .env (not exported) must still be used, and never rendered.
    fake = "sk-ant-test-" + "x" * 20
    env_file = tmp_path / ".env"
    env_file.write_text(f"ANTHROPIC_API_KEY={fake}\nEVALLAB_LIVE_ENABLED=true\n", encoding="utf-8")
    loaded = Settings(_env_file=env_file, runtime_dir=tmp_path)  # type: ignore[call-arg]
    assert loaded.live_enabled is True
    assert fake not in repr(loaded)
    assert fake not in loaded.model_dump_json()
    client = build_client(loaded)
    assert client.api_key == fake


def test_live_judge_parses_structured_verdict(live_settings: Settings) -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(req.content)
        return httpx2.Response(
            200, json=message('{"verdict": "fail", "rationale": "Cites a superseded policy."}')
        )

    judge = AnthropicJudge(
        JudgeConfig(enabled=True, provider="anthropic", model="claude-opus-5-5"),
        live_settings,
        client=client_with(handler),
    )
    res = judge.judge("q?", "14 days", [Passage(id="kb-002", title="t", text="14 days", status="superseded")])
    assert res.verdict == "fail" and res.error is None
    assert seen["body"]["output_config"]["format"]["schema"]["required"] == ["verdict", "rationale"]
    assert "status=superseded" in seen["body"]["messages"][0]["content"]


def test_live_judge_invalid_output_is_an_error(live_settings: Settings) -> None:
    def handler(req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=message("not json"))

    judge = AnthropicJudge(
        JudgeConfig(enabled=True, provider="anthropic", model="claude-opus-5-5"),
        live_settings,
        client=client_with(handler),
    )
    res = judge.judge("q", "a", [])
    assert res.verdict is None and res.error == "invalid_judge_output"

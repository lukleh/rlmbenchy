from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest
from dspy.lm15 import Message, Request
from dspy.utils.exceptions import (
    ContextWindowExceededError as DspyContextWindowExceededError,
)
from litellm import ContextWindowExceededError as LitellmContextWindowExceededError

from rlmbenchy.lm_config import validate_supported_parameters_for_openrouter
from rlmbenchy.rlm.lm import ChatGPTResponsesEngine, build_lm, resolve_model_api_key
from rlmbenchy.workbench.config import load_lm_profile


def test_load_config_parses_optional_lm_auth_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "chatgpt.toml"
    config_path.write_text(
        """
[lm]
api_base = "https://chatgpt.com/backend-api/codex"
model = "chatgpt/gpt-6.2-sol"
api_key_env = "CHATGPT_TEST_KEY"
""".strip(),
        encoding="utf-8",
    )

    config = load_lm_profile(config_path)

    assert config.api_base == "https://chatgpt.com/backend-api/codex"
    assert config.model == "chatgpt/gpt-6.2-sol"
    assert config.api_key is None
    assert config.api_key_env == "CHATGPT_TEST_KEY"


def test_load_config_preserves_reasoning_effort_without_allowlist(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "chatgpt_custom_effort.toml"
    config_path.write_text(
        """
[lm]
api_base = "https://chatgpt.com/backend-api/codex"
model = "chatgpt/gpt-6.2-sol"

[lm.request]
reasoning = { effort = "future-tier" }
""".strip(),
        encoding="utf-8",
    )

    config = load_lm_profile(config_path)

    assert config.request_kwargs["reasoning"] == {"effort": "future-tier"}


def test_load_config_parses_explicit_lm_transport(tmp_path: Path) -> None:
    config_path = tmp_path / "chatgpt_transport.toml"
    config_path.write_text(
        """
[lm]
api_base = "https://chatgpt.com/backend-api/codex"
model = "chatgpt/gpt-6.2-sol"
transport = "chatgpt_responses"
""".strip(),
        encoding="utf-8",
    )

    config = load_lm_profile(config_path)

    assert config.lm_transport == "chatgpt_responses"


def test_resolve_model_api_key_from_named_env(monkeypatch):
    monkeypatch.setenv("CHATGPT_TEST_KEY", "test-value")

    resolved = resolve_model_api_key(
        api_base="https://chatgpt.com/backend-api/codex",
        api_key_env="CHATGPT_TEST_KEY",
    )

    assert resolved == "test-value"


def test_resolve_model_api_key_prefers_env_over_explicit_key(monkeypatch) -> None:
    monkeypatch.setenv("CHATGPT_TEST_KEY", "test-value")

    resolved = resolve_model_api_key(
        api_base="https://chatgpt.com/backend-api/codex",
        api_key="config-key",
        api_key_env="CHATGPT_TEST_KEY",
    )

    assert resolved == "test-value"


def test_resolve_model_api_key_defaults_blank_for_non_chatgpt_non_openrouter() -> None:
    resolved = resolve_model_api_key(
        api_base="https://example.com/v1",
    )

    assert resolved == ""


def test_resolve_model_api_key_from_codex_auth(monkeypatch, tmp_path: Path) -> None:
    codex_home = tmp_path / ".codex"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    auth_file = codex_home / "auth.json"
    auth_file.parent.mkdir(parents=True)
    auth_file.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": (
                        "eyJhbGciOiJIUzI1NiJ9."
                        "eyJleHAiOjQxMDI0NDQ4MDAsImh0dHBzOi8vYXBpLm9wZW5haS5jb20vYXV0aCI6eyJjaGF0Z3B0X2FjY291bnRfaWQiOiJhY2N0XzEyMyJ9fQ."
                        "signature"
                    ),
                    "refresh_token": "refresh-123",
                    "id_token": "id-token-123",
                    "account_id": "acct_123",
                }
            }
        ),
        encoding="utf-8",
    )

    resolved = resolve_model_api_key(
        api_base="https://chatgpt.com/backend-api/codex",
    )

    assert resolved.startswith("eyJhbGciOiJIUzI1NiJ9.")


_CHATGPT_API_BASE = "https://chatgpt.com/backend-api/codex"


def _chatgpt_lm(**request_kwargs: object) -> dspy.LM:
    return build_lm(
        api_base=_CHATGPT_API_BASE,
        model="chatgpt/gpt-6.2-sol",
        api_key="access-123",
        request_kwargs=dict(request_kwargs),
        num_retries=0,
    )


class _FakeResponsesStream:
    """LiteLLM Responses stream stand-in that completes with a fixed payload."""

    def __init__(self, payload: dict[str, object]) -> None:
        self.completed_response = SimpleNamespace(response=payload)

    def __iter__(self):
        return iter(())


def _patch_litellm_responses(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def _fake_responses(**kwargs: object) -> _FakeResponsesStream:
        calls.append(kwargs)
        return _FakeResponsesStream(payload)

    monkeypatch.setattr("litellm.responses", _fake_responses)
    return calls


def test_build_lm_uses_codex_headers_for_chatgpt(monkeypatch) -> None:
    monkeypatch.setattr(
        "rlmbenchy.rlm.lm.resolve_chatgpt_auth",
        lambda **kwargs: SimpleNamespace(
            access_token="access-123", account_id="acct_123"
        ),
    )

    lm = build_lm(
        api_base=_CHATGPT_API_BASE,
        model="chatgpt/gpt-6.2-sol",
        api_key="",
        request_kwargs={"reasoning": {"effort": "high"}, "timeout": 30},
    )

    assert lm.model == "openai/gpt-6.2-sol"
    assert lm.model_type == "responses"
    assert lm.cache is False
    engine = lm.engine
    assert isinstance(engine, ChatGPTResponsesEngine)
    assert engine.api_base == _CHATGPT_API_BASE
    assert engine.extra_headers["ChatGPT-Account-Id"] == "acct_123"
    assert engine.timeout == 30
    # Client settings live on the engine; only generation options stay on the LM.
    assert lm.kwargs["reasoning"] == {"effort": "high"}
    assert not {"api_base", "api_key", "extra_headers", "timeout"} & set(lm.kwargs)
    assert "access-123" not in repr(engine)


def test_build_lm_keeps_explicit_reasoning_field_for_chatgpt() -> None:
    """The ChatGPT transport does not use DSPy's native reasoning path, so a
    signature keeps its explicit reasoning output field."""

    class _WithReasoning(dspy.Signature):
        question: str = dspy.InputField()
        reasoning: dspy.Reasoning = dspy.OutputField()
        answer: str = dspy.OutputField()

    lm = _chatgpt_lm(reasoning={"effort": "high"})
    lm_kwargs: dict[str, object] = {}

    adapted = dspy.Reasoning.adapt_to_native_lm_feature(
        _WithReasoning, "reasoning", lm, lm_kwargs
    )

    assert lm.supports_reasoning is False
    assert "reasoning" in adapted.output_fields
    assert lm_kwargs == {}


def test_build_lm_routes_other_transports_through_litellm_engine() -> None:
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/openai/gpt-oss-20b",
        api_key="key-123",
        request_kwargs={"temperature": 1.0},
    )

    assert lm.engine == "litellm"
    assert lm.model_type == "chat"
    assert lm.kwargs["api_base"] == "https://openrouter.ai/api/v1"
    assert lm.kwargs["temperature"] == 1.0


def test_build_lm_fails_fast_for_official_codex_shape() -> None:
    with pytest.raises(RuntimeError, match="backend-api/codex"):
        build_lm(
            api_base="https://chatgpt.com/backend-api",
            model="chatgpt/gpt-6.2-sol",
            api_key="access-123",
        )


def test_build_lm_rejects_chatgpt_responses_transport_for_non_chatgpt_api_base() -> (
    None
):
    with pytest.raises(ValueError, match="requires a ChatGPT api_base"):
        build_lm(
            api_base="https://openrouter.ai/api/v1",
            model="openrouter/openai/gpt-oss-20b",
            api_key="",
            lm_transport="chatgpt_responses",
        )


def test_validate_supported_parameters_skips_non_openrouter_silently(capsys) -> None:
    validate_supported_parameters_for_openrouter(
        api_base="https://chatgpt.com/backend-api/codex",
        model="chatgpt/gpt-6.2-sol",
        supported_parameter_mode="warn",
        ignore_unsupported_parameters=frozenset(),
        request_params={"temperature": 1.0},
    )

    assert capsys.readouterr().out == ""


def test_validate_supported_parameters_warns_on_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "rlmbenchy.lm_config.fetch_openrouter_supported_parameters",
        lambda model: {"temperature"},
    )

    validate_supported_parameters_for_openrouter(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/openai/gpt-oss-20b",
        supported_parameter_mode="warn",
        ignore_unsupported_parameters=frozenset(),
        request_params={"definitely_not_supported": 1},
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "validation_warning=unsupported parameters" in captured.err


def test_validate_supported_parameters_error_mode_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rlmbenchy.lm_config.fetch_openrouter_supported_parameters",
        lambda model: {"temperature"},
    )

    with pytest.raises(ValueError, match="unsupported parameters"):
        validate_supported_parameters_for_openrouter(
            api_base="https://openrouter.ai/api/v1",
            model="openrouter/openai/gpt-oss-20b",
            supported_parameter_mode="error",
            ignore_unsupported_parameters=frozenset(),
            request_params={"definitely_not_supported": 1},
        )


@pytest.mark.parametrize(
    ("supported", "request_params"),
    [
        # DSPy and LiteLLM act on these themselves; no provider lists them.
        ({"temperature"}, {"num_retries": 2}),
        ({"temperature"}, {"timeout": 120, "cache": False}),
        ({"temperature"}, {"extra_headers": {"X-Title": "bench"}}),
        # One token limit under two names.
        ({"max_tokens"}, {"max_completion_tokens": 2000}),
        ({"max_completion_tokens"}, {"max_tokens": 2000}),
    ],
)
def test_validate_supported_parameters_accepts_client_settings_and_limit_names(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    supported: set[str],
    request_params: dict[str, object],
) -> None:
    monkeypatch.setattr(
        "rlmbenchy.lm_config.fetch_openrouter_supported_parameters",
        lambda model: supported,
    )

    validate_supported_parameters_for_openrouter(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/openai/gpt-oss-20b",
        supported_parameter_mode="error",
        ignore_unsupported_parameters=frozenset(),
        request_params=dict(request_params),
    )

    assert capsys.readouterr().err == ""


def test_validate_supported_parameters_still_refuses_an_unlisted_token_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "rlmbenchy.lm_config.fetch_openrouter_supported_parameters",
        lambda model: {"temperature"},
    )

    with pytest.raises(ValueError, match="max_tokens"):
        validate_supported_parameters_for_openrouter(
            api_base="https://openrouter.ai/api/v1",
            model="openrouter/openai/gpt-oss-20b",
            supported_parameter_mode="error",
            ignore_unsupported_parameters=frozenset(),
            request_params={"max_tokens": 2000, "num_retries": 2},
        )


def test_chatgpt_engine_sends_streamed_responses_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_litellm_responses(
        monkeypatch,
        {
            "id": "resp_123",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Final answer"}],
                }
            ],
        },
    )
    lm = _chatgpt_lm(
        reasoning={"effort": "high"},
        temperature=1.0,
        max_tokens=64000,
        top_p=0.9,
        seed=7,
        text={"verbosity": "low"},
        timeout=30,
    )
    request = Request(
        model=lm.model,
        system="Follow the format.",
        messages=(Message.user("hello"),),
        config=dspy.lm15.Config(
            temperature=1.0,
            max_tokens=64000,
            top_p=0.9,
            seed=7,
            reasoning=dspy.lm15.Reasoning(effort="high"),
            extensions={"text": {"verbosity": "low"}},
        ),
    )

    response = lm(request)

    assert response.text == "Final answer"
    (call,) = calls
    assert call["model"] == "openai/gpt-6.2-sol"
    assert call["api_base"] == _CHATGPT_API_BASE
    assert call["api_key"] == "access-123"
    assert call["stream"] is True
    assert call["store"] is False
    assert call["timeout"] == 30
    assert call["num_retries"] == 0
    assert call["instructions"] == "Follow the format."
    assert call["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "hello"}]}
    ]
    assert call["reasoning"] == {"effort": "high"}
    assert call["text"] == {"verbosity": "low"}
    assert call["seed"] == 7
    # The backend rejects sampling and length controls.
    assert not {"temperature", "top_p", "max_output_tokens", "max_tokens"} & set(call)


@pytest.mark.parametrize(
    ("reasoning", "sent"),
    [
        # DSPy asks for an "auto" summary on every reasoning request; the
        # backend gets one only when the profile names it.
        ({"effort": "low"}, {"effort": "low"}),
        (
            {"effort": "low", "summary": "detailed"},
            {"effort": "low", "summary": "detailed"},
        ),
    ],
)
def test_chatgpt_engine_sends_reasoning_summary_only_when_profile_names_one(
    monkeypatch: pytest.MonkeyPatch,
    reasoning: dict[str, str],
    sent: dict[str, str],
) -> None:
    calls = _patch_litellm_responses(monkeypatch, {"id": "resp_123", "output": []})

    _chatgpt_lm(reasoning=reasoning)("hello")

    (call,) = calls
    assert call["reasoning"] == sent


def test_chatgpt_engine_defaults_instructions_without_system_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_litellm_responses(monkeypatch, {"id": "resp_123", "output": []})

    _chatgpt_lm()("hello")

    assert calls[0]["instructions"] == "You are a concise assistant."


def test_chatgpt_engine_suppresses_known_pydantic_usage_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _WarningStream(_FakeResponsesStream):
        def __iter__(self):
            warnings.warn_explicit(
                (
                    "Pydantic serializer warnings:\n"
                    "PydanticSerializationUnexpectedValue(Expected `ResponseAPIUsage`)"
                ),
                category=UserWarning,
                filename="pydantic/main.py",
                lineno=1,
                module="pydantic.main",
            )
            return iter(())

    monkeypatch.setattr(
        "litellm.responses",
        lambda **kwargs: _WarningStream({"id": "resp_123", "output": []}),
    )
    lm = _chatgpt_lm()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lm("hello")

    assert [str(item.message) for item in caught] == []


def test_failed_chatgpt_call_prints_no_litellm_banner() -> None:
    """DSPy silences LiteLLM's help banner when its own LiteLLM engine first
    runs. A process that only uses the ChatGPT transport never runs that
    engine, so the transport has to load LiteLLM the same way."""
    script = textwrap.dedent(
        """
        import httpx

        import rlmbenchy.rlm.lm as lm_module


        def refuse(self, request, **kwargs):
            body = {"error": {"message": "slow down"}}
            return httpx.Response(429, json=body, request=request)


        httpx.Client.send = refuse
        lm_module.resolve_chatgpt_auth = lambda **kwargs: None
        lm = lm_module.build_lm(
            api_base="https://chatgpt.com/backend-api/codex",
            model="chatgpt/gpt-6.2-sol",
            api_key="test-key",
            lm_transport="chatgpt_responses",
            num_retries=0,
        )
        try:
            lm("hello")
        except Exception as error:
            print(type(error).__name__)
        """
    )

    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        capture_output=True,
        check=True,
        text=True,
    )

    assert result.stdout.strip() == "LMRateLimitError"


def test_chatgpt_engine_maps_context_window_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_context_window(**kwargs):
        raise LitellmContextWindowExceededError(
            "too long",
            model=kwargs["model"],
            llm_provider="openai",
        )

    monkeypatch.setattr("litellm.responses", _raise_context_window)
    lm = _chatgpt_lm()

    with pytest.raises(DspyContextWindowExceededError, match="openai/gpt-6.2-sol"):
        lm("hello")


def test_chatgpt_lm_returns_outputs_and_records_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_response = {
        "id": "resp_123",
        "model": "gpt-6.2-sol",
        "status": "completed",
        "usage": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12},
        "output": [
            {"type": "reasoning", "summary": [{"text": "Think first."}]},
            {
                "type": "function_call",
                "call_id": "call_123",
                "name": "lookup",
                "arguments": '{"city": "Brno"}',
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Final answer"}],
            },
        ],
    }
    _patch_litellm_responses(monkeypatch, raw_response)
    lm = _chatgpt_lm()

    outputs = lm("hello")

    (output,) = outputs
    assert output["text"] == "Final answer"
    assert output["reasoning_content"] == "Think first."
    (tool_call,) = output["tool_calls"]
    assert tool_call["id"] == "call_123"
    assert tool_call["function"] == {
        "name": "lookup",
        "arguments": '{"city": "Brno"}',
    }
    (entry,) = lm.history
    assert entry["response"].provider_data == raw_response
    assert entry["usage"]["prompt_tokens"] == 5
    assert entry["usage"]["completion_tokens"] == 7
    assert entry["usage"]["total_tokens"] == 12
    assert entry["response_model"] == "gpt-6.2-sol"
    assert entry["model_type"] == "responses"

"""What each bundled LM profile puts on the wire.

DSPy and LiteLLM each rewrite request options on the way to the provider. These
tests run the real ``build_lm`` -> DSPy -> LiteLLM path and stop at the HTTP
client. A profile setting that is dropped, renamed, or refused therefore fails
here instead of in a paid live run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import dspy
import httpx
import pytest

from rlmbenchy.chatgpt_auth import CHATGPT_CODEX_API_BASE, is_chatgpt_api_base
from rlmbenchy.rlm.lm import build_lm
from rlmbenchy.rlm.runtime import build_adapter
from rlmbenchy.workbench.config import LMProfile, load_lm_profile
from tests.lm_profile_checks import PROFILE_PATHS

_PROFILES = {path: load_lm_profile(path) for path in PROFILE_PATHS}
_LITELLM_PROFILES = [
    pytest.param(profile, id=path.stem)
    for path, profile in _PROFILES.items()
    if not is_chatgpt_api_base(profile.api_base)
]
_CHATGPT_PROFILES = [
    pytest.param(profile, id=path.stem)
    for path, profile in _PROFILES.items()
    if is_chatgpt_api_base(profile.api_base)
]

# The workbench runner adds a seed to the request settings of every profile.
_SEED = 7
# Request fields that DSPy and LiteLLM add on their own.
_TRANSPORT_FIELDS = {"model", "messages", "n", "usage"}
# Every field of a ChatGPT Responses request.
_CHATGPT_FIELDS = {"model", "instructions", "input", "reasoning", "stream", "store"}
_COMPLETION_TEXT = (
    "[[ ## reasoning ## ]]\nInspect first.\n\n"
    "[[ ## code ## ]]\n```python\nprint(1)\n```\n\n"
    "[[ ## completed ## ]]"
)


class _Action(dspy.Signature):
    """Write the next REPL step."""

    variables_info: str = dspy.InputField()
    reasoning: dspy.Reasoning = dspy.OutputField()
    code: str = dspy.OutputField()


def _responses_stream(request: httpx.Request) -> httpx.Response:
    """A Responses API event stream that completes with the text ``ok``."""

    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
    }
    events = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": {**response, "status": "in_progress", "output": []},
        },
        {
            "type": "response.completed",
            "sequence_number": 1,
            "response": {**response, "status": "completed", "output": [message]},
        },
    ]
    stream = "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=stream.encode(),
        request=request,
    )


@pytest.fixture
def sent_bodies(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """JSON bodies of the HTTP requests LiteLLM sends; none leaves the process."""

    bodies: list[dict[str, Any]] = []

    def _send(
        self: httpx.Client, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        del self, kwargs
        body = json.loads(request.content)
        bodies.append(body)
        if request.url.path.endswith("/responses"):
            return _responses_stream(request)
        completion = {
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": _COMPLETION_TEXT,
                        "reasoning_content": "Provider-side thoughts.",
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
        return httpx.Response(200, json=completion, request=request)

    monkeypatch.setattr(httpx.Client, "send", _send)
    return bodies


def _build(profile: LMProfile) -> dspy.LM:
    return build_lm(
        api_base=profile.api_base,
        model=profile.model,
        api_key="test-key",
        request_kwargs={**profile.request_kwargs, "seed": _SEED},
        lm_transport=profile.lm_transport,
        num_retries=0,
    )


def _expected_settings(profile: LMProfile) -> dict[str, Any]:
    settings = {**profile.request_kwargs, "seed": _SEED}
    # `dspy.LM` reads `provider` as its own routing argument, so OpenRouter's
    # provider preferences have never reached the request body.
    settings.pop("provider", None)
    return settings


def _assert_settings_sent(body: dict[str, Any], settings: dict[str, Any]) -> None:
    sent = dict(body)
    if "max_tokens" in settings and "max_tokens" not in sent:
        # DSPy names the limit `max_completion_tokens`; LiteLLM renames it
        # back for the providers that only take `max_tokens`.
        sent["max_tokens"] = sent.pop("max_completion_tokens")
    assert {key: sent.get(key) for key in settings} == settings


@pytest.mark.parametrize("profile", _LITELLM_PROFILES)
def test_prompt_call_sends_profile_settings_as_written(
    profile: LMProfile, sent_bodies: list[dict[str, Any]]
) -> None:
    """The `llm_query` path: a plain prompt call carries exactly the profile's
    request settings, with nothing invented next to them."""
    settings = _expected_settings(profile)

    outputs = _build(profile)("hello")

    assert outputs
    (body,) = sent_bodies
    _assert_settings_sent(body, settings)
    extra = set(body) - set(settings) - _TRANSPORT_FIELDS
    assert extra <= {"max_completion_tokens"}, f"unexpected request fields: {extra}"
    assert body.get("n", 1) == 1


@pytest.mark.parametrize("profile", _LITELLM_PROFILES)
def test_adapter_call_sends_profile_settings_as_written(
    profile: LMProfile, sent_bodies: list[dict[str, Any]]
) -> None:
    """The RLM action path: a signature with a reasoning field, formatted by
    the runtime's adapter."""
    settings = _expected_settings(profile)

    with dspy.context(lm=_build(profile), adapter=build_adapter("auto")):
        prediction = dspy.Predict(_Action)(variables_info="none")

    assert "print(1)" in prediction.code
    (body,) = sent_bodies
    _assert_settings_sent(body, settings)
    # For a model LiteLLM lists as reasoning-capable, DSPy turns the reasoning
    # field into a native request and asks for low effort unless the profile
    # names one.
    extra = set(body) - set(settings) - _TRANSPORT_FIELDS
    assert extra <= {"max_completion_tokens", "reasoning_effort"}
    if "reasoning_effort" in extra:
        assert body["reasoning_effort"] == "low"


@pytest.mark.parametrize("profile", _LITELLM_PROFILES)
def test_adapter_call_options_override_profile_settings(
    profile: LMProfile, sent_bodies: list[dict[str, Any]]
) -> None:
    settings = {**_expected_settings(profile), "temperature": 0.25, "max_tokens": 321}

    with dspy.context(lm=_build(profile), adapter=build_adapter("auto")):
        dspy.Predict(_Action)(
            variables_info="none", config={"temperature": 0.25, "max_tokens": 321}
        )

    (body,) = sent_bodies
    _assert_settings_sent(body, settings)


@pytest.mark.parametrize(
    "model",
    [
        # LiteLLM lists the second model as reasoning-capable, not the first.
        "openrouter/qwen/qwen3-14b",
        "openrouter/qwen/qwen3.5-27b",
    ],
)
@pytest.mark.parametrize(
    "reasoning",
    [
        {"enabled": True},
        {"enabled": False},
        {"effort": "high"},
        {"effort": "none"},
        {"max_tokens": 2000},
        {"effort": "high", "exclude": True},
    ],
)
def test_reasoning_object_reaches_the_provider_as_written(
    model: str, reasoning: dict[str, Any], sent_bodies: list[dict[str, Any]]
) -> None:
    """`reasoning` is the provider's own request field. DSPy would read it as
    an effort dial and send `reasoning_effort`, which LiteLLM refuses for a
    model it does not list as reasoning-capable."""
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model=model,
        api_key="test-key",
        request_kwargs={"reasoning": dict(reasoning)},
        num_retries=0,
    )

    lm("hello")

    (body,) = sent_bodies
    assert body["reasoning"] == reasoning
    assert "reasoning_effort" not in body


def test_explicit_extra_body_reasoning_wins_over_reasoning_setting(
    sent_bodies: list[dict[str, Any]],
) -> None:
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/qwen/qwen3-14b",
        api_key="test-key",
        request_kwargs={
            "reasoning": {"enabled": True},
            "extra_body": {"reasoning": {"enabled": False}, "transforms": []},
        },
        num_retries=0,
    )

    lm("hello")

    (body,) = sent_bodies
    assert body["reasoning"] == {"enabled": False}
    assert body["transforms"] == []


@pytest.fixture
def no_codex_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ChatGPT profiles from reading the Codex credential file."""
    monkeypatch.setattr("rlmbenchy.rlm.lm.resolve_chatgpt_auth", lambda **kwargs: None)


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize("profile", _CHATGPT_PROFILES)
def test_chatgpt_profile_sends_reasoning_as_written(
    profile: LMProfile, sent_bodies: list[dict[str, Any]]
) -> None:
    """The ChatGPT backend gets the profile's reasoning object and nothing it
    rejects. The run seed is not sent either: LiteLLM leaves it out of a
    Responses request."""
    assert _build(profile)("hello") == [{"text": "ok"}]

    (body,) = sent_bodies
    assert set(body) == _CHATGPT_FIELDS
    assert body["reasoning"] == profile.request_kwargs["reasoning"]
    assert body["stream"] is True
    assert body["store"] is False


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize(
    "setting",
    [
        {"temperature": 0.7},
        {"top_p": 0.9},
        {"max_tokens": 4096},
        {"max_completion_tokens": 4096},
    ],
)
def test_chatgpt_transport_drops_sampling_and_length_settings(
    setting: dict[str, Any], sent_bodies: list[dict[str, Any]]
) -> None:
    """A ChatGPT profile that sets one still builds and runs. DSPy alone would
    refuse it at build time for these reasoning models."""
    lm = build_lm(
        api_base=CHATGPT_CODEX_API_BASE,
        model="chatgpt/gpt-5.6-terra",
        api_key="test-key",
        request_kwargs={"reasoning": {"effort": "low"}, **setting},
        lm_transport="chatgpt_responses",
        num_retries=0,
    )

    assert lm("hello") == [{"text": "ok"}]

    (body,) = sent_bodies
    assert set(body) == _CHATGPT_FIELDS


def test_bundled_profiles_cover_both_transports() -> None:
    assert _LITELLM_PROFILES
    assert _CHATGPT_PROFILES
    assert all(isinstance(path, Path) for path in _PROFILES)

"""What each bundled LM profile puts on the wire.

DSPy and LiteLLM each rewrite request options on the way to the provider. These
tests run the real ``build_lm`` -> DSPy -> LiteLLM path and stop at the HTTP
client. A profile setting that is dropped, renamed, or refused therefore fails
here instead of in a paid live run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import dspy
import httpx
import pytest
from dspy.utils.exceptions import AdapterParseError

from rlmbenchy.chatgpt_auth import (
    CHATGPT_CODEX_API_BASE,
    DEFAULT_RESPONSES_INSTRUCTIONS,
    is_chatgpt_api_base,
)
from rlmbenchy.logger.otel import domain_events_from_otel_records
from rlmbenchy.logger.rlm_logger import RLMLogger
from rlmbenchy.rlm.lm import build_lm
from rlmbenchy.rlm.runtime import LMLoggingCallback, build_adapter
from rlmbenchy.rlm.types import RLMRunConfig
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

_OPENROUTER_QWEN3_14B = next(
    path for path in _PROFILES if path.stem == "model-openrouter-qwen-qwen3-14b"
)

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
_JSON_COMPLETION_TEXT = json.dumps(
    {"reasoning": "Inspect first.", "code": "```python\nprint(1)\n```"}
)
# Settings that say where a request goes and who sends it, not what it asks.
_CONNECTION_SETTINGS = {"api_base", "api_key", "extra_headers"}


class _Action(dspy.Signature):
    """Write the next REPL step."""

    variables_info: str = dspy.InputField()
    reasoning: dspy.Reasoning = dspy.OutputField()
    code: str = dspy.OutputField()


def _responses_stream(request: httpx.Request, text: str) -> httpx.Response:
    """A Responses API event stream that completes with ``text``."""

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
        "content": [{"type": "output_text", "text": text, "annotations": []}],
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


def _system_text(body: dict[str, Any]) -> str:
    """The system prompt of a chat request."""

    parts: list[str] = []
    for message in body["messages"]:
        if message["role"] != "system":
            continue
        content = message["content"]
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.extend(part.get("text", "") for part in content)
    return "".join(parts)


def _answer(instructions: str, plain: str) -> str:
    """An answer the adapter that wrote ``instructions`` can parse."""

    if "Outputs will be a JSON object" in instructions:
        return _JSON_COMPLETION_TEXT
    if "[[ ## " in instructions:
        return _COMPLETION_TEXT
    return plain


class _Wire:
    """What reached the HTTP client."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.headers: list[httpx.Headers] = []
        # The token counts a chat completion reports.
        self.usage: dict[str, Any] = {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
        }


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> _Wire:
    """The HTTP requests LiteLLM sends; none leaves the process."""

    sent = _Wire()
    bodies = sent.bodies

    def _send(
        self: httpx.Client, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        del self, kwargs
        body = json.loads(request.content)
        bodies.append(body)
        sent.headers.append(request.headers)
        if request.url.path.endswith("/responses"):
            return _responses_stream(request, _answer(body["instructions"], "ok"))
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
                        "content": _answer(_system_text(body), _COMPLETION_TEXT),
                        "reasoning_content": "Provider-side thoughts.",
                    },
                }
            ],
            "usage": sent.usage,
        }
        return httpx.Response(200, json=completion, request=request)

    monkeypatch.setattr(httpx.Client, "send", _send)
    return sent


@pytest.fixture
def sent_bodies(wire: _Wire) -> list[dict[str, Any]]:
    """JSON bodies of the HTTP requests LiteLLM sends."""

    return wire.bodies


def _build(profile: LMProfile) -> dspy.LM:
    return build_lm(
        api_base=profile.api_base,
        model=profile.model,
        api_key="test-key",
        request_kwargs={**profile.request_kwargs, "seed": _SEED},
        lm_transport=profile.lm_transport,
        num_retries=0,
    )


def _request_log() -> tuple[LMLoggingCallback, list[dict[str, Any]]]:
    """A logging callback and the records it writes."""

    records: list[dict[str, Any]] = []
    callback = LMLoggingCallback(
        logger=RLMLogger(log_dir=None, on_event=records.append)
    )
    return callback, records


def _logged_options(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The generation options of each logged request."""

    return [
        {
            key: value
            for key, value in event["data"]["request_kwargs"].items()
            if key not in _CONNECTION_SETTINGS
        }
        for event in domain_events_from_otel_records(records)
        if event.get("event_type") == "llm.request"
    ]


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


@pytest.mark.parametrize("profile", _LITELLM_PROFILES)
@pytest.mark.parametrize("call", ["prompt", "auto", "json"])
def test_request_log_shows_the_options_that_were_sent(
    profile: LMProfile, call: str, sent_bodies: list[dict[str, Any]]
) -> None:
    """`llm.request` lists the generation options of a call under the names
    and in the shapes the provider got them: a reasoning setting, a response
    format, and extra body fields included. Only the token limit keeps the
    profile's name for it."""
    lm = _build(profile)
    callback, records = _request_log()

    with dspy.context(
        lm=lm,
        adapter=build_adapter("auto" if call == "prompt" else call),
        callbacks=[callback],
    ):
        if call == "prompt":
            lm("hello")
        else:
            dspy.Predict(_Action)(variables_info="none")

    (body,) = sent_bodies
    (logged,) = _logged_options(records)
    sent = {key: value for key, value in body.items() if key not in _TRANSPORT_FIELDS}
    if "max_tokens" in logged and "max_tokens" not in sent:
        sent["max_tokens"] = sent.pop("max_completion_tokens")
    assert logged == sent


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param(
            {
                "prompt_tokens": 24,
                "completion_tokens": 94,
                "total_tokens": 118,
                "completion_tokens_details": {"reasoning_tokens": 97},
            },
            id="reasoning-exceeds-output",
        ),
        pytest.param(
            {
                "prompt_tokens": 24,
                "completion_tokens": 94,
                "total_tokens": 118,
                "prompt_tokens_details": {"cached_tokens": 30},
            },
            id="cached-exceeds-input",
        ),
        pytest.param(
            {"prompt_tokens": 24, "completion_tokens": 94, "total_tokens": 130},
            id="total-is-not-the-sum",
        ),
    ],
)
@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_response_log_keeps_token_counts_that_do_not_add_up(
    usage: dict[str, Any], call: str, wire: _Wire
) -> None:
    """A provider's token counts do not always agree with each other; the
    first case here came back from OpenRouter. DSPy withholds a count the
    others contradict. The run log keeps what the provider reported."""
    wire.usage = usage
    lm = _build(_PROFILES[_OPENROUTER_QWEN3_14B])
    callback, records = _request_log()

    with dspy.context(lm=lm, adapter=build_adapter("auto"), callbacks=[callback]):
        if call == "prompt":
            lm("hello")
        else:
            dspy.Predict(_Action)(variables_info="none")

    (stats,) = [
        event["stats"]
        for event in domain_events_from_otel_records(records)
        if event.get("event_type") == "llm.response"
    ]
    assert {
        key: stats[key] for key in ("prompt_tokens", "generated_tokens", "total_tokens")
    } == {
        "prompt_tokens": 24,
        "generated_tokens": 94,
        "total_tokens": usage["total_tokens"],
    }


@pytest.mark.parametrize("profile", _LITELLM_PROFILES)
def test_step_reasoning_is_the_text_the_model_was_asked_to_write(
    profile: LMProfile, sent_bodies: list[dict[str, Any]]
) -> None:
    """Asked for a `reasoning` field, the model's own text is the reasoning of
    the step, whatever hidden reasoning the provider returns next to it. DSPy
    3.2.1 took the hidden reasoning then. For a model LiteLLM lists as
    reasoning-capable DSPy asks for no such field and takes the provider's."""
    with dspy.context(lm=_build(profile), adapter=build_adapter("auto")):
        prediction = dspy.Predict(_Action)(variables_info="none")

    (body,) = sent_bodies
    asked_for_field = "[[ ## reasoning ## ]]" in _system_text(body)
    assert str(prediction.reasoning) == (
        "Inspect first." if asked_for_field else "Provider-side thoughts."
    )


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


@pytest.mark.parametrize(
    "model", ["openrouter/qwen/qwen3-14b", "openrouter/qwen/qwen3.5-27b"]
)
@pytest.mark.parametrize("reasoning", [{"enabled": False}, {"effort": "none"}])
@pytest.mark.parametrize("written_under", ["reasoning", "extra_body"])
def test_reasoning_object_that_turns_reasoning_off_is_honoured_on_a_step(
    model: str,
    reasoning: dict[str, Any],
    written_under: str,
    sent_bodies: list[dict[str, Any]],
) -> None:
    """The RLM action path. With reasoning turned off the model has to write
    its reasoning as a field, and DSPy must not ask for an effort of its own
    next to the object. For a reasoning-capable model it used to do both."""
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model=model,
        api_key="test-key",
        request_kwargs=(
            {"reasoning": dict(reasoning)}
            if written_under == "reasoning"
            else {"extra_body": {"reasoning": dict(reasoning)}}
        ),
        num_retries=0,
    )

    with dspy.context(lm=lm, adapter=build_adapter("auto")):
        dspy.Predict(_Action)(variables_info="none")
    lm("hello")

    step, prompt_call = sent_bodies
    for body in (step, prompt_call):
        assert body["reasoning"] == reasoning
        assert "reasoning_effort" not in body
    assert "[[ ## reasoning ## ]]" in _system_text(step)


@pytest.mark.parametrize(
    "reasoning", [{"enabled": True}, {"effort": "high"}, {"max_tokens": 2000}]
)
def test_reasoning_object_that_keeps_reasoning_on_gets_low_effort_on_a_step(
    reasoning: dict[str, Any], sent_bodies: list[dict[str, Any]]
) -> None:
    """Unchanged from DSPy 3.2.1: for a reasoning-capable model a step asks
    for low effort next to the object, unless the profile names an effort."""
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/qwen/qwen3.5-27b",
        api_key="test-key",
        request_kwargs={"reasoning": dict(reasoning)},
        num_retries=0,
    )

    with dspy.context(lm=lm, adapter=build_adapter("auto")):
        dspy.Predict(_Action)(variables_info="none")

    (body,) = sent_bodies
    assert body["reasoning"] == reasoning
    assert body["reasoning_effort"] == "low"
    assert "[[ ## reasoning ## ]]" not in _system_text(body)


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


@pytest.mark.parametrize("limit", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize(
    "model", ["openrouter/openai/gpt-5.5", "openrouter/qwen/qwen3-14b"]
)
def test_token_limit_is_sent_alike_under_either_name(
    limit: str, model: str, sent_bodies: list[dict[str, Any]]
) -> None:
    """`max_tokens` and `max_completion_tokens` are one setting. DSPy alone
    crashes on the second for an OpenAI reasoning model such as `gpt-5.5`."""
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model=model,
        api_key="test-key",
        request_kwargs={"temperature": 1.0, limit: 32000},
        num_retries=0,
    )

    lm("hello")

    (body,) = sent_bodies
    assert body["max_completion_tokens"] == 32000
    assert "max_tokens" not in body


@pytest.mark.parametrize(
    "model", ["openrouter/openai/gpt-5.5", "openrouter/qwen/qwen3-14b"]
)
def test_token_limit_written_under_both_names(
    model: str, sent_bodies: list[dict[str, Any]]
) -> None:
    """The same limit twice is one limit. Two different limits are refused
    when the LM is built, with a message that names both."""

    def build(limit: int) -> dspy.LM:
        return build_lm(
            api_base="https://openrouter.ai/api/v1",
            model=model,
            api_key="test-key",
            request_kwargs={
                "temperature": 1.0,
                "max_tokens": 32000,
                "max_completion_tokens": limit,
            },
            num_retries=0,
        )

    build(32000)("hello")
    (body,) = sent_bodies
    assert body["max_completion_tokens"] == 32000
    assert "max_tokens" not in body

    with pytest.raises(ValueError, match=r"32000.*max_completion_tokens \(64000\)"):
        build(64000)


@pytest.mark.parametrize(
    "setting",
    [{"temperature": 0.6}, {"max_tokens": 8000}, {"max_completion_tokens": 8000}],
)
def test_gpt5_profile_that_dspy_refuses_fails_at_build(
    setting: dict[str, Any],
) -> None:
    """DSPy takes every `gpt-5` name for an OpenAI reasoning model and checks
    its temperature and token limit, with a message that says so."""
    with pytest.raises(dspy.LMConfigurationError, match="reasoning models require"):
        build_lm(
            api_base="https://openrouter.ai/api/v1",
            model="openrouter/openai/gpt-5.5",
            api_key="test-key",
            request_kwargs=setting,
            num_retries=0,
        )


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
@pytest.mark.parametrize("model", ["chatgpt/gpt-6.2-sol", "chatgpt/gpt-5.5"])
def test_chatgpt_transport_drops_sampling_and_length_settings(
    model: str, setting: dict[str, Any], sent_bodies: list[dict[str, Any]]
) -> None:
    """A ChatGPT profile that sets one still builds and runs, and the setting
    is not sent: the backend rejects all four. For a `gpt-5` name DSPy alone
    would refuse a temperature or a small token limit at build time; its
    rule does not cover `gpt-6` names. The request log does not list a
    setting that was not sent."""
    lm = build_lm(
        api_base=CHATGPT_CODEX_API_BASE,
        model=model,
        api_key="test-key",
        request_kwargs={"reasoning": {"effort": "low"}, **setting},
        lm_transport="chatgpt_responses",
        num_retries=0,
    )
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        assert lm("hello") == [{"text": "ok"}]

    (body,) = sent_bodies
    assert set(body) == _CHATGPT_FIELDS
    assert _logged_options(records) == [{"reasoning": {"effort": "low"}}]


@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_chatgpt_request_carries_the_codex_account(
    call: str, wire: _Wire, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ChatGPT request names the Codex account and this client. The
    backend refuses a request without them."""
    monkeypatch.setattr(
        "rlmbenchy.rlm.lm.resolve_chatgpt_auth",
        lambda **kwargs: SimpleNamespace(
            access_token="codex-access-token", account_id="acct_123"
        ),
    )
    lm = build_lm(
        api_base=CHATGPT_CODEX_API_BASE,
        model="chatgpt/gpt-6.2-sol",
        api_key="",
        request_kwargs={"reasoning": {"effort": "low"}},
        lm_transport="chatgpt_responses",
        num_retries=0,
    )

    with dspy.context(lm=lm, adapter=build_adapter("auto")):
        if call == "prompt":
            lm("hello")
        else:
            dspy.Predict(_Action)(variables_info="none")

    (headers,) = wire.headers
    assert headers["authorization"] == "Bearer codex-access-token"
    assert headers["chatgpt-account-id"] == "acct_123"
    assert headers["originator"] == "rlmbenchy"
    assert headers["openai-beta"] == "responses=experimental"


@pytest.mark.usefixtures("no_codex_auth")
def test_chatgpt_profile_instructions_reach_the_request(
    sent_bodies: list[dict[str, Any]],
) -> None:
    """A plain prompt call has no system prompt. The backend requires
    instructions, so the profile's own are sent, or a default."""
    for request_kwargs in (
        {"reasoning": {"effort": "low"}, "instructions": "Answer in French."},
        {"reasoning": {"effort": "low"}},
    ):
        lm = build_lm(
            api_base=CHATGPT_CODEX_API_BASE,
            model="chatgpt/gpt-6.2-sol",
            api_key="test-key",
            request_kwargs=request_kwargs,
            lm_transport="chatgpt_responses",
            num_retries=0,
        )
        callback, records = _request_log()
        with dspy.context(callbacks=[callback]):
            assert lm("hello") == [{"text": "ok"}]
        # The log lists the profile's instructions, not the default ones.
        assert _logged_options(records) == [request_kwargs]

    with_instructions, without = sent_bodies
    assert with_instructions["instructions"] == "Answer in French."
    assert without["instructions"] == DEFAULT_RESPONSES_INSTRUCTIONS
    assert set(with_instructions) == set(without) == _CHATGPT_FIELDS


def test_chatgpt_profile_instructions_replace_the_system_prompt_of_a_step(
    sent_bodies: list[dict[str, Any]],
) -> None:
    lm = build_lm(
        api_base=CHATGPT_CODEX_API_BASE,
        model="chatgpt/gpt-6.2-sol",
        api_key="test-key",
        request_kwargs={
            "reasoning": {"effort": "low"},
            "instructions": "Answer in French.",
        },
        lm_transport="chatgpt_responses",
        num_retries=0,
    )
    callback, records = _request_log()

    with (
        dspy.context(lm=lm, adapter=build_adapter("chat"), callbacks=[callback]),
        # The fake provider answers in the format its instructions name, and
        # these name none.
        pytest.raises(AdapterParseError),
    ):
        dspy.Predict(_Action)(variables_info="none")

    (body,) = sent_bodies
    assert body["instructions"] == "Answer in French."
    assert set(body) == _CHATGPT_FIELDS
    assert _logged_options(records) == [
        {"reasoning": {"effort": "low"}, "instructions": "Answer in French."}
    ]


def test_request_log_lists_the_tools_of_a_prompt_call_as_sent(
    sent_bodies: list[dict[str, Any]],
) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look a word up.",
                "parameters": {
                    "type": "object",
                    "properties": {"word": {"type": "string"}},
                    "required": ["word"],
                },
            },
        }
    ]
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/qwen/qwen3-14b",
        api_key="test-key",
        num_retries=0,
    )
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        lm("hello", tools=tools, tool_choice="auto")

    (body,) = sent_bodies
    (logged,) = _logged_options(records)
    assert logged["tools"] == tools
    assert logged["tool_choice"] == body["tool_choice"] == "auto"
    assert [tool["function"]["name"] for tool in body["tools"]] == ["lookup"]


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize(
    "reasoning", [{"effort": "low"}, {"effort": "high", "summary": "detailed"}]
)
@pytest.mark.parametrize("call_options", [{}, {"temperature": 0.25, "max_tokens": 321}])
def test_chatgpt_request_log_shows_the_options_that_were_sent(
    reasoning: dict[str, str],
    call_options: dict[str, Any],
    sent_bodies: list[dict[str, Any]],
) -> None:
    """DSPy puts more into a request than this transport sends: a reasoning
    summary the profile did not ask for, and the options of the call."""
    lm = build_lm(
        api_base=CHATGPT_CODEX_API_BASE,
        model="chatgpt/gpt-6.2-sol",
        api_key="test-key",
        request_kwargs={"reasoning": dict(reasoning)},
        lm_transport="chatgpt_responses",
        num_retries=0,
    )
    callback, records = _request_log()

    with dspy.context(lm=lm, adapter=build_adapter("auto"), callbacks=[callback]):
        dspy.Predict(_Action)(variables_info="none", config=call_options)

    (body,) = sent_bodies
    assert body["reasoning"] == reasoning
    assert set(body) == _CHATGPT_FIELDS
    assert _logged_options(records) == [{"reasoning": reasoning}]


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize("call", ["prompt", "auto"])
@pytest.mark.parametrize(
    ("profile_reasoning", "call_reasoning", "sent"),
    [
        # A summary the call names wins over the profile's, or stands alone.
        (
            {"effort": "high", "summary": "detailed"},
            {"effort": "low", "summary": "concise"},
            {"effort": "low", "summary": "concise"},
        ),
        (
            {"effort": "high"},
            {"effort": "low", "summary": "concise"},
            {"effort": "low", "summary": "concise"},
        ),
        (
            {"effort": "high", "summary": "concise"},
            {"effort": "low", "summary": "detailed"},
            {"effort": "low", "summary": "detailed"},
        ),
        # A call that names none keeps the profile's, and DSPy's own `auto`
        # is not sent.
        (
            {"effort": "high", "summary": "detailed"},
            {"effort": "low"},
            {"effort": "low", "summary": "detailed"},
        ),
        ({"effort": "high"}, {"effort": "low"}, {"effort": "low"}),
        # `auto` from a call looks like DSPy's own.
        ({"effort": "high"}, {"effort": "low", "summary": "auto"}, {"effort": "low"}),
    ],
)
def test_chatgpt_reasoning_summary_of_a_call_wins_over_the_profile(
    call: str,
    profile_reasoning: dict[str, str],
    call_reasoning: dict[str, str],
    sent: dict[str, str],
    sent_bodies: list[dict[str, Any]],
) -> None:
    lm = build_lm(
        api_base=CHATGPT_CODEX_API_BASE,
        model="chatgpt/gpt-6.2-sol",
        api_key="test-key",
        request_kwargs={"reasoning": dict(profile_reasoning)},
        lm_transport="chatgpt_responses",
        num_retries=0,
    )
    callback, records = _request_log()
    options = {"reasoning": dict(call_reasoning)}

    with dspy.context(lm=lm, adapter=build_adapter("auto"), callbacks=[callback]):
        if call == "prompt":
            lm("hello", **options)
        else:
            dspy.Predict(_Action)(variables_info="none", config=options)

    (body,) = sent_bodies
    assert body["reasoning"] == sent
    assert _logged_options(records) == [{"reasoning": sent}]


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize("profile", _CHATGPT_PROFILES)
@pytest.mark.parametrize("call", ["prompt", "auto", "json"])
def test_chatgpt_request_log_shows_the_options_of_every_profile(
    profile: LMProfile, call: str, sent_bodies: list[dict[str, Any]]
) -> None:
    """The log lists what the ChatGPT backend got. The run seed is not part
    of it: DSPy hands the seed to LiteLLM, which leaves it out of a Responses
    request."""
    lm = _build(profile)
    callback, records = _request_log()

    with dspy.context(
        lm=lm,
        adapter=build_adapter("auto" if call == "prompt" else call),
        callbacks=[callback],
    ):
        if call == "prompt":
            lm("hello")
        else:
            dspy.Predict(_Action)(variables_info="none")

    (body,) = sent_bodies
    sent = {
        key: value
        for key, value in body.items()
        if key not in {"model", "instructions", "input", "stream", "store"}
    }
    assert _logged_options(records) == [sent]


@pytest.mark.parametrize("call", ["prompt", "auto"])
@pytest.mark.parametrize("call_limit", [None, 64000])
def test_request_log_names_one_token_limit_for_a_gpt5_model(
    call: str, call_limit: int | None, sent_bodies: list[dict[str, Any]]
) -> None:
    """DSPy keeps the limit of a `gpt-5` model under `max_completion_tokens`
    and that of a request under `max_tokens`. The log has it once, as
    `max_tokens`, with the value that was sent."""
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/openai/gpt-5.5",
        api_key="test-key",
        request_kwargs={"max_tokens": 32000},
        num_retries=0,
    )
    callback, records = _request_log()
    options = {} if call_limit is None else {"max_tokens": call_limit}

    with dspy.context(lm=lm, adapter=build_adapter("auto"), callbacks=[callback]):
        if call == "prompt":
            lm("hello", **options)
        else:
            dspy.Predict(_Action)(variables_info="none", config=options)

    (body,) = sent_bodies
    assert body["max_completion_tokens"] == (call_limit or 32000)
    assert _logged_options(records) == [{"max_tokens": call_limit or 32000}]


@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_request_log_omits_a_default_the_call_cleared(
    call: str, sent_bodies: list[dict[str, Any]]
) -> None:
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/qwen/qwen3-14b",
        api_key="test-key",
        request_kwargs={"temperature": 0.3, "top_p": 0.9},
        num_retries=0,
    )
    callback, records = _request_log()

    with dspy.context(lm=lm, adapter=build_adapter("auto"), callbacks=[callback]):
        if call == "prompt":
            lm("hello", temperature=None)
        else:
            dspy.Predict(_Action)(variables_info="none", config={"temperature": None})

    (body,) = sent_bodies
    assert "temperature" not in body
    assert _logged_options(records) == [{"top_p": 0.9}]


@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_chatgpt_request_log_omits_settings_the_transport_drops(
    call: str, sent_bodies: list[dict[str, Any]]
) -> None:
    """The backend takes no sampling, length or seed setting. A profile that
    has one is logged with what was sent."""
    lm = build_lm(
        api_base=CHATGPT_CODEX_API_BASE,
        model="chatgpt/gpt-6.2-sol",
        api_key="test-key",
        request_kwargs={
            "reasoning": {"effort": "low"},
            "top_k": 40,
            "stop": ["END"],
            "seed": _SEED,
            "presence_penalty": 0.5,
        },
        lm_transport="chatgpt_responses",
        num_retries=0,
    )
    callback, records = _request_log()

    with dspy.context(lm=lm, adapter=build_adapter("auto"), callbacks=[callback]):
        if call == "prompt":
            lm("hello")
        else:
            dspy.Predict(_Action)(variables_info="none")

    (body,) = sent_bodies
    assert set(body) == _CHATGPT_FIELDS
    assert _logged_options(records) == [{"reasoning": {"effort": "low"}}]


class _FailingProvider:
    """Answers every request with one HTTP error status and counts them."""

    def __init__(self) -> None:
        self.status = 500
        self.requests = 0


@pytest.fixture
def failing_provider(monkeypatch: pytest.MonkeyPatch) -> _FailingProvider:
    provider = _FailingProvider()

    def _send(
        self: httpx.Client, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        del self, kwargs
        provider.requests += 1
        body = {"error": {"message": "refused", "code": provider.status}}
        return httpx.Response(provider.status, json=body, request=request)

    monkeypatch.setattr(httpx.Client, "send", _send)
    # DSPy waits between two attempts.
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return provider


_TRANSPORTS = [
    pytest.param(
        {
            "api_base": "https://openrouter.ai/api/v1",
            "model": "openrouter/openai/gpt-oss-20b",
        },
        id="litellm",
    ),
    pytest.param(
        {
            "api_base": CHATGPT_CODEX_API_BASE,
            "model": "chatgpt/gpt-6.2-sol",
            "lm_transport": "chatgpt_responses",
        },
        id="chatgpt",
    ),
]


def _run_lm(run_config: RLMRunConfig) -> dspy.LM:
    return build_lm(
        api_base=run_config.api_base,
        model=run_config.model,
        api_key=run_config.api_key,
        lm_transport=run_config.lm_transport,
        num_retries=run_config.num_retries,
    )


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("status", [400, 401, 404, 429, 500, 503])
def test_task_run_sends_a_failed_request_once(
    transport: dict[str, str], status: int, failing_provider: _FailingProvider
) -> None:
    """The `llm_query` path. A task run leaves retries off, and then neither
    DSPy nor LiteLLM repeats a call on its own."""
    failing_provider.status = status
    lm = _run_lm(RLMRunConfig(api_key="test-key", **transport))

    with pytest.raises(dspy.LMError):
        lm("hello")

    assert failing_provider.requests == 1


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("adapter_mode", ["auto", "chat", "json", "xml"])
@pytest.mark.parametrize("status", [400, 429, 500])
def test_task_step_sends_a_failed_request_once(
    transport: dict[str, str],
    adapter_mode: str,
    status: int,
    failing_provider: _FailingProvider,
) -> None:
    """The RLM action path. No adapter mode sends a request the provider
    failed a second time: the JSON fallback of `auto` is for an answer that
    does not parse. Under DSPy 3.2.1 `auto` sent it again in JSON format, and
    twice for a model that takes a response schema."""
    failing_provider.status = status
    run_config = RLMRunConfig(
        api_key="test-key", adapter_mode=adapter_mode, **transport
    )

    with (
        dspy.context(
            lm=_run_lm(run_config), adapter=build_adapter(run_config.adapter_mode)
        ),
        pytest.raises(dspy.LMError),
    ):
        dspy.Predict(_Action)(variables_info="none")

    assert failing_provider.requests == 1


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_request_log_holds_no_api_key(
    transport: dict[str, str], call: str, wire: _Wire
) -> None:
    """The key of a run reaches the provider and never the log."""
    lm = build_lm(api_key="wire-secret-key", num_retries=0, **transport)
    callback, records = _request_log()

    with dspy.context(lm=lm, adapter=build_adapter("auto"), callbacks=[callback]):
        if call == "prompt":
            lm("hello")
        else:
            dspy.Predict(_Action)(variables_info="none")

    (headers,) = wire.headers
    assert headers["authorization"] == "Bearer wire-secret-key"
    assert "wire-secret-key" not in json.dumps(records)


def test_request_log_holds_no_authorization_header(wire: _Wire) -> None:
    """A profile can set request headers. The log lists them without the
    value of one that carries a credential."""
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/openai/gpt-oss-20b",
        api_key="test-key",
        request_kwargs={"extra_headers": {"Authorization": "Bearer header-secret"}},
        num_retries=0,
    )
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        lm("hello")

    assert len(wire.bodies) == 1
    (event,) = [
        event
        for event in domain_events_from_otel_records(records)
        if event.get("event_type") == "llm.request"
    ]
    assert event["data"]["request_kwargs"]["extra_headers"] == {
        "Authorization": "***REDACTED***"
    }
    assert "header-secret" not in json.dumps(records)


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize(
    ("status", "requests"),
    [(429, 3), (500, 3), (503, 3), (400, 1), (401, 1), (404, 1)],
)
def test_only_transient_failures_are_retried(
    transport: dict[str, str],
    status: int,
    requests: int,
    failing_provider: _FailingProvider,
) -> None:
    """DSPy retries a rate limit or a server error. A request the provider
    rejects is sent once, however many retries are allowed."""
    failing_provider.status = status
    lm = build_lm(api_key="test-key", num_retries=2, **transport)

    with pytest.raises(dspy.LMError):
        lm("hello")

    assert failing_provider.requests == requests


def test_bundled_profiles_cover_both_transports() -> None:
    assert _LITELLM_PROFILES
    assert _CHATGPT_PROFILES
    assert all(isinstance(path, Path) for path in _PROFILES)

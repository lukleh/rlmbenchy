"""What each bundled LM profile puts on the wire.

DSPy rewrites request options on the way to the provider, and so does LiteLLM
for the ChatGPT profiles. These tests run the real ``build_lm`` -> DSPy path
and stop at the HTTP transport. A profile setting that is dropped, renamed, or
refused therefore fails here instead of in a paid live run.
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
from tests.lm_wire import (
    PROVIDER_REASONING,
    NativeWire,
    answer_for,
    system_text,
)

_PROFILES = {path.stem: load_lm_profile(path) for path in PROFILE_PATHS}
_CHATGPT_PROFILES = [
    pytest.param(profile, id=stem)
    for stem, profile in _PROFILES.items()
    if is_chatgpt_api_base(profile.api_base)
]

# The workbench runner adds a seed to the request settings of every profile.
_SEED = 7
_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_QWEN = {"temperature": 0.6, "top_p": 0.95, "reasoning": {"effort": "medium"}}
_GEMMA = {"temperature": 1.0, "top_p": 0.95, "reasoning": {"effort": "medium"}}
_GPT_OSS = {"temperature": 1.0, "top_p": 1.0, "reasoning": {"effort": "high"}}
# Every profile on DSPy's native engine: the URL its requests go to and the
# whole request body next to the prompt, the model id included. A plain prompt
# call, a step in `auto` adapter mode and a step in `json` adapter mode all
# send exactly this.
_NATIVE_WIRE: dict[str, tuple[str, dict[str, Any]]] = {
    "model-openrouter-google-gemma-4-26b-a4b_thinking": (
        _OPENROUTER_URL,
        {"model": "google/gemma-4-26b-a4b-it", **_GEMMA},
    ),
    "model-openrouter-google-gemma-4-31b_thinking": (
        _OPENROUTER_URL,
        {"model": "google/gemma-4-31b-it", **_GEMMA},
    ),
    "model-openrouter-openai-gpt-oss-120b_high": (
        _OPENROUTER_URL,
        {"model": "openai/gpt-oss-120b", **_GPT_OSS},
    ),
    "model-openrouter-openai-gpt-oss-20b_high": (
        _OPENROUTER_URL,
        {"model": "openai/gpt-oss-20b", **_GPT_OSS},
    ),
    "model-openrouter-qwen-qwen3-14b": (
        _OPENROUTER_URL,
        {"model": "qwen/qwen3-14b", **_QWEN},
    ),
    "model-openrouter-qwen-qwen3.5-27b_thinking": (
        _OPENROUTER_URL,
        {"model": "qwen/qwen3.5-27b", **_QWEN},
    ),
    "model-openrouter-qwen-qwen3.5-35b-a3b_thinking": (
        _OPENROUTER_URL,
        {"model": "qwen/qwen3.5-35b-a3b", **_QWEN},
    ),
    "model-nvidia-nemotron-3.5-super-vl-120b-a12b": (
        "https://integrate.api.nvidia.com/v1/chat/completions",
        {
            "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "temperature": 1.0,
            "top_p": 0.95,
        },
    ),
    "model-local-gpt-oss-20b": (
        "http://127.0.0.1:8001/v1/chat/completions",
        {
            "model": "gpt-oss-20b",
            "temperature": 1.0,
            "top_p": 1.0,
            # DSPy's name for `max_tokens` on a Chat Completions server.
            "max_completion_tokens": 1024,
        },
    ),
}
_NATIVE_PROFILES = [
    pytest.param(stem, id=stem)
    for stem, profile in _PROFILES.items()
    if not is_chatgpt_api_base(profile.api_base)
]
_OPENROUTER_QWEN3_14B = "model-openrouter-qwen-qwen3-14b"
_OPENROUTER = {
    "api_base": "https://openrouter.ai/api/v1",
    "model": "openrouter/qwen/qwen3-14b",
}
_LOCAL_SERVER = {"api_base": "http://127.0.0.1:8001/v1", "model": "gpt-oss-20b"}

# Every field of a ChatGPT Responses request.
_CHATGPT_FIELDS = {"model", "instructions", "input", "reasoning", "stream", "store"}
# Settings that say where a request goes and who sends it, not what it asks.
_CONNECTION_SETTINGS = {"api_base", "api_key", "extra_headers"}


class _Action(dspy.Signature):
    """Write the next REPL step. Its fields are those of the RLM action."""

    variables_info: str = dspy.InputField()
    reasoning: str = dspy.OutputField()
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


@pytest.fixture
def wire(native_wire: NativeWire, monkeypatch: pytest.MonkeyPatch) -> NativeWire:
    """The requests of both transports; none leaves the process.

    DSPy's native engine is answered by ``native_wire``. The ChatGPT
    transport sends through LiteLLM's HTTP client, which is answered here and
    recorded in the same lists.
    """

    def _send(
        self: httpx.Client, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        del self, kwargs
        body = json.loads(request.content)
        native_wire.urls.append(str(request.url))
        native_wire.bodies.append(body)
        native_wire.headers.append(dict(request.headers))
        if native_wire.status != 200:
            error = {"error": {"message": "refused", "code": native_wire.status}}
            return httpx.Response(native_wire.status, json=error, request=request)
        return _responses_stream(request, answer_for(body["instructions"]))

    monkeypatch.setattr(httpx.Client, "send", _send)
    return native_wire


@pytest.fixture
def sent_bodies(wire: NativeWire) -> list[dict[str, Any]]:
    """JSON bodies of the HTTP requests that were sent."""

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


def _events(records: list[dict[str, Any]], event_type: str) -> list[dict[str, Any]]:
    return [
        event
        for event in domain_events_from_otel_records(records)
        if event.get("event_type") == event_type
    ]


def _logged_options(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The generation options of each logged request."""

    return [
        {
            key: value
            for key, value in event["data"]["request_kwargs"].items()
            if key not in _CONNECTION_SETTINGS
        }
        for event in _events(records, "llm.request")
    ]


def _call(lm: dspy.LM, call: str, **options: Any) -> Any:
    """A plain prompt call, or one step in the named adapter mode."""

    if call == "prompt":
        return lm("hello", **options)
    with dspy.context(lm=lm, adapter=build_adapter(call)):
        return dspy.Predict(_Action)(variables_info="none", config=options)


def test_every_bundled_profile_has_its_wire_pinned() -> None:
    """A new bundled profile has to say what it sends: a native profile in
    `_NATIVE_WIRE`, a ChatGPT profile through the tests of that transport."""
    assert _NATIVE_PROFILES
    assert _CHATGPT_PROFILES
    assert {param.values[0] for param in _NATIVE_PROFILES} == set(_NATIVE_WIRE)
    assert len(_NATIVE_PROFILES) + len(_CHATGPT_PROFILES) == len(PROFILE_PATHS)
    assert all(isinstance(path, Path) for path in PROFILE_PATHS)


@pytest.mark.parametrize("stem", _NATIVE_PROFILES)
@pytest.mark.parametrize("call", ["prompt", "auto", "json"])
def test_profile_request_is_the_pinned_one(
    stem: str, call: str, wire: NativeWire
) -> None:
    """The `llm_query` path, the RLM action path and its JSON form: each
    sends the profile's settings and the run seed to the profile's endpoint
    under the provider's own model id, with nothing invented next to them.
    The JSON adapter asks for no `response_format`."""
    url, body = _NATIVE_WIRE[stem]

    result = _call(_build(_PROFILES[stem]), call)

    assert result
    assert wire.urls == [url]
    assert wire.options() == {**body, "seed": _SEED}
    assert wire.headers[0]["authorization"] == "Bearer test-key"


@pytest.mark.parametrize("stem", _NATIVE_PROFILES)
def test_step_prompt_asks_every_model_for_a_reasoning_field(
    stem: str, wire: NativeWire
) -> None:
    """The reasoning of a step is the text the model writes in the field it
    is asked for, whatever reasoning the provider returns next to it and
    whatever DSPy knows about the model. The provider's own reasoning stays
    in the run log."""
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        prediction = _call(_build(_PROFILES[stem]), "auto")

    assert "[[ ## reasoning ## ]]" in system_text(wire.bodies[0])
    assert prediction.reasoning == "Inspect first."
    (response,) = _events(records, "llm.response")
    assert response["data"]["reasoning_text"] == "Inspect first."
    assert response["data"]["response_message"]["reasoning_content"] == (
        PROVIDER_REASONING
    )
    assert response["data"]["finish_reason"] == "stop"


@pytest.mark.parametrize("stem", _NATIVE_PROFILES)
def test_adapter_call_options_override_profile_settings(
    stem: str, wire: NativeWire
) -> None:
    _call(_build(_PROFILES[stem]), "auto", temperature=0.25, max_tokens=321)

    sent = wire.options()
    assert sent["temperature"] == 0.25
    limit = "max_tokens" if "openrouter" in stem else "max_completion_tokens"
    assert sent[limit] == 321
    assert sent["seed"] == _SEED


@pytest.mark.parametrize("stem", _NATIVE_PROFILES)
@pytest.mark.parametrize("call", ["prompt", "auto", "json"])
def test_request_log_shows_the_options_as_dspy_holds_them(
    stem: str, call: str, wire: NativeWire
) -> None:
    """`llm.request` lists the generation options of a call under DSPy's own
    names, the same for every provider: the token limit is `max_tokens` and
    the reasoning setting an object, however the provider gets them. DSPy
    adds a reasoning summary to the object, which Chat Completions servers
    are not sent."""
    profile = _PROFILES[stem]
    expected = {**profile.request_kwargs, "seed": _SEED}
    if "reasoning" in expected:
        expected["reasoning"] = {**expected["reasoning"], "summary": "auto"}
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _call(_build(profile), call)

    assert len(wire.bodies) == 1
    assert _logged_options(records) == [expected]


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
    usage: dict[str, Any], call: str, wire: NativeWire
) -> None:
    """A provider's token counts do not always agree with each other; the
    first case here came back from OpenRouter. DSPy withholds a count the
    others contradict. The run log keeps what the provider reported."""
    wire.usage = usage
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _call(_build(_PROFILES[_OPENROUTER_QWEN3_14B]), call)

    (response,) = _events(records, "llm.response")
    stats = response["stats"]
    assert {
        key: stats[key] for key in ("prompt_tokens", "generated_tokens", "total_tokens")
    } == {
        "prompt_tokens": 24,
        "generated_tokens": 94,
        "total_tokens": usage["total_tokens"],
    }


@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_response_log_holds_the_cost_the_provider_reported(
    call: str, wire: NativeWire
) -> None:
    """OpenRouter reports what a call cost in `usage.cost`."""
    wire.usage = {**wire.usage, "cost": 0.000123}
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _call(_build(_PROFILES[_OPENROUTER_QWEN3_14B]), call)

    (response,) = _events(records, "llm.response")
    assert response["stats"]["cost_usd"] == 0.000123


@pytest.mark.parametrize("stem", _NATIVE_PROFILES)
def test_response_log_holds_no_cost_the_provider_did_not_report(
    stem: str, wire: NativeWire
) -> None:
    """No price table stands in: DSPy has no price for these models either."""
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _call(_build(_PROFILES[stem]), "prompt")

    (response,) = _events(records, "llm.response")
    assert "cost_usd" not in response["stats"]


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_reasoning_effort_reaches_each_kind_of_server(
    effort: str, wire: NativeWire
) -> None:
    """OpenRouter gets the effort as its `reasoning` object, any other Chat
    Completions server as `reasoning_effort`."""
    for endpoint in (_OPENROUTER, _LOCAL_SERVER):
        build_lm(
            api_key="test-key",
            request_kwargs={"reasoning": {"effort": effort}},
            num_retries=0,
            **endpoint,
        )("hello")

    openrouter, local = wire.bodies
    assert openrouter["reasoning"] == {"effort": effort}
    assert "reasoning_effort" not in openrouter
    assert local["reasoning_effort"] == effort
    assert "reasoning" not in local


def test_reasoning_can_be_turned_off(wire: NativeWire) -> None:
    for endpoint in (_OPENROUTER, _LOCAL_SERVER):
        build_lm(
            api_key="test-key",
            request_kwargs={"reasoning": {"enabled": False}},
            num_retries=0,
            **endpoint,
        )("hello")

    openrouter, local = wire.bodies
    assert openrouter["reasoning"] == {"enabled": False}
    assert local["reasoning_effort"] == "none"


@pytest.mark.parametrize(
    "setting",
    [
        {"include_reasoning": True},
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"reasoning_format": "deepseek"},
        {"usage": {"include": True}},
        {"extra_body": {"transforms": []}},
        {"extra_headers": {"X-Title": "rlmbenchy"}},
        {"no_such_setting": 1},
    ],
    ids=lambda setting: next(iter(setting)),
)
@pytest.mark.parametrize("endpoint", [_OPENROUTER, _LOCAL_SERVER], ids=["or", "local"])
@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_setting_dspy_cannot_send_fails_the_first_call_by_name(
    setting: dict[str, Any], endpoint: dict[str, str], call: str, wire: NativeWire
) -> None:
    """DSPy's native engine refuses a request setting it has no place for,
    and nothing is sent. The error names the setting. On LiteLLM such a
    setting went into the request body unchecked."""
    (name,) = setting
    lm = build_lm(api_key="test-key", request_kwargs=setting, num_retries=0, **endpoint)

    with pytest.raises(dspy.LMUnsupportedFeatureError, match=name):
        _call(lm, call)

    assert wire.bodies == []


@pytest.mark.parametrize("endpoint", [_OPENROUTER, _LOCAL_SERVER], ids=["or", "local"])
def test_top_k_is_not_sent_and_the_response_log_says_so(
    endpoint: dict[str, str], wire: NativeWire
) -> None:
    """DSPy has a `top_k` setting, and the Chat Completions wire has no
    field for it. DSPy drops it and records that with the response."""
    lm = build_lm(
        api_key="test-key", request_kwargs={"top_k": 20}, num_retries=0, **endpoint
    )
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _call(lm, "auto")

    assert "top_k" not in wire.bodies[0]
    (response,) = _events(records, "llm.response")
    (adaptation,) = response["data"]["adaptations"]
    assert adaptation["field"] == "config.top_k"
    assert adaptation["action"] == "dropped"
    assert adaptation["asked"] == 20


def test_local_server_without_a_key_is_sent_a_placeholder(wire: NativeWire) -> None:
    """DSPy refuses to send a request without a key, and a local server
    takes any."""
    build_lm(api_key="", num_retries=0, **_LOCAL_SERVER)("hello")

    assert wire.headers[0]["authorization"] == "Bearer not-needed"


def test_openrouter_without_a_key_fails_with_the_variable_to_set(
    wire: NativeWire, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    lm = build_lm(api_key="", num_retries=0, **_OPENROUTER)

    with pytest.raises(dspy.LMError, match="OPENROUTER_API_KEY"):
        lm("hello")

    assert wire.bodies == []


def test_request_log_lists_the_tools_of_a_prompt_call_as_sent(
    wire: NativeWire,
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
    lm = build_lm(api_key="test-key", num_retries=0, **_OPENROUTER)
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        lm("hello", tools=tools, tool_choice="auto")

    (body,) = wire.bodies
    (logged,) = _logged_options(records)
    assert logged["tools"] == tools
    assert logged["tool_choice"] == body["tool_choice"] == "auto"
    assert [tool["function"]["name"] for tool in body["tools"]] == ["lookup"]


@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_request_log_omits_a_default_the_call_cleared(
    call: str, wire: NativeWire
) -> None:
    lm = build_lm(
        api_key="test-key",
        request_kwargs={"temperature": 0.3, "top_p": 0.9},
        num_retries=0,
        **_OPENROUTER,
    )
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _call(lm, call, temperature=None)

    (body,) = wire.bodies
    assert "temperature" not in body
    assert _logged_options(records) == [{"top_p": 0.9}]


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
    call: str, wire: NativeWire, monkeypatch: pytest.MonkeyPatch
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


@pytest.fixture
def failing_provider(wire: NativeWire, monkeypatch: pytest.MonkeyPatch) -> NativeWire:
    """A provider that answers every request with an HTTP error status."""

    wire.status = 500
    # DSPy waits between two attempts.
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    return wire


_TRANSPORTS = [
    pytest.param(
        {
            "api_base": "https://openrouter.ai/api/v1",
            "model": "openrouter/openai/gpt-oss-20b",
        },
        id="native",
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
    transport: dict[str, str], status: int, failing_provider: NativeWire
) -> None:
    """The `llm_query` path. A task run leaves retries off, and then DSPy
    does not repeat a call on its own."""
    failing_provider.status = status
    lm = _run_lm(RLMRunConfig(api_key="test-key", **transport))

    with pytest.raises(dspy.LMError):
        lm("hello")

    assert len(failing_provider.bodies) == 1


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("adapter_mode", ["auto", "chat", "json", "xml"])
@pytest.mark.parametrize("status", [400, 429, 500])
def test_task_step_sends_a_failed_request_once(
    transport: dict[str, str],
    adapter_mode: str,
    status: int,
    failing_provider: NativeWire,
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

    assert len(failing_provider.bodies) == 1


@pytest.mark.usefixtures("no_codex_auth")
@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_request_log_holds_no_api_key(
    transport: dict[str, str], call: str, wire: NativeWire
) -> None:
    """The key of a run reaches the provider and never the log."""
    lm = build_lm(api_key="wire-secret-key", num_retries=0, **transport)
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _call(lm, call)

    (headers,) = wire.headers
    assert headers["authorization"] == "Bearer wire-secret-key"
    assert "wire-secret-key" not in json.dumps(records)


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
    failing_provider: NativeWire,
) -> None:
    """DSPy retries a rate limit or a server error. A request the provider
    rejects is sent once, however many retries are allowed."""
    failing_provider.status = status
    lm = build_lm(api_key="test-key", num_retries=2, **transport)

    with pytest.raises(dspy.LMError):
        lm("hello")

    assert len(failing_provider.bodies) == requests

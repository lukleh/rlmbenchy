"""What each bundled LM profile puts on the wire.

DSPy rewrites request options on the way to the provider. These tests run the
real ``build_lm`` -> DSPy path and stop at the HTTP transport. A profile setting that is dropped, renamed, or
refused therefore fails here instead of in a paid live run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import dspy
import pytest
from dspy.lm15 import DataPart

from rlmbenchy.lm_config import is_subscription_model
from rlmbenchy.logger.otel import domain_events_from_otel_records
from rlmbenchy.logger.rlm_logger import RLMLogger
from rlmbenchy.rlm.lm import build_lm
from rlmbenchy.rlm.runtime import LMLoggingCallback, build_adapter
from rlmbenchy.rlm.types import RLMRunConfig
from rlmbenchy.workbench.config import LMProfile, load_lm_profile
from tests.lm_profile_checks import PROFILE_PATHS
from tests.lm_wire import (
    CODEX_ACCOUNT_ID,
    JSON_ANSWER,
    PROVIDER_REASONING,
    FakeResponse,
    NativeWire,
    system_text,
)

_PROFILES = {path.stem: load_lm_profile(path) for path in PROFILE_PATHS}
# The ChatGPT subscription profiles, on DSPy's `openai-codex` route.
_SUBSCRIPTION_PROFILES = [
    pytest.param(stem, id=stem)
    for stem, profile in _PROFILES.items()
    if is_subscription_model(profile.model)
]

# The workbench runner adds a seed to the request settings of every profile.
_SEED = 7
_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_QWEN = {"temperature": 0.6, "top_p": 0.95, "reasoning": {"effort": "medium"}}
_GEMMA = {"temperature": 1.0, "top_p": 0.95, "reasoning": {"effort": "medium"}}
_GPT_OSS = {"temperature": 1.0, "top_p": 1.0, "reasoning": {"effort": "high"}}
# Every profile on a Chat Completions server: the URL its requests go to and the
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
    if not is_subscription_model(profile.model)
]
_SUBSCRIPTION_URL = "https://chatgpt.com/backend-api/codex/responses"
_SUBSCRIPTION_MODEL = "openai-codex:gpt-6.2-sol"
# Every ChatGPT subscription profile: the whole request body next to the
# prompt. DSPy asks for a reasoning summary and for a stream that is not
# stored, and the route has no field for the run seed.
_SUBSCRIPTION_WIRE: dict[str, dict[str, Any]] = {
    f"model-chatgpt-gpt-6.2-sol_{effort}": {
        "model": "gpt-6.2-sol",
        "reasoning": {"effort": effort, "summary": "auto"},
        "stream": True,
        "store": False,
    }
    for effort in ("low", "medium", "high", "xhigh", "max")
}
# The answer format of a step in JSON format. DSPy asks for a strict schema where
# its bundled model metadata says the model takes one, as it does for this model.
_STEP_SCHEMA_FORMAT = {
    "type": "json_schema",
    "name": "DSPyProgramOutputs",
    "schema": {
        "type": "object",
        "title": "DSPyProgramOutputs",
        "properties": {
            "reasoning": {"type": "string", "title": "Reasoning"},
            "code": {"type": "string", "title": "Code"},
        },
        "required": ["reasoning", "code"],
        "additionalProperties": False,
    },
    "strict": True,
}
_OPENROUTER_QWEN3_14B = "model-openrouter-qwen-qwen3-14b"
_OPENROUTER = {
    "api_base": "https://openrouter.ai/api/v1",
    "model": "openrouter/qwen/qwen3-14b",
}
_LOCAL_SERVER = {"api_base": "http://127.0.0.1:8001/v1", "model": "gpt-oss-20b"}

# Settings that say where a request goes and who sends it, not what it asks.
_CONNECTION_SETTINGS = {"api_base", "api_key", "extra_headers"}


class _Action(dspy.Signature):
    """Write the next REPL step. Its fields are those of the RLM action."""

    variables_info: str = dspy.InputField()
    reasoning: str = dspy.OutputField()
    code: str = dspy.OutputField()


@pytest.fixture
def wire(native_wire: NativeWire, codex_home: Path) -> NativeWire:
    """The requests DSPy sends; none leaves the process. A ChatGPT
    subscription profile finds a made-up Codex login in a temporary HOME."""

    del codex_home
    return native_wire


def _build(profile: LMProfile) -> dspy.LM:
    return build_lm(
        api_base=profile.api_base,
        model=profile.model,
        # A subscription profile takes no key: DSPy reads the Codex login.
        api_key="" if is_subscription_model(profile.model) else "test-key",
        request_kwargs={**profile.request_kwargs, "seed": _SEED},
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
    """A new bundled profile has to say what it sends: a profile on a Chat
    Completions server in `_NATIVE_WIRE`, a ChatGPT subscription profile in
    `_SUBSCRIPTION_WIRE`."""
    assert _NATIVE_PROFILES
    assert _SUBSCRIPTION_PROFILES
    assert {param.values[0] for param in _NATIVE_PROFILES} == set(_NATIVE_WIRE)
    assert {param.values[0] for param in _SUBSCRIPTION_PROFILES} == set(
        _SUBSCRIPTION_WIRE
    )
    assert len(_NATIVE_WIRE) + len(_SUBSCRIPTION_WIRE) == len(PROFILE_PATHS)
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
    and nothing is sent. The error names the setting."""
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


def _login_token(codex_home: Path) -> str:
    login = json.loads((codex_home / ".codex" / "auth.json").read_text())
    return login["tokens"]["access_token"]


@pytest.mark.parametrize("stem", _SUBSCRIPTION_PROFILES)
@pytest.mark.parametrize("call", ["prompt", "auto", "json"])
def test_subscription_profile_request_is_the_pinned_one(
    stem: str, call: str, wire: NativeWire, codex_home: Path
) -> None:
    """A ChatGPT subscription profile goes to DSPy's `openai-codex` route as
    written: one fixed address, the profile's reasoning effort, and the token
    and account of the Codex login DSPy reads itself. The run seed is not
    sent. In `json` mode DSPy also asks for an answer that fits the schema of
    the step."""
    body = dict(_SUBSCRIPTION_WIRE[stem])
    if call == "json":
        body["text"] = {"format": _STEP_SCHEMA_FORMAT}

    result = _call(_build(_PROFILES[stem]), call)

    assert result
    assert wire.urls == [_SUBSCRIPTION_URL]
    assert wire.options() == body
    (headers,) = wire.headers
    assert headers["authorization"] == f"Bearer {_login_token(codex_home)}"
    assert headers["chatgpt-account-id"] == CODEX_ACCOUNT_ID
    assert headers["originator"] == "lm15"
    assert headers["openai-beta"] == "responses=experimental"


@pytest.mark.parametrize("stem", _SUBSCRIPTION_PROFILES)
def test_subscription_retry_of_an_unreadable_step_asks_for_the_schema(
    stem: str, wire: NativeWire
) -> None:
    """`auto` mode asks again in JSON format when an answer does not parse, and
    only that second request carries the schema."""
    wire.answer = lambda body: JSON_ANSWER if "text" in body else "no fields here"

    prediction = _call(_build(_PROFILES[stem]), "auto")

    assert prediction.reasoning == "Inspect first."
    first, second = wire.options(0), wire.options(1)
    assert len(wire.bodies) == 2
    assert first == _SUBSCRIPTION_WIRE[stem]
    assert second == {**first, "text": {"format": _STEP_SCHEMA_FORMAT}}


@pytest.mark.parametrize(
    ("output_type", "answer"),
    [(Literal["yes", "no"], "yes"), (bool, True), (bool, False)],
)
def test_response_log_has_the_text_of_an_answer_dspy_returns_as_data(
    output_type: Any, answer: str | bool, wire: NativeWire
) -> None:
    """For a schema with a boolean or a choice of texts DSPy hands the answer
    back as data, not as text. The log shows it all the same."""
    text = json.dumps({"answer": answer})
    wire.answer = lambda body: text
    signature = dspy.Signature("question -> answer").with_updated_fields(
        "answer", type_=output_type
    )
    callback, records = _request_log()
    lm = _build(_PROFILES["model-chatgpt-gpt-6.2-sol_low"])

    with dspy.context(
        lm=lm,
        adapter=build_adapter("json"),
        callbacks=[callback],
    ):
        prediction = dspy.Predict(signature)(question="Is it?")

    assert prediction.answer == answer
    (part,) = lm.history[-1]["response"].message.parts
    assert isinstance(part, DataPart)
    (response,) = _events(records, "llm.response")
    assert json.loads(response["data"]["response_text"]) == {"answer": answer}
    message = response["data"]["response_message"]
    assert json.loads(message["content"]) == {"answer": answer}


def test_subscription_answer_with_a_number_json_cannot_hold_is_a_failed_call(
    wire: NativeWire,
) -> None:
    """DSPy checks the whole answer when it hands it back as data, also a
    field the signature does not have."""
    wire.answer = lambda body: '{"answer": false, "extra": 1e999}'
    callback, records = _request_log()

    with (
        dspy.context(
            lm=_build(_PROFILES["model-chatgpt-gpt-6.2-sol_low"]),
            adapter=build_adapter("json"),
            callbacks=[callback],
        ),
        pytest.raises(dspy.LMError, match="JSON-compatible"),
    ):
        dspy.Predict("question -> answer: bool")(question="Is it?")

    assert len(wire.bodies) == 1
    (error,) = _events(records, "llm.error")
    assert error["data"]["error_type"] == "LMUnexpectedError"


@pytest.mark.parametrize("stem", _SUBSCRIPTION_PROFILES)
@pytest.mark.parametrize("call", ["prompt", "auto", "json"])
def test_subscription_request_log_names_the_seed_dspy_dropped(
    stem: str, call: str, wire: NativeWire
) -> None:
    """`llm.request` lists the options as DSPy holds them, the run seed
    among them. `llm.response` says that DSPy did not send it."""
    profile = _PROFILES[stem]
    effort = profile.request_kwargs["reasoning"]["effort"]
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _call(_build(profile), call)

    assert len(wire.bodies) == 1
    (logged,) = _logged_options(records)
    assert logged["reasoning"] == {"effort": effort, "summary": "auto"}
    assert logged["seed"] == _SEED
    assert "temperature" not in logged
    (response,) = _events(records, "llm.response")
    (adaptation,) = response["data"]["adaptations"]
    assert adaptation["field"] == "config.seed"
    assert adaptation["action"] == "dropped"
    assert adaptation["asked"] == _SEED
    assert response["stats"]["prompt_tokens"] == 11
    assert response["stats"]["generated_tokens"] == 7
    assert "cost_usd" not in response["stats"]


@pytest.mark.parametrize("stem", _SUBSCRIPTION_PROFILES)
def test_subscription_step_prompt_asks_for_a_reasoning_field(
    stem: str, wire: NativeWire
) -> None:
    """DSPy knows the model reasons natively. The step still gets its
    reasoning from the field the prompt asks for."""
    prediction = _call(_build(_PROFILES[stem]), "auto")

    assert "[[ ## reasoning ## ]]" in system_text(wire.bodies[0])
    assert prediction.reasoning == "Inspect first."


@pytest.mark.parametrize("setting", [{"temperature": 0.7}, {"top_p": 0.9}])
def test_subscription_route_sends_a_sampling_setting_as_written(
    setting: dict[str, Any], wire: NativeWire
) -> None:
    """Nothing is dropped on the profile's behalf. The ChatGPT backend
    rejects these settings, so a profile must not carry them."""
    lm = build_lm(
        api_base=None,
        model=_SUBSCRIPTION_MODEL,
        api_key="",
        request_kwargs=setting,
        num_retries=0,
    )

    lm("hello")

    (name,) = setting
    assert wire.options()[name] == setting[name]


@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_subscription_route_refuses_a_token_limit_by_name(
    call: str, wire: NativeWire
) -> None:
    """The backend has no output cap, and DSPy does not drop one silently."""
    lm = build_lm(
        api_base=None,
        model=_SUBSCRIPTION_MODEL,
        api_key="",
        request_kwargs={"max_tokens": 1024},
        num_retries=0,
    )

    with pytest.raises(dspy.LMUnsupportedFeatureError, match="max_tokens"):
        _call(lm, call)

    assert wire.bodies == []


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
            "api_key": "wire-secret-key",
        },
        id="native",
    ),
    pytest.param(
        {"api_base": None, "model": _SUBSCRIPTION_MODEL, "api_key": ""},
        id="subscription",
    ),
]


def _run_lm(run_config: RLMRunConfig) -> dspy.LM:
    return build_lm(
        api_base=run_config.api_base,
        model=run_config.model,
        api_key=run_config.api_key,
        num_retries=run_config.num_retries,
    )


@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("status", [400, 401, 404, 429, 500, 503])
def test_task_run_sends_a_failed_request_once(
    transport: dict[str, Any], status: int, failing_provider: NativeWire
) -> None:
    """The `llm_query` path. A task run leaves retries off, and then DSPy
    does not repeat a call on its own."""
    failing_provider.status = status
    lm = _run_lm(RLMRunConfig(**transport))

    with pytest.raises(dspy.LMError):
        lm("hello")

    assert len(failing_provider.bodies) == 1


@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("adapter_mode", ["auto", "chat", "json", "xml"])
@pytest.mark.parametrize("status", [400, 429, 500])
def test_task_step_sends_a_failed_request_once(
    transport: dict[str, Any],
    adapter_mode: str,
    status: int,
    failing_provider: NativeWire,
) -> None:
    """The RLM action path. No adapter mode sends a request the provider
    failed a second time: the JSON fallback of `auto` is for an answer that
    does not parse. Under DSPy 3.2.1 `auto` sent it again in JSON format, and
    twice for a model that takes a response schema."""
    failing_provider.status = status
    run_config = RLMRunConfig(adapter_mode=adapter_mode, **transport)

    with (
        dspy.context(
            lm=_run_lm(run_config), adapter=build_adapter(run_config.adapter_mode)
        ),
        pytest.raises(dspy.LMError),
    ):
        dspy.Predict(_Action)(variables_info="none")

    assert len(failing_provider.bodies) == 1


@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize("call", ["prompt", "auto"])
def test_request_log_holds_no_api_key(
    transport: dict[str, Any], call: str, wire: NativeWire
) -> None:
    """The key of a run, or the token of the Codex login, reaches the
    provider and never the log."""
    lm = build_lm(num_retries=0, **transport)
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _call(lm, call)

    (headers,) = wire.headers
    scheme, _, secret = headers["authorization"].partition(" ")
    assert scheme == "Bearer"
    assert len(secret) >= len("wire-secret-key")
    assert secret not in json.dumps(records)


@pytest.mark.parametrize("transport", _TRANSPORTS)
@pytest.mark.parametrize(
    ("status", "requests"),
    [(429, 3), (500, 3), (503, 3), (400, 1), (401, 1), (404, 1)],
)
def test_only_transient_failures_are_retried(
    transport: dict[str, Any],
    status: int,
    requests: int,
    failing_provider: NativeWire,
) -> None:
    """DSPy retries a rate limit or a server error. A request the provider
    rejects is sent once, however many retries are allowed."""
    failing_provider.status = status
    lm = build_lm(num_retries=2, **transport)

    with pytest.raises(dspy.LMError):
        lm("hello")

    assert len(failing_provider.bodies) == requests


def test_token_limit_under_its_other_name_builds_an_openai_reasoning_model(
    wire: NativeWire,
) -> None:
    """`dspy.LM` raises a bare TypeError for `max_completion_tokens` here."""
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/openai/gpt-5.5",
        api_key="test-key",
        request_kwargs={"max_completion_tokens": 20000},
    )

    lm("hello")

    body = wire.bodies[0]
    assert body.get("max_tokens", body.get("max_completion_tokens")) == 20000


@pytest.mark.parametrize("endpoint", [_OPENROUTER, _LOCAL_SERVER], ids=["or", "local"])
@pytest.mark.parametrize("choices", [{"choices": []}, {"choices": None}, {}])
def test_answer_without_choices_is_a_failed_call(
    endpoint: dict[str, str],
    choices: dict[str, Any],
    wire: NativeWire,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DSPy reads such a body as an empty answer, which would be scored as
    the model's own."""
    body = {"id": "x", "object": "chat.completion", "model": "m", **choices}
    monkeypatch.setattr(
        wire, "respond", lambda _: FakeResponse(200, json.dumps(body).encode())
    )
    lm = build_lm(api_key="test-key", num_retries=0, **endpoint)
    callback, records = _request_log()

    with (
        dspy.context(callbacks=[callback]),
        pytest.raises(dspy.LMServerError, match="without any choices"),
    ):
        lm("hello")

    assert len(_events(records, "llm.error")) == 1
    assert _events(records, "llm.response") == []


@pytest.mark.parametrize("endpoint", [_OPENROUTER, _LOCAL_SERVER], ids=["or", "local"])
def test_empty_answer_with_a_choice_is_still_an_answer(
    endpoint: dict[str, str], wire: NativeWire
) -> None:
    wire.answer = lambda _: ""

    assert build_lm(api_key="test-key", **endpoint)("hello") is not None


def test_nvidia_calls_are_logged_under_the_profile_model(wire: NativeWire) -> None:
    """`openai/` is the wire format `build_lm` picks, not who runs the model."""
    stem = "model-nvidia-nemotron-3.5-super-vl-120b-a12b"
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        _build(_PROFILES[stem])("hello")

    for kind in ("llm.request", "llm.response"):
        (event,) = _events(records, kind)
        assert event["data"]["model"] == _PROFILES[stem].model
    providers = {
        record["attributes"]["gen_ai.provider.name"]
        for record in records
        if "gen_ai.provider.name" in record.get("attributes", {})
    }
    assert providers == {"nvidia"}


def test_candidates_with_a_withheld_count_are_summed_in_full(
    wire: NativeWire, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DSPy withholds the output count of the second candidate and sums the
    rest, which looks complete."""
    plain = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    usages = iter(
        [plain, {**plain, "completion_tokens_details": {"reasoning_tokens": 4}}]
    )
    respond = wire.respond

    def _respond(request: Any) -> FakeResponse:
        wire.usage = next(usages)
        return respond(request)

    monkeypatch.setattr(wire, "respond", _respond)
    callback, records = _request_log()

    with dspy.context(callbacks=[callback]):
        build_lm(api_key="test-key", **_OPENROUTER)("hello", n=2)

    (response,) = _events(records, "llm.response")
    assert response["stats"]["prompt_tokens"] == 10
    assert response["stats"]["generated_tokens"] == 6
    assert response["stats"]["total_tokens"] == 16


def test_sub_model_response_log_says_what_dspy_dropped(
    wire: NativeWire, monkeypatch: pytest.MonkeyPatch
) -> None:
    lm = build_lm(api_key="test-key", request_kwargs={"top_k": 20}, **_OPENROUTER)
    callback, records = _request_log()
    monkeypatch.setattr(callback, "_inside_repl", lambda: True)

    with dspy.context(callbacks=[callback]):
        lm("hello")

    (response,) = _events(records, "subllm.response")
    (adaptation,) = response["data"]["adaptations"]
    assert adaptation["field"] == "config.top_k"

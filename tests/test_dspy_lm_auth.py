from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import dspy
import pytest
from dspy.lm15 import Config, Message, Request

from rlmbenchy.lm_config import parse_lm_config
from rlmbenchy.rlm.lm import ProfileLM, build_lm, resolve_model_api_key
from rlmbenchy.workbench.config import load_lm_profile
from tests.lm_wire import (
    NativeWire,
    responses_created,
    responses_failed,
    responses_text,
)

_SUBSCRIPTION_MODEL = "openai-codex:gpt-6.2-sol"
_OTHER_HOST = "https://example.invalid/v1"


def test_load_config_parses_optional_lm_auth_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "server.toml"
    config_path.write_text(
        """
[lm]
api_base = "https://example.com/v1"
model = "some-model"
api_key_env = "SERVER_TEST_KEY"
""".strip(),
        encoding="utf-8",
    )

    config = load_lm_profile(config_path)

    assert config.api_base == "https://example.com/v1"
    assert config.model == "some-model"
    assert config.api_key is None
    assert config.api_key_env == "SERVER_TEST_KEY"


def test_load_config_preserves_reasoning_effort_without_allowlist(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "custom_effort.toml"
    config_path.write_text(
        """
[lm]
model = "openai-codex:gpt-6.2-sol"

[lm.request]
reasoning = { effort = "future-tier" }
""".strip(),
        encoding="utf-8",
    )

    config = load_lm_profile(config_path)

    assert config.request_kwargs["reasoning"] == {"effort": "future-tier"}


def test_resolve_model_api_key_from_named_env(monkeypatch):
    monkeypatch.setenv("SERVER_TEST_KEY", "test-value")

    resolved = resolve_model_api_key(
        api_base="https://example.com/v1",
        api_key_env="SERVER_TEST_KEY",
    )

    assert resolved == "test-value"


def test_resolve_model_api_key_prefers_env_over_explicit_key(monkeypatch) -> None:
    monkeypatch.setenv("SERVER_TEST_KEY", "test-value")

    resolved = resolve_model_api_key(
        api_base="https://example.com/v1",
        api_key="config-key",
        api_key_env="SERVER_TEST_KEY",
    )

    assert resolved == "test-value"


def test_resolve_model_api_key_defaults_blank_for_a_server_that_is_not_openrouter() -> (
    None
):
    resolved = resolve_model_api_key(
        api_base="https://example.com/v1",
    )

    assert resolved == ""


def test_build_lm_sends_an_openrouter_model_to_dspy_as_written() -> None:
    lm = build_lm(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/openai/gpt-oss-20b",
        api_key="key-123",
        request_kwargs={"temperature": 1.0},
    )

    assert lm.model == "openrouter/openai/gpt-oss-20b"
    # DSPy's native engine, which refuses a setting and has no fallback.
    assert lm.engine == "lm15"
    assert lm.kwargs["api_base"] == "https://openrouter.ai/api/v1"
    assert lm.kwargs["temperature"] == 1.0
    assert lm.cache is False


@pytest.mark.parametrize(
    "model", ["gpt-oss-20b", "nvidia/nemotron-3.5-super-vl-120b-a12b"]
)
def test_build_lm_takes_any_other_model_for_a_chat_completions_server(
    model: str,
) -> None:
    lm = build_lm(
        api_base="http://127.0.0.1:8001/v1",
        model=model,
        api_key="key-123",
    )

    assert lm.model == f"openai/{model}"
    assert lm.engine == "lm15"
    assert lm.model_type == "chat"
    assert lm.kwargs["api_key"] == "key-123"


@pytest.mark.parametrize("name", ["provider", "engine", "model_type", "cache"])
def test_build_lm_refuses_a_dspy_lm_argument_among_the_request_settings(
    name: str,
) -> None:
    """`dspy.LM` would take these for arguments of its own: `provider`, which
    OpenRouter profiles used to carry, is its fine-tuning provider, and
    `cache` would turn on the response cache that runs are made without."""
    with pytest.raises(ValueError, match=f"lm.request.{name} is not a request"):
        build_lm(
            api_base="https://openrouter.ai/api/v1",
            model="openrouter/openai/gpt-oss-20b",
            api_key="key-123",
            request_kwargs={name: {"sort": "price"}},
        )


# ---------------------------------------------------------------------------
# The ChatGPT subscription route: `openai-codex:...`
# ---------------------------------------------------------------------------


def _subscription_lm(**request_kwargs: object) -> dspy.LM:
    return build_lm(
        api_base=None,
        model=_SUBSCRIPTION_MODEL,
        api_key="",
        request_kwargs=dict(request_kwargs),
        num_retries=0,
    )


def _write_profile(tmp_path: Path, lines: str) -> Path:
    path = tmp_path / "subscription.toml"
    path.write_text(lines, encoding="utf-8")
    return path


def test_subscription_profile_gets_no_default_api_base_or_temperature(
    tmp_path: Path,
) -> None:
    """Every other profile without an `api_base` gets OpenRouter's, and a
    default temperature. DSPy would send the subscription token to that
    address, and the ChatGPT backend rejects a temperature."""
    profile = load_lm_profile(
        _write_profile(tmp_path, f'[lm]\nmodel = "{_SUBSCRIPTION_MODEL}"\n')
    )

    assert profile.api_base is None
    assert profile.request_kwargs == {}
    assert profile.api_key is None
    assert profile.api_key_env is None


@pytest.mark.parametrize(
    ("setting", "line"),
    [
        ("api_base", f'api_base = "{_OTHER_HOST}"'),
        ("api_base", 'api_base = "https://chatgpt.com/backend-api/codex"'),
        ("api_key", 'api_key = "some-key"'),
        ("api_key_env", 'api_key_env = "OPENAI_API_KEY"'),
    ],
)
def test_subscription_profile_with_an_address_or_a_key_does_not_load(
    setting: str, line: str, tmp_path: Path
) -> None:
    path = _write_profile(tmp_path, f'[lm]\nmodel = "{_SUBSCRIPTION_MODEL}"\n{line}\n')

    with pytest.raises(ValueError, match=rf"lm\.{setting} cannot be set"):
        load_lm_profile(path)


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({"api_base": _OTHER_HOST}, id="api_base"),
        pytest.param(
            {"api_base": "https://openrouter.ai/api/v1"}, id="openrouter-default"
        ),
        pytest.param(
            {"api_base": None, "request_kwargs": {"api_base": _OTHER_HOST}},
            id="request-api_base",
        ),
        pytest.param(
            {"api_base": None, "request_kwargs": {"base_url": _OTHER_HOST}},
            id="request-base_url",
        ),
        pytest.param({"api_base": None, "base_url": _OTHER_HOST}, id="base_url"),
    ],
)
def test_build_lm_refuses_an_api_base_for_a_subscription_model_before_building(
    arguments: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """DSPy's route sends the subscription token to the address it is given.
    No LM is built for one, so none can be called."""

    def _no_lm(*args: object, **kwargs: object) -> None:
        raise AssertionError("an LM was built")

    monkeypatch.setattr("rlmbenchy.rlm.lm.ProfileLM", _no_lm)
    monkeypatch.setattr(dspy, "LM", _no_lm)

    with pytest.raises(ValueError, match="subscription token"):
        build_lm(model=_SUBSCRIPTION_MODEL, api_key="", **arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("variable", ["OPENAI-CODEX_API_BASE", "OPENAI-CODEX_BASE_URL"])
@pytest.mark.parametrize("when", ["build", "call"])
@pytest.mark.usefixtures("codex_home")
def test_subscription_model_is_refused_while_the_environment_names_an_address(
    variable: str, when: str, monkeypatch: pytest.MonkeyPatch, native_wire: NativeWire
) -> None:
    """With no address on the LM or the call, DSPy takes one from the
    environment and sends the subscription token there."""
    if when == "build":
        monkeypatch.setenv(variable, _OTHER_HOST)
        with pytest.raises(ValueError, match=variable):
            build_lm(api_base=None, model=_SUBSCRIPTION_MODEL, api_key="")
        return
    lm = build_lm(api_base=None, model=_SUBSCRIPTION_MODEL, api_key="")
    monkeypatch.setenv(variable, _OTHER_HOST)
    with pytest.raises(ValueError, match=variable):
        lm("hello")
    assert native_wire.urls == []


@pytest.mark.parametrize(
    ("model", "api_base"),
    [
        ("chatgpt/gpt-6.2-sol", "https://chatgpt.com/backend-api/codex"),
        ("chatgpt/gpt-6.2-sol", None),
        ("gpt-6.2-sol", "https://chatgpt.com/backend-api/codex"),
        ("gpt-6.2-sol", "https://chatgpt.com/backend-api"),
    ],
)
def test_a_profile_for_the_earlier_chatgpt_transport_is_refused_by_name(
    model: str, api_base: str | None
) -> None:
    """Read as it stands it would be a Chat Completions request to the
    ChatGPT backend."""
    with pytest.raises(ValueError, match="openai-codex:<model>"):
        build_lm(api_base=api_base, model=model, api_key="")
    lm_table = {"model": model, **({"api_base": api_base} if api_base else {})}
    with pytest.raises(ValueError, match="openai-codex:<model>"):
        parse_lm_config(
            {"lm": lm_table},
            default_api_base="https://openrouter.ai/api/v1",
            default_model="openrouter/openai/gpt-oss-20b",
        )


def test_build_lm_refuses_a_key_for_a_subscription_model() -> None:
    """DSPy ignores a key on this route. A profile that names one would look
    as if it chose the account."""
    with pytest.raises(ValueError, match="takes no API key"):
        build_lm(api_base=None, model=_SUBSCRIPTION_MODEL, api_key="some-key")


def test_build_lm_needs_an_api_base_for_a_model_dspy_does_not_route() -> None:
    with pytest.raises(ValueError, match="needs an api_base"):
        build_lm(api_base=None, model="gpt-oss-20b", api_key="")


@pytest.mark.usefixtures("codex_home")
def test_build_lm_sends_a_subscription_model_to_dspy_as_written() -> None:
    lm = _subscription_lm(reasoning={"effort": "high"})

    assert isinstance(lm, ProfileLM)
    assert lm.model == _SUBSCRIPTION_MODEL
    assert lm.engine == "lm15"
    assert lm.kwargs["reasoning"] == {"effort": "high"}
    assert not {"api_base", "base_url", "api_key"} & set(lm.kwargs)
    assert lm.cache is False


@pytest.mark.usefixtures("codex_home")
@pytest.mark.parametrize("name", ["api_base", "base_url"])
@pytest.mark.parametrize("how", ["call", "copy", "acall"])
def test_subscription_lm_refuses_an_api_base_at_call_time(
    name: str, how: str, native_wire: NativeWire
) -> None:
    lm = _subscription_lm()

    with pytest.raises(ValueError, match="subscription token"):
        if how == "call":
            lm("hello", **{name: _OTHER_HOST})
        elif how == "copy":
            lm.copy(**{name: _OTHER_HOST})("hello")
        else:
            asyncio.run(lm.acall("hello", **{name: _OTHER_HOST}))

    assert native_wire.urls == []


def test_subscription_call_leaves_a_valid_login_untouched(
    codex_home: Path, native_wire: NativeWire
) -> None:
    """DSPy rewrites the login only to refresh a token that is about to
    expire."""
    login = codex_home / ".codex" / "auth.json"
    before = hashlib.sha256(login.read_bytes()).hexdigest()

    assert _subscription_lm()("hello") == ["ok"]

    assert hashlib.sha256(login.read_bytes()).hexdigest() == before
    assert len(native_wire.urls) == 1


def test_subscription_lm_without_a_login_fails_as_an_lm_error(
    native_wire: NativeWire,
) -> None:
    """Without the `codex_home` fixture a test finds no login, never the one
    of whoever runs the tests."""
    with pytest.raises(dspy.LMError, match="codex login"):
        _subscription_lm()("hello")

    assert native_wire.urls == []


_FAILED_STREAMS = [
    pytest.param(
        lambda model: [responses_created(model), responses_failed(model)],
        id="failed",
    ),
    pytest.param(
        lambda model: [
            responses_created(model),
            responses_failed(model, code="rate_limit_exceeded"),
        ],
        id="rate-limited",
    ),
    pytest.param(
        lambda model: [
            responses_created(model),
            *responses_text("half an ans"),
            responses_failed(model),
        ],
        id="failed-after-text",
    ),
    pytest.param(
        lambda model: [responses_created(model), *responses_text("half an ans")],
        id="ended-without-completing",
    ),
]


@pytest.mark.usefixtures("codex_home")
def test_dspy_returns_a_failed_response_as_an_empty_answer(
    native_wire: NativeWire,
) -> None:
    """The DSPy 3.5.0 behaviour `ProfileLM` exists for: a stream that
    ends in `response.failed` comes back as an answer with no text and no
    usage. When this test fails, DSPy reports the failure itself and the
    check in `ProfileLM.update_history` can go."""
    native_wire.stream_events = lambda model: [
        responses_created(model),
        responses_failed(model),
    ]
    lm = dspy.LM(_SUBSCRIPTION_MODEL, engine="lm15", cache=False, num_retries=0)

    assert lm("hello") == [""]
    assert lm.history[-1]["usage"] == {}


@pytest.mark.usefixtures("codex_home")
def test_subscription_call_with_several_candidates_that_report_usage_succeeds(
    native_wire: NativeWire,
) -> None:
    """DSPy records the candidates of an `n > 1` call as a tuple."""
    outputs = _subscription_lm()("hello", n=2)

    assert len(outputs) == 2
    assert len(native_wire.urls) == 2


@pytest.mark.usefixtures("codex_home")
@pytest.mark.parametrize("events", _FAILED_STREAMS)
def test_subscription_response_without_usage_is_a_failed_call(
    events: object, native_wire: NativeWire
) -> None:
    native_wire.stream_events = events  # type: ignore[assignment]
    lm = _subscription_lm()

    with pytest.raises(dspy.LMProviderError, match="without a usage record"):
        lm("hello")

    assert len(native_wire.urls) == 1


@pytest.mark.usefixtures("codex_home")
@pytest.mark.parametrize("adapter_mode", ["auto", "chat", "json", "xml"])
def test_subscription_step_without_usage_is_an_lm_error_not_a_parse_failure(
    adapter_mode: str, native_wire: NativeWire
) -> None:
    """An empty answer would not parse, and `auto` would ask again in JSON
    format. The step fails on the first request instead."""
    from rlmbenchy.rlm.runtime import build_adapter

    class _Action(dspy.Signature):
        variables_info: str = dspy.InputField()
        reasoning: str = dspy.OutputField()
        code: str = dspy.OutputField()

    native_wire.stream_events = lambda model: [
        responses_created(model),
        responses_failed(model),
    ]

    with (
        dspy.context(lm=_subscription_lm(), adapter=build_adapter(adapter_mode)),
        pytest.raises(dspy.LMProviderError, match="without a usage record"),
    ):
        dspy.Predict(_Action)(variables_info="none")

    assert len(native_wire.urls) == 1


@pytest.mark.usefixtures("codex_home")
def test_task_run_records_a_response_without_usage_as_an_lm_error(
    native_wire: NativeWire, tmp_path: Path
) -> None:
    """The run loop stops on the failed call. It does not count a parse
    failure and ask again."""
    from rlmbenchy.logger.otel import domain_events_from_otel_records
    from rlmbenchy.logger.rlm_logger import RLMLogger
    from rlmbenchy.rlm.executor import run_task
    from rlmbenchy.rlm.types import RLMRunConfig, StopReason

    native_wire.stream_events = lambda model: [
        responses_created(model),
        responses_failed(model),
    ]
    records: list[dict[str, object]] = []

    task_run, _logger = run_task(
        signature="task -> answer",
        run_config=RLMRunConfig(
            api_base=None,
            model=_SUBSCRIPTION_MODEL,
            api_key="",
            request_kwargs={"reasoning": {"effort": "low"}, "seed": 1},
        ),
        task_inputs={"task": "demo task"},
        logger=RLMLogger(log_dir=tmp_path, on_event=records.append),
        repl_backend="local",
    )

    assert task_run.status == "error"
    assert task_run.stop_reason == StopReason.EXECUTION_ERROR.value
    assert "LMProviderError" in str(task_run.error)
    assert "without a usage record" in str(task_run.error)
    assert len(native_wire.urls) == 1
    events = domain_events_from_otel_records(records)
    kinds = [event["event_type"] for event in events]
    assert kinds.count("llm.error") == 1
    assert "llm.response" not in kinds
    (error,) = [event for event in events if event["event_type"] == "llm.error"]
    assert error["data"]["error_type"] == "LMProviderError"
    assert StopReason.PARSE_FAILURE.value not in str(events)


@pytest.mark.usefixtures("codex_home")
@pytest.mark.parametrize("how", ["call", "acall"])
@pytest.mark.parametrize(
    ("api_base", "model"),
    [
        ("https://openrouter.ai/api/v1", "openrouter/openai/gpt-oss-20b"),
        ("http://127.0.0.1:8001/v1", "gpt-oss-20b"),
    ],
)
def test_copy_to_a_subscription_model_keeps_the_token_from_the_old_address(
    api_base: str, model: str, how: str, native_wire: NativeWire
) -> None:
    lm = build_lm(api_base=api_base, model=model, api_key="key-123")
    copied = lm.copy(model=_SUBSCRIPTION_MODEL)

    with pytest.raises(ValueError, match="subscription token"):
        if how == "call":
            copied("hello")
        else:
            asyncio.run(copied.acall("hello"))

    assert native_wire.urls == []


@pytest.mark.usefixtures("codex_home")
@pytest.mark.parametrize("how", ["build", "call", "acall", "copy", "request"])
def test_subscription_model_takes_no_stop_sequence(
    how: str, native_wire: NativeWire
) -> None:
    """DSPy cuts the answer itself on this route and loses the usage record,
    so a good answer would be reported as a failed response."""
    with pytest.raises(ValueError, match="takes no stop sequence"):
        if how == "build":
            _subscription_lm(stop=["END"])
        elif how == "call":
            _subscription_lm()("hello", stop=["END"])
        elif how == "acall":
            asyncio.run(_subscription_lm().acall("hello", stop=["END"]))
        elif how == "copy":
            _subscription_lm().copy(stop=["END"])("hello")
        else:
            request = Request(
                model=_SUBSCRIPTION_MODEL,
                messages=(Message.user("hello"),),
                config=Config(stop=("END",)),
            )
            _subscription_lm()(request)

    assert native_wire.urls == []


@pytest.mark.parametrize(
    "api_base",
    [
        "http://127.0.0.1:4000/v1",
        "https://proxy.example/openrouter.ai/v1",
        "https://openrouter.ai.example/v1",
    ],
)
def test_openrouter_key_is_not_sent_to_another_host(
    api_base: str, monkeypatch: pytest.MonkeyPatch, native_wire: NativeWire
) -> None:
    """Without a key DSPy takes OPENROUTER_API_KEY, whatever the address."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    model = "openrouter/openai/gpt-oss-20b"
    api_key = resolve_model_api_key(api_base=api_base)

    assert api_key == ""
    with pytest.raises(ValueError, match="needs a key of its own"):
        build_lm(api_base=api_base, model=model, api_key=api_key)

    # A profile can still name a key for that address.
    build_lm(api_base=api_base, model=model, api_key="proxy-key")("hello")
    assert native_wire.headers[0]["authorization"] == "Bearer proxy-key"


@pytest.mark.parametrize(
    "api_base",
    ["https://openrouter.ai/api/v1", "https://eu.openrouter.ai/api/v1"],
)
def test_openrouter_key_is_sent_to_openrouter(
    api_base: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")

    assert resolve_model_api_key(api_base=api_base) == "openrouter-key"


@pytest.mark.parametrize("model", ["openrouter/openai/gpt-oss-20b", "my-model"])
def test_a_second_address_never_gets_the_key_of_the_first(
    model: str, monkeypatch: pytest.MonkeyPatch, native_wire: NativeWire
) -> None:
    """The key is looked up for `lm.api_base`, OpenRouter's by default. DSPy
    would send it to an address among the request settings."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    api_base = "https://openrouter.ai/api/v1"

    with pytest.raises(ValueError, match="write lm.api_base"):
        build_lm(
            api_base=api_base,
            model=model,
            api_key=resolve_model_api_key(api_base=api_base),
            request_kwargs={"api_base": _OTHER_HOST},
        )

    assert native_wire.urls == []

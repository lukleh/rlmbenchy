"""Telemetry-contract regression: drive LMLoggingCallback end-to-end.

These tests exist because the helper-level tests in
``test_response_extraction_compact.py`` assert what each extractor
returns, but they do not exercise the callsite wiring in
``LMLoggingCallback.on_lm_start`` / ``on_lm_end``. A change that
shuffles the ``data`` / ``stats`` / ``summary`` buckets, changes which
extractor feeds which field, or breaks the outputs-fallback would still
pass the helper suite. This file catches that class of regression by
simulating a full LM call lifecycle and inspecting the emitted telemetry
events.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import dspy
import pytest
from dspy.clients.cache import Cache
from dspy.lm15 import (
    Config,
    Message,
    Request,
    Response,
    TextPart,
    ThinkingPart,
    Usage,
)

from rlmbenchy.logger.otel import domain_events_from_otel_records
from rlmbenchy.logger.rlm_logger import RLMLogger
from rlmbenchy.rlm.runtime import LMLoggingCallback, build_adapter


class _FakeLM:
    """Minimal DSPy-LM-shaped stand-in for the callback."""

    def __init__(self, model: str, history: list[dict[str, Any]]) -> None:
        self.model = model
        self.kwargs: dict[str, Any] = {}
        self.history = history


def _lm_inputs(text: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """The inputs DSPy passes to `on_lm_start` for an adapter-driven call.

    An adapter carries the generation options of a call in the request and
    leaves `options` empty.
    """
    return {
        "prompt": Request(
            model="openai/fake",
            messages=(Message.user(text),),
            config=Config(**(options or {})),
        ),
        "options": {},
        "cache": None,
        "rollout_id": None,
    }


class _ScriptedEngine:
    """DSPy engine that returns one canned canonical response, without I/O."""

    def __init__(self, response_parts: tuple[Any, ...], provider_data: Any = None):
        self._parts = response_parts
        self._provider_data = provider_data
        self.calls = 0

    def complete(self, request: Request) -> Response:
        self.calls += 1
        return Response(
            id="resp_1",
            model=request.model,
            message=Message(role="assistant", parts=self._parts),
            finish_reason="stop",
            usage=Usage(input_tokens=13, output_tokens=5),
            provider_data=self._provider_data,
        )


def _capture_events(tmp_path) -> tuple[RLMLogger, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    logger = RLMLogger(log_dir=None, on_event=events.append)
    # Callback's _emit path reads task_id from `_task_id`; None is fine.
    del tmp_path
    return logger, events


def _find(events: list[dict[str, Any]], event_type: str) -> dict[str, Any]:
    domain_events = domain_events_from_otel_records(events)
    for entry in domain_events:
        if entry.get("event_type") == event_type:
            return entry
    raise AssertionError(
        f"No {event_type!r} event emitted. Saw: "
        f"{[e.get('event_type') for e in domain_events]}"
    )


def _openai_chat_history_entry(outputs: Any) -> dict[str, Any]:
    """A DSPy-history-entry-shaped dict for an answer of "4".

    DSPy stores the outputs it returns to the caller in the entry; the
    callback finds the entry of a call by that object. The response is DSPy's
    canonical one, with the provider's own body in `provider_data`.
    """
    usage = {"prompt_tokens": 13, "completion_tokens": 1, "total_tokens": 14}
    message = {"role": "assistant", "content": "4"}
    return {
        "prompt": "solve: 2+2",
        "outputs": outputs,
        "response": Response(
            id="chatcmpl_1",
            model="fake",
            message=Message(role="assistant", parts=(TextPart(text="4"),)),
            finish_reason="stop",
            usage=Usage(input_tokens=13, output_tokens=1),
            provider_data={
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {**usage, "cost": 0.00042},
            },
        ),
    }


def test_callback_emits_llm_request_with_expected_buckets(tmp_path) -> None:
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)

    fake_lm = _FakeLM(model="openai/fake", history=[])
    callback.on_lm_start(
        "call_req",
        fake_lm,
        _lm_inputs("solve: 2+2", {"temperature": 0.0}),
    )

    request = _find(events, "llm.request")
    data = request["data"]
    stats = request["stats"]
    summary = request["summary"]

    assert data["model"] == "openai/fake"
    assert data["request_index"] == 1
    assert data["messages"] == [{"role": "user", "content": "solve: 2+2"}]
    assert data["request_kwargs"] == {"temperature": 0.0}
    assert data["provider_request"]["model"] == "openai/fake"
    assert data["provider_request"]["messages"] == data["messages"]
    assert stats["prompt_chars"] == len("solve: 2+2")
    assert summary == {}


def test_callback_emits_llm_response_with_telemetry_contract_keys(tmp_path) -> None:
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)

    fake_lm = _FakeLM(model="openai/fake", history=[])
    callback.on_lm_start(
        "call_1",
        fake_lm,
        _lm_inputs("solve: 2+2"),
    )

    # Simulate DSPy appending the response to the LM history after the call.
    outputs = [{"text": "4"}]
    fake_lm.history.append(_openai_chat_history_entry(outputs))

    callback.on_lm_end("call_1", outputs=outputs, exception=None)

    response = _find(events, "llm.response")
    data = response["data"]
    stats = response["stats"]
    summary = response["summary"]

    # data bucket: request index + redacted provider response + preview text
    # + extractor-sourced response_message / reasoning / finish_reason
    assert data["request_index"] == 1
    assert data["response_text"] == "4"
    assert data["response_message"] == {"role": "assistant", "content": "4"}
    assert "reasoning_text" not in data  # OpenAI chat has no reasoning
    assert data["finish_reason"] == "stop"
    assert data["provider_response"]["choices"][0]["message"]["content"] == "4"

    # stats bucket: token usage, elapsed_ms, and cost_usd
    assert stats["prompt_tokens"] == 13
    assert stats["generated_tokens"] == 1
    assert stats["total_tokens"] == 14
    assert stats["cost_usd"] == round(0.00042, 8)
    assert isinstance(stats["elapsed_ms"], int)
    assert stats["elapsed_ms"] >= 0

    # summary bucket: preview + usage rollup
    assert summary["response_preview"] == "4"
    assert summary["usage"] == {
        "prompt_tokens": 13,
        "generated_tokens": 1,
        "total_tokens": 14,
    }


def test_callback_response_preview_falls_back_to_dspy_outputs(tmp_path) -> None:
    """If the response has no extractable text, the preview must fall back
    to the DSPy outputs passed to on_lm_end. This is the ``extract_preview``
    contract at the callsite."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)

    fake_lm = _FakeLM(model="openai/fake", history=[])
    callback.on_lm_start(
        "call_fallback",
        fake_lm,
        _lm_inputs("hi"),
    )
    # Response with no choices/output arrays — preview extractor yields "".
    outputs = [{"text": "from-outputs-fallback"}]
    fake_lm.history.append(
        {
            "response": {"usage": {"prompt_tokens": 5, "completion_tokens": 3}},
            "outputs": outputs,
        }
    )

    callback.on_lm_end("call_fallback", outputs=outputs, exception=None)

    response = _find(events, "llm.response")
    assert response["data"]["response_text"] == "from-outputs-fallback"
    assert response["summary"]["response_preview"] == "from-outputs-fallback"


def test_callback_emits_llm_error_on_exception(tmp_path) -> None:
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)

    fake_lm = _FakeLM(model="openai/fake", history=[])
    callback.on_lm_start(
        "call_err",
        fake_lm,
        _lm_inputs("x"),
    )
    callback.on_lm_end("call_err", outputs=None, exception=RuntimeError("boom"))

    error = _find(events, "llm.error")
    assert error["data"]["error_type"] == "RuntimeError"
    assert error["data"]["error_message"] == "boom"
    assert error["data"]["provider_error"] == {
        "type": "RuntimeError",
        "message": "boom",
    }
    assert "elapsed_ms" in error["stats"]


def test_callback_usage_from_history_entry_usage_field(tmp_path) -> None:
    """The usage DSPy recorded for the call in its history entry is logged.
    This regression-pins the (response, history_entry) argument order at the
    callsite."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)

    fake_lm = _FakeLM(model="openai/fake", history=[])
    callback.on_lm_start(
        "call_hist",
        fake_lm,
        _lm_inputs("x"),
    )
    # Response has no usage; history entry has usage alongside response.
    outputs = ["ok"]
    fake_lm.history.append(
        {
            "response": {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            },
            "outputs": outputs,
            "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
        }
    )

    callback.on_lm_end("call_hist", outputs=outputs, exception=None)

    response = _find(events, "llm.response")
    assert response["stats"]["prompt_tokens"] == 7
    assert response["stats"]["generated_tokens"] == 2
    assert response["stats"]["total_tokens"] == 9


class _Answer(dspy.Signature):
    """Answer the question."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


def test_callback_logs_adapter_call_through_real_dspy_lm(tmp_path) -> None:
    """Drive the callback through DSPy itself, so the request and response
    shapes are the ones DSPy really produces rather than hand-built stand-ins."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    engine = _ScriptedEngine(
        (
            ThinkingPart(text="Add the numbers."),
            TextPart(text="[[ ## answer ## ]]\n4\n\n[[ ## completed ## ]]"),
        )
    )
    lm = dspy.LM("openai/fake", engine=engine, cache=False, top_k=20)

    with dspy.context(
        lm=lm,
        adapter=dspy.ChatAdapter(use_json_adapter_fallback=False),
        callbacks=[callback],
    ):
        prediction = dspy.Predict(_Answer)(question="solve: 2+2")

    assert prediction.answer == "4"

    request = _find(events, "llm.request")
    messages = request["data"]["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "solve: 2+2" in messages[1]["content"]
    assert request["data"]["prompt"] is None
    assert request["data"]["request_kwargs"]["top_k"] == 20
    assert request["data"]["provider_request"]["messages"] == messages
    assert request["stats"]["prompt_chars"] == sum(
        len(message["content"]) for message in messages
    )

    response = _find(events, "llm.response")
    data = response["data"]
    assert data["response_text"].startswith("[[ ## answer ## ]]")
    assert data["response_message"]["role"] == "assistant"
    assert data["reasoning_text"] == "Add the numbers."
    assert data["finish_reason"] == "stop"
    assert response["stats"]["prompt_tokens"] == 13
    assert response["stats"]["generated_tokens"] == 5
    assert response["stats"]["total_tokens"] == 18
    assert response["summary"]["usage"]["total_tokens"] == 18


def test_callback_logs_provider_body_of_real_dspy_response(tmp_path) -> None:
    """A canonical response carries the provider's own body; the log keeps it
    and reads the provider-reported cost from it. The finish reason is the
    canonical one."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    provider_body = {
        "id": "chatcmpl_1",
        "choices": [
            {
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "4"},
            }
        ],
        "usage": {
            "prompt_tokens": 13,
            "completion_tokens": 5,
            "total_tokens": 18,
            "cost": 0.00042,
        },
    }
    engine = _ScriptedEngine((TextPart(text="4"),), provider_data=provider_body)
    lm = dspy.LM("openai/fake", engine=engine, cache=False, callbacks=[callback])

    outputs = lm("solve: 2+2")

    assert outputs == ["4"]
    request = _find(events, "llm.request")
    assert request["data"]["prompt"] == "solve: 2+2"
    assert request["data"]["messages"] == [{"role": "user", "content": "solve: 2+2"}]
    response = _find(events, "llm.response")
    assert response["data"]["provider_response"] == provider_body
    assert response["data"]["finish_reason"] == "stop"
    assert response["stats"]["prompt_tokens"] == 13
    assert response["stats"]["generated_tokens"] == 5
    assert response["stats"]["cost_usd"] == round(0.00042, 8)


def _priced_engine(text: str = "4") -> _ScriptedEngine:
    """An engine whose provider body reports the cost of the completion."""
    return _ScriptedEngine(
        (TextPart(text=text),),
        provider_data={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "4"},
                }
            ],
            "usage": {"prompt_tokens": 13, "completion_tokens": 5, "cost": 0.5},
        },
    )


def _find_all(events: list[dict[str, Any]], event_type: str) -> list[dict[str, Any]]:
    return [
        entry
        for entry in domain_events_from_otel_records(events)
        if entry.get("event_type") == event_type
    ]


def test_callback_logs_generation_options_of_adapter_call(tmp_path) -> None:
    """An adapter folds the options of a call into the request it hands to the
    LM. The log must show those, not just the LM's own defaults."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    engine = _ScriptedEngine(
        (TextPart(text="[[ ## answer ## ]]\n4\n\n[[ ## completed ## ]]"),)
    )
    lm = dspy.LM(
        "openai/fake",
        engine=engine,
        cache=False,
        temperature=0.3,
        max_tokens=100,
        top_k=20,
        seed=7,
    )

    with dspy.context(
        lm=lm,
        adapter=dspy.ChatAdapter(use_json_adapter_fallback=False),
        callbacks=[callback],
    ):
        dspy.Predict(_Answer)(
            question="solve: 2+2", config={"temperature": 0.9, "max_tokens": 777}
        )

    request_kwargs = _find(events, "llm.request")["data"]["request_kwargs"]
    assert request_kwargs["temperature"] == 0.9
    assert request_kwargs["max_tokens"] == 777
    assert request_kwargs["top_k"] == 20
    assert request_kwargs["seed"] == 7


def test_callback_logs_call_options_over_lm_defaults(tmp_path) -> None:
    """The options of a prompt call replace the LM's defaults in the request,
    and so in the log."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    lm = dspy.LM(
        "openai/fake",
        engine=_ScriptedEngine((TextPart(text="4"),)),
        cache=False,
        temperature=0.3,
        max_tokens=100,
        callbacks=[callback],
    )

    lm("solve: 2+2", temperature=0.9)

    request_kwargs = _find(events, "llm.request")["data"]["request_kwargs"]
    assert request_kwargs["temperature"] == 0.9
    assert request_kwargs["max_tokens"] == 100


def test_callback_logs_request_passed_by_keyword(tmp_path) -> None:
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    lm = dspy.LM(
        "openai/fake",
        engine=_ScriptedEngine((TextPart(text="4"),)),
        cache=False,
        callbacks=[callback],
    )

    lm(request=Request(model="openai/fake", messages=(Message.user("solve: 2+2"),)))

    request = _find(events, "llm.request")
    assert request["data"]["messages"] == [{"role": "user", "content": "solve: 2+2"}]
    assert "request" not in request["data"]["request_kwargs"]
    assert request["stats"]["prompt_chars"] == len("solve: 2+2")


def test_callback_pairs_overlapping_calls_with_their_own_history_entries(
    tmp_path,
) -> None:
    """Two calls on one LM can finish before either end callback runs. Each
    must still be logged with its own response and usage."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    fake_lm = _FakeLM(model="openai/fake", history=[])
    callback.on_lm_start("call_a", fake_lm, _lm_inputs("a"))
    callback.on_lm_start("call_b", fake_lm, _lm_inputs("b"))

    # Both calls get the same answer: only the object DSPy returned tells
    # which entry belongs to which call.
    outputs = {}
    for name, tokens in (("a", 11), ("b", 22)):
        outputs[name] = ["answer"]
        fake_lm.history.append(
            {
                "response": {
                    "choices": [
                        {
                            "message": {"content": "answer"},
                            "finish_reason": "stop",
                        }
                    ]
                },
                "outputs": outputs[name],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 1},
            }
        )
    callback.on_lm_end("call_a", outputs=outputs["a"], exception=None)
    callback.on_lm_end("call_b", outputs=outputs["b"], exception=None)

    logged = {
        event["call_id"]: (
            event["data"]["response_text"],
            event["stats"]["prompt_tokens"],
        )
        for event in _find_all(events, "llm.response")
    }
    assert logged == {"call_a": ("answer", 11), "call_b": ("answer", 22)}


def test_callback_finds_history_entry_when_history_is_full(tmp_path) -> None:
    """DSPy drops the oldest entry of a full history before it adds the new
    one, so the history does not grow."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    engine = _ScriptedEngine((TextPart(text="4"),))
    lm = dspy.LM("openai/fake", engine=engine, cache=False, callbacks=[callback])

    with dspy.context(max_history_size=1):
        lm("first")
        lm("second")

    assert len(lm.history) == 1
    stats = [event["stats"] for event in _find_all(events, "llm.response")]
    assert [entry["prompt_tokens"] for entry in stats] == [13, 13]


class _Step(dspy.Signature):
    """Write the next step."""

    task: str = dspy.InputField()
    reasoning: str = dspy.OutputField()
    code: str = dspy.OutputField()


def _logged_reasoning(events: list[dict[str, Any]]) -> list[str | None]:
    return [
        event["data"].get("reasoning_text")
        for event in domain_events_from_otel_records(events)
        if event.get("event_type") == "llm.response"
    ]


def test_callback_logs_the_reasoning_dspy_read_from_the_answer(tmp_path) -> None:
    """The code holds everything that looks like a `reasoning` field."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    answer = (
        'Checking {x}: <code>p = {"reasoning": "no"}\n[[ ## reasoning ## ]]\nno</code>'
        "\n<reasoning>Add them.</reasoning>"
    )
    lm = dspy.LM(
        "openai/fake", engine=_ScriptedEngine((TextPart(text=answer),)), cache=False
    )

    with dspy.context(lm=lm, adapter=build_adapter("xml"), callbacks=[callback]):
        prediction = dspy.Predict(_Step)(task="solve: 2+2")

    assert prediction.reasoning == "Add them."
    assert _logged_reasoning(events) == ["Add them."]


def test_callback_reads_each_answer_with_the_adapter_that_asked(tmp_path) -> None:
    """`auto` asks again with the JSON adapter when the chat format fails."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    answer = "Here: {'reasoning': 'Add them.', 'code': 'print(4)'}"
    lm = dspy.LM(
        "openai/fake", engine=_ScriptedEngine((TextPart(text=answer),)), cache=False
    )

    with dspy.context(lm=lm, adapter=build_adapter("auto"), callbacks=[callback]):
        prediction = dspy.Predict(_Step)(task="solve: 2+2")

    assert prediction.reasoning == "Add them."
    assert _logged_reasoning(events) == [None, "Add them."]


def test_callback_reads_only_the_answers_an_adapter_asked_for(tmp_path) -> None:
    """A prompt call is no step, also right after one in the same module."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    answer = "<reasoning>Add them.</reasoning><code>print(4)</code>"
    lm = dspy.LM(
        "openai/fake", engine=_ScriptedEngine((TextPart(text=answer),)), cache=False
    )
    adapter = build_adapter("xml")

    class _Module(dspy.Module):
        def forward(self) -> None:
            adapter(lm, {}, _Step, [], {"task": "solve: 2+2"})
            lm("solve: 2+2")
            dspy.Predict(_Step)(task="solve: 2+2")
            # A prompt that is written but not sent, or whose call fails.
            adapter.format(_Step, [], {"task": "solve: 2+2"})
            lm("solve: 2+2")

    with dspy.context(lm=lm, adapter=adapter, callbacks=[callback]):
        _Module()()

    assert _logged_reasoning(events) == ["Add them.", None, "Add them.", None]


def test_callback_keeps_the_formats_of_parallel_calls_apart(tmp_path) -> None:
    """Two adapters called at once in threads of one module."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    both_formatted = threading.Barrier(2, timeout=10)
    answers = {
        "xml": "Checking {x}: <reasoning>Of xml.</reasoning><code>x</code>",
        "json": "{'reasoning': 'Of json.', 'code': 'x'}",
    }

    class _WaitingEngine(_ScriptedEngine):
        def complete(self, request: Request) -> Response:
            both_formatted.wait()
            return super().complete(request)

    def _ask(mode: str) -> None:
        engine = _WaitingEngine((TextPart(text=answers[mode]),))
        lm = dspy.LM("openai/fake", engine=engine, cache=False)
        build_adapter(mode)(lm, {}, _Step, [], {"task": "solve: 2+2"})

    class _Module(dspy.Module):
        def forward(self) -> None:
            with ThreadPoolExecutor() as pool:
                for future in [
                    pool.submit(contextvars.copy_context().run, _ask, mode)
                    for mode in answers
                ]:
                    future.result()

    with dspy.context(callbacks=[callback]):
        _Module()()

    assert sorted(map(str, _logged_reasoning(events))) == ["Of json.", "Of xml."]


@pytest.mark.parametrize("returned", [None, {"reasoning": 4}])
def test_callback_logs_response_when_the_adapter_returns_nonsense(
    tmp_path, returned: Any
) -> None:
    class _Odd(dspy.XMLAdapter):
        def parse(self, signature: Any, completion: str) -> Any:
            return returned

    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    lm = dspy.LM(
        "openai/fake", engine=_ScriptedEngine((TextPart(text="4"),)), cache=False
    )

    with (
        dspy.context(lm=lm, adapter=_Odd(), callbacks=[callback]),
        contextlib.suppress(Exception),
    ):
        dspy.Predict(_Step)(task="solve: 2+2")

    assert _logged_reasoning(events) == [None]


def test_callback_logs_response_an_adapter_cannot_handle(tmp_path) -> None:
    """DSPy drops what a callback raises, and the event would be lost."""

    class _Broken(dspy.XMLAdapter):
        def parse(self, signature: Any, completion: str) -> dict[str, Any]:
            raise RuntimeError("boom")

    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    lm = dspy.LM(
        "openai/fake", engine=_ScriptedEngine((TextPart(text="4"),)), cache=False
    )

    with (
        dspy.context(lm=lm, adapter=_Broken(), callbacks=[callback]),
        pytest.raises(RuntimeError, match="boom"),
    ):
        dspy.Predict(_Step)(task="solve: 2+2")

    assert _find(events, "llm.response")["data"]["response_text"] == "4"


def test_callback_logs_request_call_without_history(tmp_path) -> None:
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    lm = dspy.LM("openai/fake", engine=_priced_engine(), cache=False)

    with dspy.context(disable_history=True, callbacks=[callback]):
        lm(Request(model="openai/fake", messages=(Message.user("solve: 2+2"),)))

    assert lm.history == []
    response = _find(events, "llm.response")
    assert response["data"]["response_text"] == "4"
    assert response["stats"]["prompt_tokens"] == 13
    assert response["stats"]["cost_usd"] == 0.5


@pytest.mark.parametrize("call", ["request", "prompt"])
def test_callback_logs_empty_text_for_empty_model_output(tmp_path, call: str) -> None:
    """A model that spends its whole budget on hidden reasoning returns no
    text; the log must say so rather than describe the response object."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    engine = _ScriptedEngine((ThinkingPart(text="Still thinking."),))
    lm = dspy.LM("openai/fake", engine=engine, cache=False, callbacks=[callback])

    if call == "request":
        lm(Request(model="openai/fake", messages=(Message.user("solve: 2+2"),)))
    else:
        lm("solve: 2+2")

    response = _find(events, "llm.response")
    assert response["data"]["response_text"] == ""
    assert response["summary"]["response_preview"] == ""
    assert response["data"]["reasoning_text"] == "Still thinking."


def test_callback_sums_usage_and_cost_of_every_candidate(tmp_path) -> None:
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    engine = _priced_engine()
    lm = dspy.LM("openai/fake", engine=engine, cache=False, callbacks=[callback])

    outputs = lm("solve: 2+2", n=3)

    assert len(outputs) == 3
    assert engine.calls == 3
    stats = _find(events, "llm.response")["stats"]
    assert stats["prompt_tokens"] == 39
    assert stats["generated_tokens"] == 15
    assert stats["cost_usd"] == 1.5


@pytest.fixture
def memory_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """A memory-only DSPy cache for one test; the default one lives on disk."""
    monkeypatch.setitem(
        vars(dspy),
        "cache",
        Cache(enable_disk_cache=False, enable_memory_cache=True, disk_cache_dir=None),
    )


@pytest.mark.usefixtures("memory_cache")
def test_callback_logs_no_usage_or_cost_for_cache_hit(tmp_path) -> None:
    """A call DSPy answers from its cache spends nothing."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    engine = _priced_engine()
    lm = dspy.LM("openai/fake", engine=engine, cache=True, callbacks=[callback])

    assert lm("solve: 2+2") == lm("solve: 2+2")

    assert engine.calls == 1
    first, second = _find_all(events, "llm.response")
    assert first["stats"]["prompt_tokens"] == 13
    assert first["stats"]["cost_usd"] == 0.5
    assert second["data"]["response_text"] == "4"
    assert second["stats"]["prompt_tokens"] is None
    assert second["stats"]["generated_tokens"] is None
    assert "cost_usd" not in second["stats"]
    assert "usage" not in second["summary"]


@pytest.mark.usefixtures("memory_cache")
def test_callback_logs_no_usage_or_cost_for_cached_adapter_call(tmp_path) -> None:
    """An adapter call is found in the history by the response DSPy returns
    for it. A cache hit shows whether it was found: only the entry says that
    the call spent nothing."""
    logger, events = _capture_events(tmp_path)
    callback = LMLoggingCallback(logger=logger)
    engine = _priced_engine("[[ ## answer ## ]]\n4\n\n[[ ## completed ## ]]")
    lm = dspy.LM("openai/fake", engine=engine, cache=True)

    with dspy.context(
        lm=lm,
        adapter=dspy.ChatAdapter(use_json_adapter_fallback=False),
        callbacks=[callback],
    ):
        answers = [
            dspy.Predict(_Answer)(question="solve: 2+2").answer for _ in range(2)
        ]

    assert answers == ["4", "4"]
    assert engine.calls == 1
    first, second = _find_all(events, "llm.response")
    assert first["stats"]["prompt_tokens"] == 13
    assert first["stats"]["cost_usd"] == 0.5
    assert second["stats"]["prompt_tokens"] is None
    assert "cost_usd" not in second["stats"]

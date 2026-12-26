"""Regression tests for the compact LM response extraction API.

These tests pin the observable telemetry-log contract: given a canonical DSPy
response, each of the public `extract_*` helpers produces a stable value.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import dspy
import pytest
from dspy.lm15 import (
    Adaptation,
    Config,
    DataPart,
    Message,
    Reasoning,
    Request,
    Response,
    TextPart,
    ThinkingPart,
    Usage,
)
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import AdapterParseError

from rlmbenchy.rlm._response_extraction import (
    adaptations_to_dicts,
    extract_cost,
    extract_finish_reason,
    extract_message,
    extract_preview,
    extract_reasoning,
    extract_usage,
    prompt_and_messages,
    request_options,
    response_to_dict,
)
from rlmbenchy.rlm.runtime import build_adapter


def _response(
    text: str | None = "Final answer: 4.",
    *,
    thinking: str | None = None,
    provider_data: Any = None,
    finish_reason: str = "stop",
) -> Response:
    """A canonical response, as DSPy records it for every provider."""
    parts: list[Any] = []
    if thinking is not None:
        parts.append(ThinkingPart(text=thinking))
    if text is not None:
        parts.append(TextPart(text=text))
    return Response(
        id="resp_1",
        model="openai/fake",
        message=Message(role="assistant", parts=tuple(parts)),
        finish_reason=finish_reason,
        usage=Usage(input_tokens=42, output_tokens=8),
        provider_data=provider_data,
    )


def _openrouter_body(cost: float | None = 0.00123) -> dict[str, Any]:
    """The provider's own response body, with the cost OpenRouter reports."""
    usage: dict[str, Any] = {
        "prompt_tokens": 42,
        "completion_tokens": 8,
        "total_tokens": 50,
    }
    if cost is not None:
        usage["cost"] = cost
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Final answer: 4."},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def _history_entry_with_usage() -> dict[str, Any]:
    return {
        "response": None,
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
    }


_NO_USAGE = {"prompt_tokens": None, "generated_tokens": None, "total_tokens": None}


# ---------------------------------------------------------------------------
# extract_usage
# ---------------------------------------------------------------------------


def test_extract_usage_reads_the_response_without_a_history_entry() -> None:
    assert extract_usage(_response(), history_entry=None) == {
        "prompt_tokens": 42,
        "generated_tokens": 8,
        "total_tokens": 50,
    }


def test_extract_usage_falls_back_to_history_when_response_missing() -> None:
    usage = extract_usage(None, _history_entry_with_usage())
    assert usage == {
        "prompt_tokens": 5,
        "generated_tokens": 7,
        "total_tokens": 12,
    }


def test_extract_usage_prefers_dspy_call_record_over_response() -> None:
    # DSPy's record of the call wins: it is what the call itself spent.
    usage = extract_usage(_response(), _history_entry_with_usage())
    assert usage == {
        "prompt_tokens": 5,
        "generated_tokens": 7,
        "total_tokens": 12,
    }


def test_extract_usage_is_empty_for_cache_hit() -> None:
    # DSPy records a call it answered from its cache with empty usage.
    assert extract_usage(_response(), {"usage": {}}) == _NO_USAGE


def test_extract_usage_fills_withheld_counts_from_provider_body() -> None:
    """DSPy's record of a call lacks a count the provider's numbers
    contradict. The provider's own body still has it."""
    response = _response(
        provider_data={
            "usage": {
                "prompt_tokens": 24,
                "completion_tokens": 94,
                "total_tokens": 118,
            }
        }
    )
    withheld = {"usage": {"prompt_tokens": 24, "total_tokens": 118}}

    assert extract_usage(response, withheld) == {
        "prompt_tokens": 24,
        "generated_tokens": 94,
        "total_tokens": 118,
    }


def test_extract_usage_keeps_dspy_counts_over_provider_body() -> None:
    response = _response(
        provider_data={
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        }
    )

    assert extract_usage(response, _history_entry_with_usage()) == extract_usage(
        None, _history_entry_with_usage()
    )


def test_extract_usage_of_cache_hit_ignores_provider_body() -> None:
    response = _response(provider_data=_openrouter_body())

    assert extract_usage(response, {"usage": {}}) == _NO_USAGE


def test_extract_usage_returns_empty_when_nothing_present() -> None:
    assert extract_usage(None, None) == _NO_USAGE


# ---------------------------------------------------------------------------
# extract_cost
# ---------------------------------------------------------------------------


def test_extract_cost_reads_the_cost_the_provider_reported() -> None:
    assert extract_cost(_response(provider_data=_openrouter_body())) == 0.00123


def test_extract_cost_prefers_the_provider_figure_over_dspy_estimate() -> None:
    response = _response(provider_data=_openrouter_body())

    assert extract_cost(response, {"usage": {"total_tokens": 50}, "cost": 0.5}) == (
        0.00123
    )


def test_extract_cost_ignores_the_estimate_dspy_recorded() -> None:
    """DSPy prices a call from a list for the models it knows. That is not
    what the provider billed."""
    response = _response(provider_data=_openrouter_body(cost=None))
    entry = {"usage": {"total_tokens": 50}, "cost": 0.0007}

    assert extract_cost(response, entry) is None


def test_extract_cost_returns_none_when_absent() -> None:
    response = _response(provider_data=_openrouter_body(cost=None))

    assert extract_cost(response) is None
    assert extract_cost(response, {"usage": {"total_tokens": 50}, "cost": None}) is None
    assert extract_cost(_response()) is None


def test_extract_cost_none_for_none_response() -> None:
    assert extract_cost(None) is None


def test_extract_cost_none_for_cache_hit() -> None:
    # The cached response still carries the cost of the original call.
    response = _response(provider_data=_openrouter_body())

    assert extract_cost(response, {"usage": {}}) is None


def test_extract_cost_sums_every_candidate() -> None:
    responses = (
        _response(provider_data=_openrouter_body()),
        _response(provider_data=_openrouter_body(cost=0.0)),
        _response(provider_data=_openrouter_body()),
    )

    assert extract_cost(responses) == pytest.approx(0.00246)
    assert extract_cost((_response(),)) is None


# ---------------------------------------------------------------------------
# extract_finish_reason
# ---------------------------------------------------------------------------


def test_extract_finish_reason_is_the_canonical_one() -> None:
    assert extract_finish_reason(_response()) == "stop"
    assert extract_finish_reason(_response(finish_reason="length")) == "length"


def test_extract_finish_reason_none_for_none_response() -> None:
    assert extract_finish_reason(None) is None


# ---------------------------------------------------------------------------
# extract_preview
# ---------------------------------------------------------------------------


def test_extract_preview_is_the_answer_text() -> None:
    assert extract_preview(_response(thinking="Add them.")) == "Final answer: 4."


def test_extract_preview_falls_back_to_dspy_outputs() -> None:
    preview = extract_preview(None, outputs=[{"text": "fallback content"}])
    assert preview == "fallback content"


def test_extract_preview_is_empty_for_output_without_text() -> None:
    """A prompt call that only produced hidden reasoning returns its output as
    a dict with no text. The preview is that empty text."""
    outputs = [{"text": None, "reasoning_content": "Still thinking."}]

    assert extract_preview(None, outputs) == ""


def test_extract_preview_empty_when_nothing_available() -> None:
    assert extract_preview(None) == ""


def test_extract_preview_is_empty_for_response_without_text() -> None:
    response = _response(None, thinking="Add them.", finish_reason="length")

    # A request call hands the response itself to the end callback.
    assert extract_preview(response, response) == ""


# ---------------------------------------------------------------------------
# extract_reasoning
# ---------------------------------------------------------------------------


def test_extract_reasoning_falls_back_to_the_provider_reasoning() -> None:
    assert extract_reasoning(_response(thinking="Add them.")) == "Add them."


def test_extract_reasoning_none_when_absent() -> None:
    assert extract_reasoning(_response()) is None


def test_extract_reasoning_none_for_none_response() -> None:
    assert extract_reasoning(None) is None


class _Step(dspy.Signature):
    """Write the next step."""

    task: str = dspy.InputField()
    reasoning: str = dspy.OutputField()
    code: str = dspy.OutputField()


class _Answer(dspy.Signature):
    """Answer the question."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


_XML = "<reasoning>\nAdd them.\n</reasoning>\n<code>\nprint({1: 4})\n</code>"
_FAKE = "<reasoning>\nthink step by step\n</reasoning>"
_FAKE_JSON = '{"reasoning": "think step by step"}'


@pytest.mark.parametrize(
    ("mode", "content"),
    [
        pytest.param(
            "chat",
            "[[ ## reasoning ## ]]\nAdd them.\n\n[[ ## code ## ]]\nprint(4)\n\n"
            "[[ ## completed ## ]]",
            id="chat",
        ),
        pytest.param("xml", _XML, id="xml"),
        pytest.param(
            "json", '{"reasoning": "Add them.", "code": "print(4)"}', id="json"
        ),
        pytest.param("xml", f"<think>\nHm.\n</think>\n{_XML}", id="xml-after-think"),
        pytest.param("xml", f"```xml\n{_XML}\n```", id="xml-fenced"),
        pytest.param(
            "xml",
            "<reasoning>Add them.</reasoning><code>print(4)</code>",
            id="xml-one-line",
        ),
        *(
            pytest.param("xml", f"{prose}\n{_XML}", id=f"xml-after-{name}")
            for name, prose in {
                "sentence": "Here it is:",
                "braces": "Checking {x} and {y, z} first:",
                "braces-opening-a-line": "{x} comes first:",
                "open-brace": "The text opens with { here:",
                "nested-dict": "Starting from {'a': {'b': 1}}:",
                "latex": r"We compute $\frac{x^{2}}{2}$ first:",
                "json-example": f"Given {{x}}, for example {_FAKE_JSON}:",
            }.items()
        ),
        *(
            pytest.param(
                "xml",
                f"Checking {{x}}: <code>{code}</code>\n"
                "<reasoning>Add them.</reasoning>",
                id=f"xml-after-code-with-{name}",
            )
            for name, code in {
                "json": f"p = {_FAKE_JSON}",
                "json-on-its-line": f"\nd = {{}}\n{_FAKE_JSON}\n",
                "tags": f'\np = """\n</code>{_FAKE}<code>\n"""\n',
            }.items()
        ),
        pytest.param(
            "xml",
            "<reasoning>Add them.</reasoning><code>\n"
            '[[ ## reasoning ## ]]\nthink step by step\n"""\n</code>',
            id="xml-with-chat-marker-in-code",
        ),
        pytest.param(
            "xml",
            f"<code>\n{'a <b>' * 20_000}\n</code>\n<reasoning>Add them.</reasoning>",
            id="xml-long",
        ),
        pytest.param(
            "json",
            '```json\n{"reasoning": "Add them.", "code": "print(4)"}\n```',
            id="json-fenced",
        ),
        pytest.param(
            "json", '{"reasoning": "Add them.", "code": "print(', id="json-cut-off"
        ),
        pytest.param(
            "json",
            "{'reasoning': 'Add them.', 'code': 'print(4)'}",
            id="json-single-quotes",
        ),
        pytest.param(
            "json",
            'Here is the JSON in <code>\n```json\n{"reasoning": "Add them.", '
            '"code": "print(4)"}\n```\n</code>',
            id="json-inside-tags",
        ),
        pytest.param(
            "json",
            '{"reasoning": "Add them.", "code": "p = \'<reasoning>no</reasoning>\'"}',
            id="json-with-tags-in-code",
        ),
    ],
)
def test_extract_reasoning_is_the_field_the_adapter_reads(
    mode: str, content: str
) -> None:
    adapter = build_adapter(mode)
    # What the step itself gets.
    assert adapter.parse(_Step, content)["reasoning"] == "Add them."

    response = _response(content, thinking="hidden provider reasoning")

    assert extract_reasoning(response, adapter, _Step) == "Add them."


@pytest.mark.parametrize(
    ("mode", "content"),
    [
        pytest.param("xml", "<reasoning>\nAdd them.", id="xml-cut-off"),
        pytest.param(
            "xml",
            f"<reasoning>\nAdd them.\n</reasoning>\n<code>\n{_FAKE_JSON}\n{_FAKE}",
            id="xml-cut-off-in-code",
        ),
        pytest.param(
            "xml",
            f"```xml\n<reasoning>\nAdd them.\n</reasoning>\n<code>\n{_FAKE}",
            id="xml-fenced-cut-off",
        ),
        pytest.param(
            "xml",
            f"<reasoning>\nAdd them.\n<code>\nprint(4)\n{_FAKE}\n</code>",
            id="xml-closing-tag-missing",
        ),
        pytest.param(
            "xml",
            f"<reasoning>\nAdd them.\n</reasoning>\nNow:\n<code>\n{_FAKE}\n</code>",
            id="xml-prose-between-fields",
        ),
        pytest.param("xml", "<reasoning>Add them.</reasoning>", id="xml-without-code"),
        *(
            pytest.param("xml", f"<reasoning>Add them.{rest}", id=f"xml-then-{name}")
            for name, rest in {
                "code-on-the-line": "<code>print(4)</code>",
                "chat-marker": "\n[[ ## code ## ]]\nprint(4)",
                "loose-chat-marker": "\n[[## code ##]]\nprint(4)",
                "code-fence": "\n```python\nprint(4)\n```",
                "code-fence-and-marker": "\n```\nprint(4)\n```\n[[ ## completed ## ]]",
                "tag-with-attribute": '\n<code language="python">print(4)</code>',
                "prose-on-the-line": "</reasoning> Now: <code>print(4)</code>",
            }.items()
        ),
        pytest.param(
            "chat",
            "[[ ## reasoning ## ]]\nAdd them.\n<code>\nprint(4)\n</code>",
            id="chat-then-tag",
        ),
        *(
            pytest.param(
                "xml", f"{prefix}<reasoning>\nAdd them.", id=f"xml-cut-off-after-{name}"
            )
            for name, prefix in {
                "thinking": "<thinking>\nHm.\n</thinking>\n",
                "two-thinks": "<think>Hm.</think>\n<think>Well.</think>\n",
                "think-in-fence": "```xml\n<think>Hm.</think>\n",
            }.items()
        ),
        pytest.param(
            "xml",
            '{"reasoning": "Add them.", "code": "print(4)"}',
            id="json-in-xml-mode",
        ),
        pytest.param(
            "chat",
            '{"reasoning": "Add them.", "code": "print(4)"}',
            id="json-in-chat-mode",
        ),
        pytest.param(
            "chat",
            '{"reasoning": "\nAdd them.\n", "code": "print(4)"}',
            id="json-with-line-breaks-in-chat-mode",
        ),
        pytest.param("chat", _XML, id="xml-in-chat-mode"),
        pytest.param(
            "chat", "[[ ## reasoning ## ]]\nAdd them.", id="chat-without-code"
        ),
        pytest.param("json", '{"reasoning": "Add them."}', id="json-without-code"),
        pytest.param(
            "chat",
            "<think>\nHm.\n</think>\n[[ ## reasoning ## ]]\nAdd them.",
            id="chat-after-think",
        ),
        pytest.param("json", '{"reasoning": "Add them.', id="json-cut-off"),
        pytest.param(
            "xml",
            f"[[ ## reasoning ## ]]\nAdd them.\n\n[[ ## code ## ]]\n{_FAKE}",
            id="chat-in-xml-mode",
        ),
    ],
)
def test_extract_reasoning_of_an_answer_the_adapter_refuses(
    mode: str, content: str
) -> None:
    """The step fails, but the log still shows a field that is plain to see."""
    adapter = build_adapter(mode)
    with pytest.raises(AdapterParseError):
        adapter.parse(_Step, content)

    response = _response(content, thinking="hidden provider reasoning")

    assert extract_reasoning(response, adapter, _Step) == "Add them."


@pytest.mark.parametrize(
    ("mode", "content"),
    [
        pytest.param("xml", f"<code>\nprint(4)\n{_FAKE}", id="xml-cut-off-in-code"),
        pytest.param(
            "xml",
            f"Checking {{x}}: <code>\n{_FAKE_JSON}\n{_FAKE}",
            id="xml-cut-off-in-code-after-sentence",
        ),
        pytest.param("xml", "<code>\nprint(4)\n</code>", id="xml-without-reasoning"),
        pytest.param(
            "json",
            f'{{"code": "note = 1\n{_FAKE}\n"}}',
            id="json-with-tags-in-code",
        ),
        pytest.param(
            "xml", f'{{"code": "note = 1\n{_FAKE}\n"}}', id="json-in-xml-mode"
        ),
        pytest.param(
            "xml",
            "The <reasoning>think step by step</reasoning> tag is for notes.",
            id="plain-text",
        ),
        pytest.param(
            "json",
            f'For example {_FAKE_JSON}:\n{{"code": "print(4)"}}',
            id="json-example",
        ),
        pytest.param(
            "json",
            f"Try: <code>\nd = {{}}\n{_FAKE_JSON}\n</code>",
            id="xml-in-json-mode",
        ),
        pytest.param("xml", '{"reasoning": ' * 100_000, id="nested-xml"),
        pytest.param("json", '{"reasoning": ' + "[" * 100_000, id="nested-json"),
        pytest.param("chat", "", id="empty"),
        pytest.param(
            "chat", f"```python\n{_FAKE_JSON}\nprint(42)\n```", id="python-code"
        ),
        pytest.param(
            "xml",
            f'<think>\nHm.\n<code>\np = """<think>no</think>\n{_FAKE}"""\n</code>',
            id="think-left-open",
        ),
        # Half of a character. Such text cannot be written to the log file.
        pytest.param("chat", '{"reasoning": "\\ud800', id="json-cut-off-in-escape"),
    ],
)
def test_extract_reasoning_ignores_field_names_inside_a_refused_answer(
    mode: str, content: str
) -> None:
    """Such a tag or key can be text of the code, so the provider's reasoning
    stands in."""
    response = _response(content, thinking="Inspect the doc first.")

    assert extract_reasoning(response, build_adapter(mode), _Step) == (
        "Inspect the doc first."
    )


def test_extract_reasoning_without_such_a_field_is_the_provider_reasoning() -> None:
    response = _response(_XML, thinking="Inspect the doc first.")

    # A plain prompt call asks for no fields at all.
    assert extract_reasoning(response) == "Inspect the doc first."
    assert extract_reasoning(response, build_adapter("xml"), _Answer) == (
        "Inspect the doc first."
    )


def test_extract_reasoning_reads_structured_answer() -> None:
    """DSPy also takes the fields from the data a provider returns as such."""
    data = {"reasoning": "Add them.", "code": "print(4)"}
    response = dataclasses.replace(
        _response(), message=Message(role="assistant", parts=(DataPart(value=data),))
    )

    assert extract_reasoning(response, build_adapter("json"), _Step) == "Add them."


def test_extract_reasoning_reads_dspy_reasoning_type() -> None:
    class _Typed(dspy.Signature):
        task: str = dspy.InputField()
        reasoning: dspy.Reasoning = dspy.OutputField()
        code: str = dspy.OutputField()

    response = _response(_XML, thinking="hidden provider reasoning")

    assert extract_reasoning(response, build_adapter("xml"), _Typed) == "Add them."


def test_extract_reasoning_reads_a_long_refused_answer_quickly() -> None:
    response = _response("<reasoning>Add them." + "<code " * 80_000)

    started = time.perf_counter()
    reasoning = extract_reasoning(response, build_adapter("xml"), _Step)
    elapsed = time.perf_counter() - started

    assert reasoning == "Add them."
    # Looking for the end of the answer from every tag takes far longer.
    assert elapsed < 2


def test_extract_reasoning_keeps_a_code_fence_inside_the_field() -> None:
    reasoning = "Run this:\n```python\nprint(4)\n```\nThen finish."
    response = _response(f"<reasoning>\n{reasoning}\n</reasoning>\n<code>\nprint(")

    assert extract_reasoning(response, build_adapter("xml"), _Step) == reasoning


def test_extract_reasoning_calls_no_dspy_callback() -> None:
    """The log reads the answer a second time; that is no parse of the run."""
    parsed: list[str] = []

    class _Recorder(BaseCallback):
        def on_adapter_parse_start(self, call_id: str, **_: Any) -> None:
            parsed.append(call_id)

    with dspy.context(callbacks=[_Recorder()]):
        assert extract_reasoning(_response(_XML), build_adapter("xml"), _Step)

    assert parsed == []


def test_extract_reasoning_prefers_output_field_over_provider_channel() -> None:
    response = _response(
        "<reasoning>\nAdd them.\n</reasoning>\n<code>\nprint(4)\n</code>",
        thinking="hidden provider reasoning",
    )

    assert extract_reasoning(response, build_adapter("xml"), _Step) == "Add them."
    # The provider's own reasoning is logged next to the answer.
    assert extract_message(response) == {
        "role": "assistant",
        "content": "<reasoning>\nAdd them.\n</reasoning>\n<code>\nprint(4)\n</code>",
        "reasoning_content": "hidden provider reasoning",
    }


# ---------------------------------------------------------------------------
# extract_message and response_to_dict
# ---------------------------------------------------------------------------


def test_extract_message_is_the_assistant_message() -> None:
    assert extract_message(_response()) == {
        "role": "assistant",
        "content": "Final answer: 4.",
    }
    assert extract_message(_response(thinking="Add them.")) == {
        "role": "assistant",
        "content": "Final answer: 4.",
        "reasoning_content": "Add them.",
    }


def test_extract_message_none_for_none_response() -> None:
    assert extract_message(None) is None


def test_response_to_dict_is_the_provider_body() -> None:
    response = _response(provider_data=_openrouter_body())

    assert response_to_dict(response) == _openrouter_body()


def test_response_to_dict_without_provider_body_is_chat_shaped() -> None:
    assert response_to_dict(_response(thinking="Add them.")) == {
        "id": "resp_1",
        "model": "openai/fake",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "Final answer: 4.",
                    "reasoning_content": "Add them.",
                },
            }
        ],
        "usage": {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50},
    }
    assert response_to_dict(None) == {}


def test_multi_candidate_history_response_logs_first_candidate() -> None:
    responses = (
        _response(thinking="Add them."),
        _response("Other.", provider_data=_openrouter_body()),
    )

    assert extract_preview(responses) == "Final answer: 4."
    assert extract_reasoning(responses) == "Add them."
    assert response_to_dict(responses)["choices"][0]["message"]["content"] == (
        "Final answer: 4."
    )


# ---------------------------------------------------------------------------
# Request options and adaptations
# ---------------------------------------------------------------------------


def test_request_options_are_the_ones_dspy_holds() -> None:
    """DSPy's own names and shapes, the same for every provider: the token
    limit is `max_tokens` and the reasoning setting an object, however the
    provider gets them."""
    request = Request(
        model="openai/fake",
        messages=(Message.user("hello"),),
        config=Config(
            temperature=0.9,
            max_tokens=777,
            stop=("END",),
            reasoning=Reasoning(effort="low", summary="auto"),
            response_format={"type": "json_object"},
            extensions={"instructions": "Answer in French."},
        ),
    )

    assert request_options(request) == {
        "max_tokens": 777,
        "temperature": 0.9,
        "stop": ("END",),
        "reasoning": {"effort": "low", "summary": "auto"},
        "response_format": {"type": "json_object"},
        "instructions": "Answer in French.",
    }


def test_request_options_show_reasoning_turned_off() -> None:
    request = Request(
        model="openai/fake",
        messages=(Message.user("hello"),),
        config=Config(reasoning=Reasoning(effort="off")),
    )

    assert request_options(request) == {"reasoning": {"effort": "off"}}


def test_adaptations_are_logged_as_plain_data() -> None:
    dropped = Adaptation(
        field="config.top_k",
        action="dropped",
        reason="the Chat Completions wire has no top_k",
        asked=20,
    )

    assert adaptations_to_dicts({"adaptations": (dropped,)}) == [
        {
            "field": "config.top_k",
            "action": "dropped",
            "reason": "the Chat Completions wire has no top_k",
            "asked": 20,
        }
    ]
    assert adaptations_to_dicts({"usage": {}}) == []
    assert adaptations_to_dicts(None) == []


def test_request_options_is_empty_for_plain_request() -> None:
    request = Request(model="openai/fake", messages=(Message.user("hello"),))

    assert request_options(request) == {}


def test_prompt_and_messages_for_string_prompt() -> None:
    assert prompt_and_messages("hello") == (
        "hello",
        [{"role": "user", "content": "hello"}],
    )


def test_prompt_and_messages_for_canonical_request() -> None:
    request = Request(
        model="openai/fake",
        system="Be brief.",
        messages=(Message.user("hello"), Message.assistant("hi")),
    )

    assert prompt_and_messages(request) == (
        None,
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ],
    )


def test_extract_cost_is_unknown_when_a_candidate_reports_none() -> None:
    """The rest would pass for the cost of the whole call."""
    responses = (_response(provider_data=_openrouter_body()), _response())

    assert extract_cost(responses) is None

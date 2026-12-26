"""Regression tests for the compact LM response extraction API.

These tests pin the observable telemetry-log contract: given a canonical DSPy
response, each of the public `extract_*` helpers produces a stable value.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from dspy.lm15 import (
    Adaptation,
    Config,
    Message,
    Reasoning,
    Request,
    Response,
    TextPart,
    ThinkingPart,
    Usage,
)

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


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(
            "[[ ## reasoning ## ]]\nAdd them.\n\n[[ ## code ## ]]\nprint(4)\n\n"
            "[[ ## completed ## ]]",
            id="chat",
        ),
        pytest.param(
            "<reasoning>\nAdd them.\n</reasoning>\n<code>\nprint(4)\n</code>",
            id="xml",
        ),
        pytest.param('{"reasoning": "Add them.", "code": "print(4)"}', id="json"),
        pytest.param(
            "<think>\nHm.\n</think>\n<reasoning>\nAdd them.\n</reasoning>\n"
            "<code>\nprint(4)\n</code>",
            id="xml-after-think-block",
        ),
        pytest.param(
            "```xml\n<reasoning>\nAdd them.\n</reasoning>\n<code>\nprint(4)\n"
            "</code>\n```",
            id="xml-fenced",
        ),
        pytest.param(
            "<reasoning>Add them.</reasoning><code>print(4)</code>", id="xml-one-line"
        ),
        pytest.param("<reasoning>\nAdd them.", id="xml-cut-off"),
        pytest.param(
            "<code>\nsizes = {1: 2}\n</code>\n<reasoning>\nAdd them.\n</reasoning>",
            id="xml-after-code-with-braces",
        ),
        pytest.param(
            "<code>print(4)</code><reasoning>Add them.</reasoning>",
            id="xml-one-line-after-code",
        ),
        pytest.param(
            '```json\n{"reasoning": "Add them.", "code": "print(4)"}\n```',
            id="json-fenced",
        ),
        pytest.param('{"reasoning": "Add them.", "code": "print(', id="json-cut-off"),
        pytest.param(
            '{"reasoning": "Add them.", "code": "print(4)",}', id="json-trailing-comma"
        ),
        pytest.param(
            'Here it is:\n{"reasoning": "Add them.", "code": "print(4)"}\nDone.',
            id="json-in-prose",
        ),
        pytest.param(
            '{"reasoning": "Add them.", "code": "p = \'<reasoning>no</reasoning>\'"}',
            id="json-with-tags-in-code",
        ),
        *(
            pytest.param(
                f"{prose}\n<reasoning>\nAdd them.\n</reasoning>\n"
                "<code>\nprint({1: 4})\n</code>",
                id=f"xml-after-{name}",
            )
            for name, prose in {
                "braces": "Checking {x} and {y, z} first:",
                "template-braces": "Filling in {{x}} first:",
                "python-dict": "Starting from {'a': 1}:",
                "json-object": 'Starting from {"a": {"b": "<reasoning>"}}:',
                "empty-braces": "Starting from {}:",
                "nested-dict": "Starting from {'a': {'b': 1}}:",
                "python-values": 'Starting from {"a": None}:',
                "set": 'Checking {"x", "y"} first:',
                "latex": r"We compute $\frac{x^{2}}{2}$ first:",
                "dict-over-lines": "Starting from {\n  'a': 1\n}:",
                "object-with-the-key": 'With {"reasoning": {"effort": "low"}} set:',
                "text-in-dict": "Starting from {'name': 'Bob', 'note': 'a } b'}:",
                "nested-key": """With {'n': 1, 'x': {"reasoning": "no"}} set:""",
                "nested-key-in-json": 'With {"x": {"reasoning": "no"}} set:',
                "tag-in-a-sentence": "The type is List<T>\nhere:",
                "code-in-a-sentence": "Try this: <code>\nd = {}\n"
                '{"reasoning": "no"}\n<reasoning>\nno\n</reasoning>\n</code>',
            }.items()
        ),
        pytest.param(
            'Checking {x} first:\n{"reasoning": "Add them.", "code": "print(4)"}',
            id="json-after-braces",
        ),
        pytest.param(
            "Here it is: <reasoning>\nAdd them.\n</reasoning>\n"
            "<code>\nprint(4)\n</code>",
            id="xml-in-a-sentence",
        ),
        pytest.param(
            "Checking {x} first:\n<reasoning>Add them.</reasoning>",
            id="xml-one-line-after-braces",
        ),
        pytest.param(
            "Try this: <code>\nprint(4)\n</code><reasoning>Add them.</reasoning>",
            id="xml-one-line-after-code-in-a-sentence",
        ),
        pytest.param(
            'Here it is: {"reasoning": "Add them.", "code": "print(4)"}',
            id="json-in-a-sentence",
        ),
        pytest.param(
            'Here it is: {"reasoning": "Add them.", "code": "print(',
            id="json-in-a-sentence-cut-off",
        ),
    ],
)
def test_extract_reasoning_reads_output_field_of_every_adapter(content: str) -> None:
    response = _response(content)

    assert extract_reasoning(response) == "Add them."


def test_extract_reasoning_keeps_closing_tag_the_field_mentions() -> None:
    content = (
        "<reasoning>\nI will wrap notes in <reasoning>...</reasoning> tags.\n"
        "Then finish.\n</reasoning>\n<code>\nprint(4)\n</code>"
    )
    response = _response(content)

    assert extract_reasoning(response) == (
        "I will wrap notes in <reasoning>...</reasoning> tags.\nThen finish."
    )


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(
            "<code>\nprompt = '<reasoning>think step by step</reasoning>' + doc\n"
            "print(llm_query(prompt))\n</code>",
            id="xml",
        ),
        pytest.param(
            '<code>\nnote = """\n<reasoning>\nthink step by step\n</reasoning>\n"""\n'
            "</code>",
            id="xml-tag-opening-a-line",
        ),
        pytest.param(
            '{"code": "prompt = \'<reasoning>think step by step</reasoning>\' + doc"}',
            id="json",
        ),
        *(
            pytest.param(
                f"{start}\n<reasoning>\nthink step by step\n</reasoning>\n{end}",
                id=f"json-tag-opening-a-line-{name}",
            )
            for name, start, end in (
                ("plain", '{"code": "note = 1', '"}'),
                ("after-braces", 'Checking {x} first:\n{"code": "note = 1', '"}'),
                ("after-closing-brace", '{"code": "print(\'}\')', '"}'),
                ("after-braces-in-code", '{"code": "d = {}', '"}'),
                ("unquoted-key", "{code: \"print('}')", '"}'),
                ("single-quotes", "{'code': 'note = 1", "'}"),
                ("single-quotes-brace", "{'code': 'print(\\'}\\')", "'}"),
                ("uneven-braces", "{{code: 1}", "}"),
                ("unescaped-quote", '{"code": "s = "}"', '"}'),
                ("after-complete-object", '{"code": "print(4)"}\n\nNote:', ""),
                ("in-a-sentence", 'Here it is: {"code": "note = 1', '"}'),
                (
                    "in-a-sentence-single-quotes",
                    "Here it is: {'code': 'print(\\'}\\')",
                    "'}",
                ),
                ("in-a-sentence-number-first", 'So: {"n": 1, "code": "a = 1', '"}'),
                ("in-a-sentence-python", "So: {'ok': False, 'code': 'a = {}", "'}"),
                ("in-a-sentence-list", 'So: [{"n": 1, "code": "a = 1', '"}]'),
                ("in-a-sentence-spaced-key", 'So: {"the code": "a = 1', '"}'),
                ("in-a-sentence-uneven", "So: {{code: 1}", "}"),
                ("in-a-sentence-lone-brace", "So: { code", ""),
                ("on-the-fence-line", '```json {"n": 1, "code": "a = 1', '"}\n```'),
                ("in-a-sentence-unquoted-key", "Here it is: {code: \"print('}')", '"}'),
            )
        ),
        pytest.param(
            '{"code": "print(4)"}\n{"reasoning": "think step by step"}',
            id="json-second-object",
        ),
        *(
            pytest.param(
                f"{start} <reasoning>think step by step</reasoning> is a tag.",
                id=f"plain-text-after-{name}",
            )
            for name, start in {
                "json": 'Given {"a": 1}',
                "braces": "Given {x}",
                "angle-bracket": "Since a <",
                "angle-bracket-alone": "<",
                "json-and-angle-bracket": 'Given {"a": 1} <',
            }.items()
        ),
        pytest.param(
            "[[ ## code ## ]]\nprint('[[ ## reasoning ## ]] think step by step')\n\n"
            "[[ ## completed ## ]]",
            id="chat",
        ),
        pytest.param(
            "The <reasoning>think step by step</reasoning> tag is for notes.",
            id="plain-text",
        ),
        pytest.param(
            "The tag is <reasoning>think step by step</reasoning>",
            id="plain-text-ending-in-a-tag",
        ),
    ],
)
def test_extract_reasoning_ignores_field_names_inside_the_answer(content: str) -> None:
    """An answer without a `reasoning` field of its own: tags or markers of
    that name inside its code are data, and the provider's reasoning stands
    in."""
    response = _response(content, thinking="Inspect the doc first.")

    assert extract_reasoning(response) == "Inspect the doc first."


@pytest.mark.parametrize("text", ["{[1]: 2}", "[" * 5000, "(" * 5000])
def test_extract_reasoning_takes_any_field_text(text: str) -> None:
    """The text of a field is tried as a Python literal. Text that fails in
    an unusual way is still just text."""
    content = f"[[ ## reasoning ## ]]\n{text}\n\n[[ ## code ## ]]\nprint(4)"
    response = _response(content)

    assert extract_reasoning(response) == text


@pytest.mark.parametrize(
    "text", ['{"reasoning": ' * 100_000, '{"reasoning": ' + "[" * 100_000]
)
def test_extract_reasoning_survives_deeply_nested_json(text: str) -> None:
    """Python's JSON parser gives up on such an answer with a RecursionError."""
    assert extract_reasoning(_response(text)) is None
    assert extract_reasoning(_response(f"Given {text}")) is None


@pytest.mark.parametrize("value", ["[" * 100_000, "1" * 5_000])
def test_extract_reasoning_reads_field_before_a_value_python_refuses(
    value: str,
) -> None:
    """Nesting this deep is a RecursionError, a number this long a plain
    ValueError."""
    response = _response(f'{{"reasoning": "Add them.", "code": {value}}}')

    assert extract_reasoning(response) == "Add them."


@pytest.mark.parametrize(
    ("prose", "expected"),
    [
        pytest.param("{x} " * 50_000, "Add them.", id="names"),
        pytest.param('{"a": 1} ' * 50_000, "Add them.", id="objects"),
        pytest.param("{'a': None} " * 50_000, "Add them.", id="dicts"),
        pytest.param('{"a": None} ' * 50_000, "Add them.", id="broken-objects"),
        pytest.param("{" * 50_000 + "}" * 50_000, "Add them.", id="nested"),
        pytest.param("< " * 100_000, "Add them.", id="angle-brackets"),
        pytest.param("a <b>\n" * 50_000, "Add them.", id="tags"),
        # Left open, a brace could hold a broken JSON answer.
        pytest.param("{" * 200_000, None, id="open-braces"),
        pytest.param('{"reasoning": ' * 20_000, None, id="open-objects"),
        pytest.param(('{"a": ' * 500 + "\n y ") * 200, None, id="open-on-many-lines"),
    ],
)
def test_extract_reasoning_reads_long_runs_of_brackets_quickly(
    prose: str, expected: str | None
) -> None:
    content = f"Given {prose}\n<reasoning>\nAdd them.\n</reasoning>"
    response = _response(content)

    started = time.perf_counter()
    reasoning = extract_reasoning(response)
    elapsed = time.perf_counter() - started

    assert reasoning == expected
    # Reading the run again from every bracket would take much longer.
    assert elapsed < 2


def test_extract_reasoning_prefers_output_field_over_provider_channel() -> None:
    response = _response(
        "<reasoning>\nAdd them.\n</reasoning>\n<code>\nprint(4)\n</code>",
        thinking="hidden provider reasoning",
    )

    assert extract_reasoning(response) == "Add them."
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

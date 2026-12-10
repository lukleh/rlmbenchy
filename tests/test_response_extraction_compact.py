"""Regression tests for the compact LM response extraction API.

These tests pin the observable telemetry-log contract: given a realistic
response payload, each of the six public `extract_*` helpers produces a
stable value. If provider adapters inside `_response_extraction.py` are
reshuffled, these assertions must continue to hold.
"""

from __future__ import annotations

from typing import Any

import pytest
from dspy.lm15 import (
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


def _openai_chat_response() -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Final answer: 4.",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 42,
            "completion_tokens": 8,
            "total_tokens": 50,
        },
        "cost": 0.00123,
    }


def _chatgpt_responses_payload() -> dict[str, Any]:
    return {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Here is the answer."}],
            }
        ],
        "reasoning": {
            "summary": [{"type": "summary_text", "text": "I verified via SUBMIT."}]
        },
        "usage": {
            "input_tokens": 17,
            "output_tokens": 9,
            "total_tokens": 26,
        },
    }


def _history_entry_with_usage() -> dict[str, Any]:
    return {
        "response": None,
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
    }


# ---------------------------------------------------------------------------
# extract_usage
# ---------------------------------------------------------------------------


def test_extract_usage_reads_openai_style_response_first() -> None:
    usage = extract_usage(_openai_chat_response(), history_entry=None)
    assert usage == {
        "prompt_tokens": 42,
        "generated_tokens": 8,
        "total_tokens": 50,
    }


def test_extract_usage_reads_chatgpt_responses_aliases() -> None:
    usage = extract_usage(_chatgpt_responses_payload(), history_entry=None)
    assert usage == {
        "prompt_tokens": 17,
        "generated_tokens": 9,
        "total_tokens": 26,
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
    usage = extract_usage(_openai_chat_response(), _history_entry_with_usage())
    assert usage == {
        "prompt_tokens": 5,
        "generated_tokens": 7,
        "total_tokens": 12,
    }


def test_extract_usage_is_empty_for_cache_hit() -> None:
    # DSPy records a call it answered from its cache with empty usage.
    usage = extract_usage(_openai_chat_response(), {"usage": {}})
    assert usage == {
        "prompt_tokens": None,
        "generated_tokens": None,
        "total_tokens": None,
    }


def test_extract_usage_fills_withheld_counts_from_provider_body() -> None:
    """DSPy's record of a call lacks a count the provider's numbers
    contradict. The provider's own body still has it."""
    response = _canonical_response(
        {"usage": {"prompt_tokens": 24, "completion_tokens": 94, "total_tokens": 118}}
    )
    withheld = {"usage": {"prompt_tokens": 24, "total_tokens": 118}}

    assert extract_usage(response, withheld) == {
        "prompt_tokens": 24,
        "generated_tokens": 94,
        "total_tokens": 118,
    }


def test_extract_usage_keeps_dspy_counts_over_provider_body() -> None:
    response = _canonical_response(
        {"usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}
    )

    assert extract_usage(response, _history_entry_with_usage()) == extract_usage(
        None, _history_entry_with_usage()
    )


def test_extract_usage_of_cache_hit_ignores_provider_body() -> None:
    response = _canonical_response(
        {"usage": {"prompt_tokens": 24, "completion_tokens": 94, "total_tokens": 118}}
    )

    assert extract_usage(response, {"usage": {}}) == {
        "prompt_tokens": None,
        "generated_tokens": None,
        "total_tokens": None,
    }


def test_extract_usage_returns_empty_when_nothing_present() -> None:
    assert extract_usage(None, None) == {
        "prompt_tokens": None,
        "generated_tokens": None,
        "total_tokens": None,
    }


# ---------------------------------------------------------------------------
# extract_cost
# ---------------------------------------------------------------------------


def test_extract_cost_reads_top_level_cost_field() -> None:
    assert extract_cost(_openai_chat_response()) == 0.00123


def test_extract_cost_reads_hidden_params() -> None:
    response = {"_hidden_params": {"response_cost": 0.0007}}
    assert extract_cost(response) == 0.0007


def test_extract_cost_returns_none_when_absent() -> None:
    assert extract_cost({"choices": []}) is None


def test_extract_cost_none_for_none_response() -> None:
    assert extract_cost(None) is None


def test_extract_cost_none_for_cache_hit() -> None:
    # The cached response still carries the cost of the original call.
    assert extract_cost(_openai_chat_response(), {"usage": {}}) is None


def test_extract_cost_sums_every_candidate() -> None:
    responses = (
        _openai_chat_response(),
        {"choices": []},
        _openai_chat_response(),
    )

    assert extract_cost(responses) == pytest.approx(0.00246)
    assert extract_cost(({"choices": []},)) is None


# ---------------------------------------------------------------------------
# extract_finish_reason
# ---------------------------------------------------------------------------


def test_extract_finish_reason_from_choices() -> None:
    assert extract_finish_reason(_openai_chat_response()) == "stop"


def test_extract_finish_reason_from_status() -> None:
    assert extract_finish_reason(_chatgpt_responses_payload()) == "completed"


def test_extract_finish_reason_none_for_none_response() -> None:
    assert extract_finish_reason(None) is None


# ---------------------------------------------------------------------------
# extract_preview
# ---------------------------------------------------------------------------


def test_extract_preview_from_openai_choices() -> None:
    assert extract_preview(_openai_chat_response()) == "Final answer: 4."


def test_extract_preview_from_chatgpt_responses_output() -> None:
    assert extract_preview(_chatgpt_responses_payload()) == "Here is the answer."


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


# ---------------------------------------------------------------------------
# extract_reasoning
# ---------------------------------------------------------------------------


def test_extract_reasoning_from_chatgpt_responses_summary() -> None:
    assert extract_reasoning(_chatgpt_responses_payload()) == "I verified via SUBMIT."


def test_extract_reasoning_prefers_written_field_over_responses_summary() -> None:
    """The ChatGPT transport keeps the `reasoning` field in the prompt, so
    what the model wrote there is the reasoning of the step. A summary the
    profile asked for comes with it."""
    payload = _chatgpt_responses_payload()
    payload["output"][0]["content"][0]["text"] = (
        "[[ ## reasoning ## ]]\nInspect first.\n\n[[ ## code ## ]]\nprint(4)\n\n"
        "[[ ## completed ## ]]"
    )

    assert extract_reasoning(payload) == "Inspect first."
    message = extract_message(payload)
    assert message is not None
    assert message["reasoning_content"] == "Inspect first."


def test_extract_reasoning_none_when_absent() -> None:
    assert extract_reasoning(_openai_chat_response()) is None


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
    ],
)
def test_extract_reasoning_reads_output_field_of_every_adapter(content: str) -> None:
    response = {"choices": [{"message": {"role": "assistant", "content": content}}]}

    assert extract_reasoning(response) == "Add them."


def test_extract_reasoning_keeps_closing_tag_the_field_mentions() -> None:
    content = (
        "<reasoning>\nI will wrap notes in <reasoning>...</reasoning> tags.\n"
        "Then finish.\n</reasoning>\n<code>\nprint(4)\n</code>"
    )
    response = {"choices": [{"message": {"role": "assistant", "content": content}}]}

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
        pytest.param(
            "[[ ## code ## ]]\nprint('[[ ## reasoning ## ]] think step by step')\n\n"
            "[[ ## completed ## ]]",
            id="chat",
        ),
        pytest.param(
            "The <reasoning>think step by step</reasoning> tag is for notes.",
            id="plain-text",
        ),
    ],
)
def test_extract_reasoning_ignores_field_names_inside_the_answer(content: str) -> None:
    """A model that reasons natively is asked for no `reasoning` field. Tags
    or markers of that name inside its code are data, and the reasoning of the
    step is the provider's."""
    message = {
        "role": "assistant",
        "content": content,
        "reasoning_content": "Inspect the doc first.",
    }

    assert extract_reasoning({"choices": [{"message": message}]}) == (
        "Inspect the doc first."
    )


@pytest.mark.parametrize("text", ["{[1]: 2}", "[" * 5000, "(" * 5000])
def test_extract_reasoning_takes_any_field_text(text: str) -> None:
    """The text of a field is tried as a Python literal. Text that fails in
    an unusual way is still just text."""
    content = f"[[ ## reasoning ## ]]\n{text}\n\n[[ ## code ## ]]\nprint(4)"
    response = {"choices": [{"message": {"role": "assistant", "content": content}}]}

    assert extract_reasoning(response) == text


@pytest.mark.parametrize(
    "text", ['{"reasoning": ' * 100_000, '{"reasoning": ' + "[" * 100_000]
)
def test_extract_reasoning_survives_deeply_nested_json(text: str) -> None:
    """Python's JSON parser gives up on such an answer with a RecursionError."""
    response = {"choices": [{"message": {"role": "assistant", "content": text}}]}

    assert extract_reasoning(response) is None


def test_extract_reasoning_prefers_output_field_over_provider_channel() -> None:
    message = {
        "role": "assistant",
        "content": "<reasoning>\nAdd them.\n</reasoning>\n<code>\nprint(4)\n</code>",
        "reasoning_content": "hidden provider reasoning",
    }

    assert extract_reasoning({"choices": [{"message": message}]}) == "Add them."


# ---------------------------------------------------------------------------
# extract_message
# ---------------------------------------------------------------------------


def test_extract_message_returns_openai_message_dict() -> None:
    message = extract_message(_openai_chat_response())
    assert message == {"role": "assistant", "content": "Final answer: 4."}


def test_extract_message_includes_reasoning_for_chatgpt_responses() -> None:
    message = extract_message(_chatgpt_responses_payload())
    assert message is not None
    assert message["role"] == "assistant"
    assert message["content"] == "Here is the answer."
    assert message.get("reasoning_content") == "I verified via SUBMIT."


def test_extract_message_none_when_no_choices() -> None:
    assert extract_message({"choices": []}) is None


def test_extract_message_none_for_none_response() -> None:
    assert extract_message(None) is None


# ---------------------------------------------------------------------------
# Canonical DSPy requests and responses
# ---------------------------------------------------------------------------


def _canonical_response(provider_data: Any = None) -> Response:
    return Response(
        id="resp_1",
        model="openai/fake",
        message=Message(
            role="assistant",
            parts=(ThinkingPart(text="Add them."), TextPart(text="Final answer: 4.")),
        ),
        finish_reason="stop",
        usage=Usage(input_tokens=42, output_tokens=8),
        provider_data=provider_data,
    )


def test_canonical_response_without_provider_body_is_fully_extractable() -> None:
    response = _canonical_response()

    assert extract_usage(response, None) == {
        "prompt_tokens": 42,
        "generated_tokens": 8,
        "total_tokens": 50,
    }
    assert extract_finish_reason(response) == "stop"
    assert extract_preview(response) == "Final answer: 4."
    assert extract_reasoning(response) == "Add them."
    assert extract_message(response) == {
        "role": "assistant",
        "content": "Final answer: 4.",
        "reasoning_content": "Add them.",
    }
    assert extract_cost(response) is None


def test_canonical_response_prefers_provider_body() -> None:
    response = _canonical_response(_openai_chat_response())

    assert response_to_dict(response) == _openai_chat_response()
    assert extract_cost(response) == 0.00123
    assert extract_reasoning(response) is None


def test_multi_candidate_history_response_logs_first_candidate() -> None:
    responses = (_canonical_response(), _canonical_response(_openai_chat_response()))

    assert extract_preview(responses) == "Final answer: 4."
    assert extract_reasoning(responses) == "Add them."


def test_extract_preview_is_empty_for_response_without_text() -> None:
    response = Response(
        id="resp_1",
        model="openai/fake",
        message=Message(role="assistant", parts=(ThinkingPart(text="Add them."),)),
        finish_reason="length",
        usage=Usage(input_tokens=42, output_tokens=8),
    )

    # A request call hands the response itself to the end callback.
    assert extract_preview(response, response) == ""


def test_request_options_renders_generation_options_of_request() -> None:
    request = Request(
        model="openai/fake",
        messages=(Message.user("hello"),),
        config=Config(
            temperature=0.9,
            max_tokens=777,
            stop=("END",),
            reasoning=Reasoning(effort="low"),
            response_format={"type": "json_object"},
            extensions={"extra_body": {"reasoning": {"enabled": True}}},
        ),
    )

    assert request_options(request) == {
        "max_tokens": 777,
        "temperature": 0.9,
        "stop": ("END",),
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
        "extra_body": {"reasoning": {"enabled": True}},
    }


@pytest.mark.parametrize(
    ("reasoning", "model_type", "sent"),
    [
        (Reasoning(effort="high"), "chat", {"reasoning_effort": "high"}),
        # A chat request has no field for the summary.
        (
            Reasoning(effort="low", summary="auto"),
            "chat",
            {"reasoning_effort": "low"},
        ),
        (Reasoning(effort="off"), "chat", {"reasoning_effort": "none"}),
        (Reasoning(effort="high"), "responses", {"reasoning": {"effort": "high"}}),
        (
            Reasoning(effort="low", summary="detailed"),
            "responses",
            {"reasoning": {"effort": "low", "summary": "detailed"}},
        ),
        (Reasoning(effort="off"), "responses", {"reasoning": {"effort": "none"}}),
    ],
)
def test_request_options_spell_reasoning_as_the_request_sends_it(
    reasoning: Reasoning, model_type: str, sent: dict[str, Any]
) -> None:
    request = Request(
        model="openai/fake",
        messages=(Message.user("hello"),),
        config=Config(reasoning=reasoning),
    )

    assert request_options(request, model_type) == sent


_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    ("model_type", "sent"),
    [
        (
            "chat",
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "Answer",
                        "schema": _ANSWER_SCHEMA,
                        "strict": True,
                    },
                }
            },
        ),
        (
            "responses",
            {
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "Answer",
                        "schema": _ANSWER_SCHEMA,
                        "strict": True,
                    }
                }
            },
        ),
    ],
)
def test_request_options_spell_response_format_as_the_request_sends_it(
    model_type: str, sent: dict[str, Any]
) -> None:
    request = Request(
        model="openai/fake",
        messages=(Message.user("hello"),),
        config=Config(
            response_format={
                "type": "json_schema",
                "name": "Answer",
                "schema": _ANSWER_SCHEMA,
                "strict": True,
            }
        ),
    )

    assert request_options(request, model_type) == sent


def test_request_options_keep_options_dspy_cannot_spell() -> None:
    """DSPy spells out chat, text, and Responses requests. For an LM of any
    other model type the log keeps the options as DSPy holds them."""
    request = Request(
        model="openai/fake",
        messages=(Message.user("hello"),),
        config=Config(
            reasoning=Reasoning(effort="low"),
            response_format={"type": "json_object"},
        ),
    )

    assert request_options(request, "embedding") == {
        "reasoning": {"effort": "low"},
        "response_format": {"type": "json_object"},
    }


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

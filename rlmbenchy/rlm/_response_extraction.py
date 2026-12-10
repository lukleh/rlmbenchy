"""Private helpers for extracting structured data from LLM responses.

These utilities normalise heterogeneous provider response formats (OpenAI,
ChatGPT Responses API, LiteLLM, etc.) into consistent dicts consumed by
:class:`LMLoggingCallback`.  Nothing here is part of the public API.

DSPy hands callbacks and history its canonical ``dspy.lm15`` request and
response objects. A canonical response keeps the provider's own body in
``provider_data``; that body is what the provider-shape readers below work on.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
from typing import Any

from dspy.clients.lm15_boundary import request_kwargs as request_to_sdk_kwargs
from dspy.lm15 import Request, Response, TextPart, ThinkingPart

from rlmbenchy.chatgpt_auth import (
    extract_reasoning_text_from_responses_payload,
    extract_text_from_responses_payload,
)

# As in DSPy's chat adapter, a field marker opens its line.
_DSPY_OUTPUT_FIELD_RE = re.compile(
    r"^[ \t]*\[\[\s*##\s*([A-Za-z0-9_]+)\s*##\s*\]\]", re.MULTILINE
)

# ---------------------------------------------------------------------------
# Low-level serialisation
# ---------------------------------------------------------------------------


def _canonical_response_to_dict(response: Response) -> dict[str, Any]:
    """Chat-completion-shaped view of a canonical response without a provider body."""

    parts = response.message.parts
    message: dict[str, Any] = {
        "role": response.message.role,
        "content": "".join(part.text for part in parts if isinstance(part, TextPart)),
    }
    thinking = "".join(part.text for part in parts if isinstance(part, ThinkingPart))
    if thinking:
        message["reasoning_content"] = thinking
    usage = response.usage
    return {
        "id": response.id,
        "model": response.model,
        "choices": [
            {
                "index": 0,
                "finish_reason": response.finish_reason,
                "message": message,
            }
        ],
        "usage": {
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        },
    }


def response_to_dict(response: Any, *, _max_depth: int = 32) -> dict[str, Any]:
    if isinstance(response, (list, tuple)) and response:
        # DSPy records every candidate of an `n > 1` call; log the first one.
        response = response[0]
    if isinstance(response, Response):
        provider_data = response.provider_data
        response = (
            provider_data
            if isinstance(provider_data, dict) and provider_data
            else _canonical_response_to_dict(response)
        )

    def _jsonish(value: Any, depth: int = 0) -> Any:
        if depth > _max_depth:
            return {}
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(key): _jsonish(item, depth + 1) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_jsonish(item, depth + 1) for item in value]
        for method_name in ("model_dump", "to_dict", "dict"):
            method = getattr(value, method_name, None)
            if not callable(method):
                continue
            try:
                dumped = method()
            except TypeError:
                continue
            if isinstance(dumped, dict):
                return _jsonish(dumped, depth + 1)
        try:
            attrs = vars(value)
        except TypeError:
            return {}
        return {
            key_str: _jsonish(item, depth + 1)
            for key in attrs
            if not (key_str := str(key)).startswith("_")
            and not callable(item := attrs[key])
        }

    payload = _jsonish(response)
    if isinstance(payload, dict):
        return payload
    return {}


def mapping_to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return response_to_dict(value)


def response_attr_to_dict(response: Any, attr_name: str) -> dict[str, Any]:
    if response is None:
        return {}
    try:
        value = getattr(response, attr_name, None)
    except Exception:
        return {}
    return mapping_to_dict(value)


# ---------------------------------------------------------------------------
# Primitive readers
# ---------------------------------------------------------------------------


def _coerce_number(value: Any, cast: Any) -> Any:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return cast(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return cast(stripped)
        except ValueError:
            return None
    return None


def read_object_float(response: Any, attrs: tuple[str, ...]) -> float | None:
    if response is None:
        return None
    for attr in attrs:
        try:
            value = getattr(response, attr, None)
        except Exception:
            continue
        coerced = _coerce_number(value, float)
        if coerced is not None:
            return coerced
    return None


def read_int(d: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        coerced = _coerce_number(d.get(key), int)
        if coerced is not None:
            return coerced
    return None


def read_float(d: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        coerced = _coerce_number(d.get(key), float)
        if coerced is not None:
            return coerced
    return None


def safe_optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(float(stripped))
        except ValueError:
            return None
    return None


def coerce_count(value: Any) -> int:
    coerced = safe_optional_int(value)
    return 0 if coerced is None else coerced


# ---------------------------------------------------------------------------
# Response content extraction
# ---------------------------------------------------------------------------


def extract_lm_response_preview(
    response: Any, *, _precomputed_dict: dict[str, Any] | None = None
) -> str:
    response_dict = (
        _precomputed_dict
        if _precomputed_dict is not None
        else response_to_dict(response)
    )
    response_text = extract_text_from_responses_payload(response_dict)
    if response_text:
        return response_text

    choices = response_dict.get("choices", [])
    if not isinstance(choices, list) or not choices:
        return ""

    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message", {})
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return str(content or "")


def extract_lm_response_message(response: Any) -> dict[str, Any] | None:
    response_dict = response_to_dict(response)
    response_text = extract_text_from_responses_payload(response_dict)
    if response_text:
        message: dict[str, Any] = {
            "role": "assistant",
            "content": response_text,
        }
        # The field the model was asked to write is the reasoning of the
        # step; the provider's summary stands in where there is no field.
        reasoning = extract_dspy_output_field_text(response_text, "reasoning")
        if not reasoning:
            reasoning = extract_reasoning_text_from_responses_payload(response_dict)
        if reasoning:
            message["reasoning_content"] = reasoning
        return message

    choices = response_dict.get("choices", [])
    if not isinstance(choices, list) or not choices:
        return None

    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message", {})
    if not isinstance(message, dict) or not message:
        return None
    return message


def extract_lm_reasoning_text(response: Any) -> str | None:
    response_dict = response_to_dict(response)
    # The field the model was asked to write is the reasoning of the step. The
    # provider's own reasoning stands in where the answer has no such field.
    response_text = extract_lm_response_preview(
        response, _precomputed_dict=response_dict
    )
    structured_reasoning = extract_dspy_output_field_text(response_text, "reasoning")
    if structured_reasoning:
        return structured_reasoning

    responses_reasoning = extract_reasoning_text_from_responses_payload(response_dict)
    if responses_reasoning:
        return responses_reasoning

    message = extract_lm_response_message(response)
    if isinstance(message, dict):
        for key in ("reasoning_content", "reasoning", "reasoning_text"):
            value = message.get(key)
            if isinstance(value, str) and value.strip():
                return value

    for key in ("reasoning_content", "reasoning", "reasoning_text"):
        value = response_dict.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


_XML_OPENING_TAG_RE = re.compile(r"<([A-Za-z_][A-Za-z0-9_]*)\s*>")
# What follows the closing tag of a field: another field, a closing code fence,
# or the end of the answer.
_XML_FIELD_END_RE = re.compile(r"\s*(?:<[A-Za-z_]|```|\Z)")


def _json_field_text(text: str, start: int, field_name: str) -> str | None:
    """A string field of the JSON object that begins at ``start``."""

    try:
        parsed, _ = json.JSONDecoder().raw_decode(text, start)
    except (ValueError, RecursionError):
        # DSPy's JSON adapter repairs an answer that was cut off or is not
        # quite JSON. Its leading field is still readable in that case.
        leading = re.compile(
            rf'\{{\s*"{re.escape(field_name)}"\s*:\s*("(?:[^"\\]|\\.)*")', re.DOTALL
        ).match(text, start)
        if leading is None:
            return None
        try:
            parsed = {field_name: json.loads(leading.group(1), strict=False)}
        except ValueError:
            return None
    value = parsed.get(field_name) if isinstance(parsed, dict) else None
    if isinstance(value, str):
        return value.strip() or None
    return None


def _xml_field_value(text: str, start: int, name: str) -> tuple[str, int]:
    """The value of the field whose opening tag ends at ``start``, and the
    position after its closing tag.

    As in DSPy's XML adapter, a closing tag ends the field only where another
    field or the end of the answer follows. One followed by more text belongs
    to the value.
    """

    closing_tag = re.compile(rf"</{re.escape(name)}\s*>")
    for closing in closing_tag.finditer(text, start):
        if _XML_FIELD_END_RE.match(text, closing.end()):
            return text[start : closing.start()], closing.end()
    return text[start:], len(text)


def _xml_or_json_output_field_text(raw: str, field_name: str) -> str | None:
    """Read an output field the XML or JSON adapter asked the model to write.

    Only a field of the answer itself counts. The same tag or key inside
    another field, such as the code of a step, is the model's data, and so is
    a tag in the middle of a sentence.
    """

    # Everything before `pos` is read: fields that are not the one asked for,
    # and angle brackets that open no field.
    pos = 0
    brace = raw.find("{")
    while True:
        angle = raw.find("<", pos)
        if 0 <= brace < pos:
            brace = raw.find("{", pos)
        if brace >= 0 and (angle < 0 or brace < angle):
            return _json_field_text(raw, brace, field_name)
        if angle < 0:
            return None
        opening = _XML_OPENING_TAG_RE.match(raw, angle)
        line_start = max(raw.rfind("\n", pos, angle) + 1, pos)
        if opening is None or raw[line_start:angle].strip():
            pos = angle + 1
            continue
        value, end = _xml_field_value(raw, opening.end(), opening.group(1))
        if opening.group(1) == field_name:
            return value.strip() or None
        pos = end


def extract_dspy_output_field_text(text: Any, field_name: str) -> str | None:
    raw = str(text or "")
    if not raw.strip():
        return None

    matches = list(_DSPY_OUTPUT_FIELD_RE.finditer(raw))
    if not matches:
        return _xml_or_json_output_field_text(raw, field_name.strip())

    target = field_name.strip().lower()
    for index, match in enumerate(matches):
        name = str(match.group(1) or "").strip().lower()
        if name != target:
            continue
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        value = raw[start:end].strip()
        if not value:
            return None
        try:
            parsed = ast.literal_eval(value)
        except Exception:
            # Any text can follow the marker; most of it is no Python literal.
            parsed = None
        if isinstance(parsed, str):
            value = parsed.strip()
        return value or None
    return None


def extract_lm_finish_reason(response: Any) -> str | None:
    response_dict = response_to_dict(response)
    status = str(response_dict.get("status") or "").strip()
    if status:
        return status
    choices = response_dict.get("choices", [])
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    finish_reason = first.get("finish_reason")
    if finish_reason in (None, ""):
        return None
    return str(finish_reason)


# ---------------------------------------------------------------------------
# Token usage and cost
# ---------------------------------------------------------------------------


def extract_lm_token_usage(response: Any) -> dict[str, int | None]:
    response_dict = response_to_dict(response)
    usage = {}
    for candidate in (
        response_attr_to_dict(response, "usage"),
        mapping_to_dict(response_dict.get("usage")),
    ):
        if candidate:
            usage = candidate
            break

    prompt_tokens = read_int(usage, ("prompt_tokens", "input_tokens"))
    generated_tokens = read_int(usage, ("completion_tokens", "output_tokens"))
    total_tokens = read_int(usage, ("total_tokens",))
    if (
        total_tokens is None
        and prompt_tokens is not None
        and generated_tokens is not None
    ):
        total_tokens = prompt_tokens + generated_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "total_tokens": total_tokens,
    }


def extract_lm_cost(response: Any) -> float | None:
    response_dict = response_to_dict(response)
    object_cost = read_object_float(response, ("cost", "response_cost"))
    if object_cost is not None:
        return object_cost

    for candidate in (
        response_dict,
        response_attr_to_dict(response, "usage"),
        mapping_to_dict(response_dict.get("usage")),
        response_attr_to_dict(response, "_hidden_params"),
        mapping_to_dict(response_dict.get("_hidden_params")),
    ):
        cost = read_float(candidate, ("cost", "response_cost"))
        if cost is not None:
            return cost
    return None


# ---------------------------------------------------------------------------
# Compact logging-oriented extraction API
#
# LMLoggingCallback depends on this narrow surface. Each helper takes what
# the callback actually has at the point of call: a response object (may be
# None on error), a history entry (may be None if DSPy didn't record one),
# and in one case the DSPy `outputs` for a preview fallback.
#
# Internally these dispatch to the provider-shape helpers above
# (OpenAI-style choices, ChatGPT Responses output arrays, DSPy history).
# ---------------------------------------------------------------------------

_EMPTY_TOKEN_USAGE = {
    "prompt_tokens": None,
    "generated_tokens": None,
    "total_tokens": None,
}


def _empty_token_usage() -> dict[str, int | None]:
    return dict(_EMPTY_TOKEN_USAGE)


def _has_token_usage(usage: dict[str, int | None]) -> bool:
    return usage["prompt_tokens"] is not None or usage["generated_tokens"] is not None


def _with_provider_counts(
    usage: dict[str, int | None], response: Response
) -> dict[str, int | None]:
    """Fill the counts DSPy withheld with the provider's own.

    DSPy drops a count the provider's numbers contradict: the output count
    when its reasoning part is larger, the input count when its cached part is
    larger, both when the total is not their sum. Providers do send such
    numbers, and the count they bill is the one they sent.
    """
    provider_data = response.provider_data
    if not isinstance(provider_data, dict):
        return usage
    reported = extract_lm_token_usage({"usage": provider_data.get("usage")})
    return {
        key: reported[key] if value is None else value for key, value in usage.items()
    }


def extract_usage(
    response: Any,
    history_entry: dict[str, Any] | None,
) -> dict[str, int | None]:
    """Return `{prompt_tokens, generated_tokens, total_tokens}` for logging.

    Preference: the usage DSPy recorded for this call in its history entry,
    then the response's own usage. DSPy's record is the per-call truth: it is
    empty for a cache hit and sums the candidates of an `n > 1` call, while the
    response keeps the usage of the original, single completion.
    """
    if isinstance(history_entry, dict):
        usage_dict = history_entry.get("usage")
        if isinstance(usage_dict, dict):
            usage = extract_lm_token_usage({"usage": usage_dict})
            if usage_dict and isinstance(response, Response):
                return _with_provider_counts(usage, response)
            return usage
    if response is not None:
        usage = extract_lm_token_usage(response)
        if _has_token_usage(usage):
            return usage
    return _empty_token_usage()


def extract_cost(
    response: Any, history_entry: dict[str, Any] | None = None
) -> float | None:
    """Return the provider-reported cost in USD, or None if unknown.

    Only consults the call's own responses: no history fallback, no
    estimation. A call DSPy answered from its cache was not billed; DSPy
    records it with empty usage, and it gets no cost here.
    """
    if response is None:
        return None
    if isinstance(history_entry, dict) and history_entry.get("usage") == {}:
        return None
    if isinstance(response, (list, tuple)):
        # Every candidate of an `n > 1` call is a billed completion.
        costs = [
            cost for item in response if (cost := extract_lm_cost(item)) is not None
        ]
        return sum(costs) if costs else None
    return extract_lm_cost(response)


def extract_finish_reason(response: Any) -> str | None:
    if response is None:
        return None
    return extract_lm_finish_reason(response)


def extract_preview(response: Any, outputs: Any = None) -> str:
    """Short text preview of the response. Falls back to DSPy outputs."""
    preview = extract_lm_response_preview(response) if response is not None else ""
    if preview:
        return preview
    return lm_outputs_preview(outputs)


def extract_reasoning(response: Any) -> str | None:
    if response is None:
        return None
    return extract_lm_reasoning_text(response)


def extract_message(response: Any) -> dict[str, Any] | None:
    if response is None:
        return None
    return extract_lm_response_message(response)


# ---------------------------------------------------------------------------
# Usage coverage tracking
# ---------------------------------------------------------------------------


def usage_coverage_payload(
    *,
    total_lm_responses: int,
    token_usage_responses: int,
    prompt_tokens_known_responses: int,
    generated_tokens_known_responses: int,
    complete_token_usage_responses: int,
) -> dict[str, Any]:
    total = max(0, int(total_lm_responses))
    prompt_known = min(total, max(0, int(prompt_tokens_known_responses)))
    generated_known = min(total, max(0, int(generated_tokens_known_responses)))
    complete_known = min(total, max(0, int(complete_token_usage_responses)))
    token_usage = min(
        total,
        max(
            0, int(token_usage_responses), prompt_known, generated_known, complete_known
        ),
    )
    return {
        "total_lm_responses": total,
        "token_usage_responses": token_usage,
        "prompt_tokens_known_responses": prompt_known,
        "generated_tokens_known_responses": generated_known,
        "complete_token_usage_responses": complete_known,
        "prompt_tokens_complete": (total == 0 or prompt_known == total),
        "generated_tokens_complete": (total == 0 or generated_known == total),
        "total_tokens_complete": (total == 0 or complete_known == total),
    }


def normalize_usage_coverage(coverage: Any) -> dict[str, Any]:
    data = coverage if isinstance(coverage, dict) else {}
    return usage_coverage_payload(
        total_lm_responses=coerce_count(data.get("total_lm_responses")),
        token_usage_responses=coerce_count(data.get("token_usage_responses")),
        prompt_tokens_known_responses=coerce_count(
            data.get("prompt_tokens_known_responses")
        ),
        generated_tokens_known_responses=coerce_count(
            data.get("generated_tokens_known_responses")
        ),
        complete_token_usage_responses=coerce_count(
            data.get("complete_token_usage_responses")
        ),
    )


def usage_coverage_from_summary(usage_summary: Any) -> dict[str, Any]:
    summary = usage_summary if isinstance(usage_summary, dict) else {}
    coverage_raw = summary.get("coverage")
    if isinstance(coverage_raw, dict):
        return normalize_usage_coverage(coverage_raw)

    prompt_present = summary.get("prompt_tokens") is not None
    generated_present = summary.get("generated_tokens") is not None
    if not prompt_present and not generated_present:
        return usage_coverage_payload(
            total_lm_responses=0,
            token_usage_responses=0,
            prompt_tokens_known_responses=0,
            generated_tokens_known_responses=0,
            complete_token_usage_responses=0,
        )

    return usage_coverage_payload(
        total_lm_responses=1,
        token_usage_responses=1,
        prompt_tokens_known_responses=(1 if prompt_present else 0),
        generated_tokens_known_responses=(1 if generated_present else 0),
        complete_token_usage_responses=(
            1 if prompt_present and generated_present else 0
        ),
    )


def tokens_per_second_summary(
    *,
    prompt_tokens: int | None,
    generated_tokens: int | None,
    elapsed_s: float,
    usage_coverage: dict[str, Any] | None = None,
) -> dict[str, float | None]:
    total_tokens = (
        int(prompt_tokens or 0) + int(generated_tokens or 0)
        if prompt_tokens is not None or generated_tokens is not None
        else None
    )
    normalized_coverage = (
        normalize_usage_coverage(usage_coverage) if usage_coverage is not None else None
    )

    def _rate(tokens: int | None, *, complete: bool) -> float | None:
        if tokens is None or elapsed_s <= 0 or not complete:
            return None
        return round(float(tokens) / elapsed_s, 2)

    prompt_complete = (
        bool(normalized_coverage.get("prompt_tokens_complete"))
        if normalized_coverage is not None
        else prompt_tokens is not None
    )
    generated_complete = (
        bool(normalized_coverage.get("generated_tokens_complete"))
        if normalized_coverage is not None
        else generated_tokens is not None
    )
    total_complete = (
        bool(normalized_coverage.get("total_tokens_complete"))
        if normalized_coverage is not None
        else (prompt_tokens is not None and generated_tokens is not None)
    )

    return {
        "prompt_tokens_per_s": _rate(prompt_tokens, complete=prompt_complete),
        "generated_tokens_per_s": _rate(generated_tokens, complete=generated_complete),
        "total_tokens_per_s": _rate(total_tokens, complete=total_complete),
    }


# ---------------------------------------------------------------------------
# Performance and activity summaries
# ---------------------------------------------------------------------------


def performance_summary(
    *, usage_summary: dict[str, Any], elapsed_s: float
) -> dict[str, Any]:
    usage_coverage = usage_coverage_from_summary(usage_summary)
    return {
        "tokens_per_second": tokens_per_second_summary(
            prompt_tokens=safe_optional_int(usage_summary.get("prompt_tokens")),
            generated_tokens=safe_optional_int(usage_summary.get("generated_tokens")),
            elapsed_s=elapsed_s,
            usage_coverage=usage_coverage,
        )
    }


# ---------------------------------------------------------------------------
# Request rendering
# ---------------------------------------------------------------------------


def _part_to_dict(part: Any) -> dict[str, Any]:
    if not dataclasses.is_dataclass(part) or isinstance(part, type):
        return {"type": type(part).__name__, "value": str(part)}
    payload: dict[str, Any] = {}
    for field in dataclasses.fields(part):
        value = getattr(part, field.name)
        if value is None or value == ():
            continue
        if isinstance(value, (str, int, float, bool, dict)):
            payload[field.name] = value
        elif isinstance(value, (list, tuple)):
            payload[field.name] = [
                _part_to_dict(item) if dataclasses.is_dataclass(item) else item
                for item in value
            ]
        else:
            payload[field.name] = str(value)
    return payload


def _parts_to_content(parts: Any) -> str | list[dict[str, Any]]:
    if all(isinstance(part, TextPart) for part in parts):
        return "".join(part.text for part in parts)
    return [_part_to_dict(part) for part in parts]


def request_messages(request: Request) -> list[dict[str, Any]]:
    """Render a canonical DSPy request as role/content message dicts."""

    messages: list[dict[str, Any]] = []
    system = request.system
    if system is not None:
        messages.append(
            {
                "role": "system",
                "content": system
                if isinstance(system, str)
                else _parts_to_content(system),
            }
        )
    messages.extend(
        {"role": message.role, "content": _parts_to_content(message.parts)}
        for message in request.messages
    )
    return messages


def _without_empty_values(items: list[tuple[str, Any]]) -> dict[str, Any]:
    return {key: value for key, value in items if value is not None and value != ()}


def _plain(value: Any) -> Any:
    """A request option as plain data; DSPy holds some of them as dataclasses."""

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value, dict_factory=_without_empty_values)
    return value


# Options whose shape in a request differs from the way DSPy holds them, and
# the request fields that carry them.
_RESHAPED_OPTIONS = ("reasoning", "response_format")
_RESHAPED_REQUEST_FIELDS = ("reasoning", "reasoning_effort", "response_format", "text")


def _reshaped_options_as_sent(request: Request, model_type: str) -> dict[str, Any]:
    """A request's reasoning setting and response format, spelled as sent.

    DSPy holds one reasoning dial. A chat request carries it as
    ``reasoning_effort``, a Responses request as a ``reasoning`` object. A
    response format is nested differently in each of the two as well.
    """

    config = request.config
    held = {
        name: _plain(value)
        for name in _RESHAPED_OPTIONS
        if (value := getattr(config, name)) is not None
    }
    if not held:
        return {}
    try:
        sent = request_to_sdk_kwargs(request, model_type)
    except Exception:
        # DSPy spells out chat, text, and Responses requests only. For an LM
        # of another model type the log keeps the options as DSPy holds them.
        return held
    return {key: sent[key] for key in _RESHAPED_REQUEST_FIELDS if key in sent}


def request_options(request: Request, model_type: str = "chat") -> dict[str, Any]:
    """Generation options a canonical DSPy request carries.

    An adapter folds every per-call option into the request, so this is where
    the effective temperature, token limit, reasoning setting, and response
    format of a call are found.
    """

    config = request.config
    options: dict[str, Any] = {}
    for field in dataclasses.fields(config):
        value = getattr(config, field.name)
        if field.name == "extensions" or field.name in _RESHAPED_OPTIONS:
            continue
        if value is None or value == ():
            continue
        options[field.name] = _plain(value)
    options.update(config.extensions or {})
    options.update(_reshaped_options_as_sent(request, model_type))
    return options


def prompt_and_messages(raw_prompt: Any) -> tuple[str | None, list[dict[str, Any]]]:
    """Split an LM call input into its prompt string and message list.

    DSPy calls an LM with either a prompt string or a canonical request.
    """

    if isinstance(raw_prompt, Request):
        return None, request_messages(raw_prompt)
    return raw_prompt, [{"role": "user", "content": raw_prompt}]


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def redact_sensitive(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_lower = str(key).strip().lower()
            if key_lower in {"api_key", "authorization", "auth_token", "token"}:
                redacted[str(key)] = "***REDACTED***"
            else:
                redacted[str(key)] = redact_sensitive(item)
        return redacted
    if isinstance(value, list):
        return [redact_sensitive(item) for item in value]
    if isinstance(value, tuple):
        return [redact_sensitive(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# History helpers
# ---------------------------------------------------------------------------


def history_entry_for_logged_call(lm: Any, outputs: Any) -> dict[str, Any] | None:
    """Return the history entry DSPy recorded for the call that returned `outputs`.

    DSPy returns the very object it stores in the entry: the response of a
    request call, the output list of a prompt call. Matching on identity keeps
    concurrent calls on one LM apart, which taking the newest entry does not.
    """

    history = getattr(lm, "history", None)
    if outputs is None or not isinstance(history, list):
        return None
    entries: list[Any] = list(history)
    for entry in reversed(entries):
        if not isinstance(entry, dict):
            continue
        if entry.get("response") is outputs or entry.get("outputs") is outputs:
            return entry
    return None


def lm_outputs_preview(outputs: Any) -> str:
    if isinstance(outputs, Response):
        # A request call returns the canonical response; its text may be empty.
        return "".join(
            part.text for part in outputs.message.parts if isinstance(part, TextPart)
        )
    if isinstance(outputs, list) and outputs:
        first = outputs[0]
        if isinstance(first, dict):
            for key in ("text", "content"):
                value = first.get(key)
                if isinstance(value, str) and value:
                    return value
            if "text" in first:
                # An answer without text, next to its reasoning or tool calls.
                return ""
        if first is not None:
            return str(first)
    if outputs is None:
        return ""
    return str(outputs)


def content_char_count(content: Any) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    if isinstance(content, (int, float)) and not isinstance(content, bool):
        return len(str(content))
    if isinstance(content, bool):
        return len(str(content))
    if isinstance(content, list):
        return sum(content_char_count(item) for item in content)
    if isinstance(content, tuple):
        return sum(content_char_count(item) for item in content)
    if isinstance(content, dict):
        if "text" in content:
            return content_char_count(content.get("text"))
        if "content" in content:
            return content_char_count(content.get("content"))
        if "parts" in content:
            return content_char_count(content.get("parts"))
        return 0
    return 0


def message_char_count(message: Any) -> int:
    if isinstance(message, dict):
        return content_char_count(message.get("content"))
    return content_char_count(message)


def event_prompt_chars(payload: dict[str, Any]) -> int | None:
    prompt_chars = payload.get("prompt_chars")
    if isinstance(prompt_chars, int) and prompt_chars >= 0:
        return prompt_chars

    messages = payload.get("messages")
    if isinstance(messages, list):
        return sum(message_char_count(message) for message in messages)

    prompt = payload.get("prompt")
    if prompt is not None:
        return content_char_count(prompt)
    return None

"""Private helpers that turn DSPy's canonical LM objects into log fields.

DSPy hands callbacks and history its ``dspy.lm15`` ``Request`` and ``Response``
objects, whatever the provider. Everything here reads those. The provider's
own response body, which a canonical response keeps in ``provider_data``, is
logged whole and read for two things DSPy does not carry: a token count DSPy
withheld and a cost the provider reported. Nothing here is part of the public
API.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
from typing import Any

from dspy.lm15 import Request, Response, TextPart, ThinkingPart

# As in DSPy's chat adapter, a field marker opens its line.
_DSPY_OUTPUT_FIELD_RE = re.compile(
    r"^[ \t]*\[\[\s*##\s*([A-Za-z0-9_]+)\s*##\s*\]\]", re.MULTILINE
)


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


_XML_OPENING_TAG_RE = re.compile(r"<([A-Za-z_][A-Za-z0-9_]*)\s*>")
# What follows the closing tag of a field: another field, a closing code fence,
# or the end of the answer.
_XML_FIELD_END_RE = re.compile(r"\s*(?:<[A-Za-z_]|```|\Z)")
_LINE_END_RE = re.compile(r"[ \t\r]*\n")
_BRACKET_RE = re.compile(r"[{<]")
# A brace, a string that ends on its line, or a quote that opens no such string.
_BRACE_OR_STRING_RE = re.compile(
    r"""[{}]|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|["']"""
)


def _closing_brace_end(text: str, start: int) -> int | None:
    """The position after the brace that closes the one at ``start``.

    None if it is not closed or holds a string that does not end on its line.
    A broken JSON answer looks like that when its code has raw line breaks.
    """

    depth = 0
    for token in _BRACE_OR_STRING_RE.finditer(text, start):
        if token.group() == "{":
            depth += 1
        elif token.group() == "}":
            depth -= 1
            if depth == 0:
                return token.end()
        elif len(token.group()) == 1:
            return None
    return None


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
    a tag in the middle of a sentence. A brace that opens a line is the JSON
    answer, and nothing after it is read. Braces in a sentence are passed over
    if they are closed and do not hold the field. Unclosed ones could be a
    broken JSON answer and end the reading too.
    """

    # Everything before `pos` is read. `in_line` tells whether that left
    # something other than a finished field on the line `pos` is on.
    pos = 0
    in_line = False
    unclosed_tags = set()
    while bracket := _BRACKET_RE.search(raw, pos):
        start = bracket.start()
        line_break = raw.rfind("\n", pos, start)
        if line_break >= 0:
            pos = line_break
            in_line = False
        in_line = in_line or bool(raw[pos:start].strip())
        if raw[start] == "{":
            end = _closing_brace_end(raw, start) if in_line else None
            if end is None:
                return _json_field_text(raw, start, field_name)
            value = _json_field_text(raw[start:end], 0, field_name)
            if value is not None:
                return value
            pos = end
            continue
        pos = start + 1
        opening = _XML_OPENING_TAG_RE.match(raw, start)
        if opening is None:
            in_line = True
            continue
        name = opening.group(1)
        if in_line and (
            name in unclosed_tags or not _LINE_END_RE.match(raw, opening.end())
        ):
            continue
        value, end = _xml_field_value(raw, opening.end(), name)
        if in_line and opening.end() + len(value) == end:
            # Text after a sentence is a field only if it has a closing tag.
            unclosed_tags.add(name)
            continue
        if name == field_name:
            return value.strip() or None
        pos = end
        in_line = False
    return None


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


# ---------------------------------------------------------------------------
# What LMLoggingCallback logs about one call
#
# Each helper takes what the callback has at the point of call: the response
# DSPy recorded (None on error; a tuple of candidates for an `n > 1` call), the
# history entry (None if DSPy recorded none), and in one case the DSPy
# `outputs` for a preview fallback.
# ---------------------------------------------------------------------------


def _first(response: Any) -> Response | None:
    if isinstance(response, (list, tuple)) and response:
        # DSPy records every candidate of an `n > 1` call; log the first one.
        response = response[0]
    return response if isinstance(response, Response) else None


def _text(response: Response, part_type: type[TextPart | ThinkingPart]) -> str:
    return "".join(
        part.text for part in response.message.parts if isinstance(part, part_type)
    )


def _provider_usage(response: Response) -> dict[str, Any]:
    provider_data = response.provider_data
    usage = provider_data.get("usage") if isinstance(provider_data, dict) else None
    return usage if isinstance(usage, dict) else {}


def response_to_dict(response: Any) -> dict[str, Any]:
    """The provider's own response body, or a chat-shaped view without one."""

    first = _first(response)
    if first is None:
        return {}
    provider_data = first.provider_data
    if isinstance(provider_data, dict) and provider_data:
        return provider_data
    message = extract_message(first) or {}
    usage = first.usage
    return {
        "id": first.id,
        "model": first.model,
        "choices": [
            {"index": 0, "finish_reason": first.finish_reason, "message": message}
        ],
        "usage": {
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        },
    }


def extract_preview(response: Any, outputs: Any = None) -> str:
    """The answer text of the response. Falls back to DSPy outputs."""

    first = _first(response)
    preview = _text(first, TextPart) if first is not None else ""
    return preview or lm_outputs_preview(outputs)


def extract_reasoning(response: Any) -> str | None:
    """The reasoning of the step.

    The `reasoning` field the model was asked to write is the reasoning of
    the step. The provider's own reasoning stands in where the answer has no
    such field.
    """

    first = _first(response)
    if first is None:
        return None
    written = extract_dspy_output_field_text(_text(first, TextPart), "reasoning")
    return written or _text(first, ThinkingPart).strip() or None


def extract_message(response: Any) -> dict[str, Any] | None:
    """The assistant message, with the provider's own reasoning next to it."""

    first = _first(response)
    if first is None:
        return None
    message: dict[str, Any] = {
        "role": first.message.role,
        "content": _text(first, TextPart),
    }
    thinking = _text(first, ThinkingPart)
    if thinking:
        message["reasoning_content"] = thinking
    return message


def extract_finish_reason(response: Any) -> str | None:
    first = _first(response)
    if first is None or not first.finish_reason:
        return None
    return str(first.finish_reason)


def _count(usage: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _complete_sum[T: (int, float)](values: list[T | None]) -> T | None:
    """The sum, or None when a value is missing: a part is not the whole."""

    known = [value for value in values if value is not None]
    return sum(known) if known and len(known) == len(values) else None


def extract_usage(
    response: Any,
    history_entry: dict[str, Any] | None,
) -> dict[str, int | None]:
    """Return `{prompt_tokens, generated_tokens, total_tokens}` for logging.

    DSPy's history entry is the per-call record: it is empty for a cache hit
    and sums the candidates of an `n > 1` call. Without one the response's own
    usage is read. DSPy withholds a count the provider's other numbers
    contradict: the output count when its reasoning part is larger, the input
    count when its cached part is larger, both when the total is not their
    sum. Providers do send such numbers, and the count they bill is the one
    they sent, so the provider's own number fills a withheld count.
    """

    recorded = history_entry.get("usage") if isinstance(history_entry, dict) else None
    if isinstance(response, (list, tuple)) and len(response) > 1 and recorded != {}:
        # DSPy's sum skips a candidate whose count it withheld, and the rest
        # would look complete. Each candidate is read on its own instead.
        candidates = [extract_usage(item, None) for item in response]
        return {
            name: _complete_sum([usage[name] for usage in candidates])
            for name in ("prompt_tokens", "generated_tokens", "total_tokens")
        }
    first = _first(response)
    if isinstance(recorded, dict):
        usage = {
            "prompt_tokens": _count(recorded, ("prompt_tokens",)),
            "generated_tokens": _count(recorded, ("completion_tokens",)),
            "total_tokens": _count(recorded, ("total_tokens",)),
        }
        if not recorded:
            return usage
    elif first is not None:
        usage = {
            "prompt_tokens": first.usage.input_tokens,
            "generated_tokens": first.usage.output_tokens,
            "total_tokens": first.usage.total_tokens,
        }
    else:
        return {"prompt_tokens": None, "generated_tokens": None, "total_tokens": None}

    reported = _provider_usage(response) if isinstance(response, Response) else {}
    for name, keys in (
        ("prompt_tokens", ("prompt_tokens", "input_tokens")),
        ("generated_tokens", ("completion_tokens", "output_tokens")),
        ("total_tokens", ("total_tokens",)),
    ):
        if usage[name] is None:
            usage[name] = _count(reported, keys)
    prompt_tokens, generated_tokens = usage["prompt_tokens"], usage["generated_tokens"]
    if (
        usage["total_tokens"] is None
        and prompt_tokens is not None
        and generated_tokens is not None
    ):
        usage["total_tokens"] = prompt_tokens + generated_tokens
    return usage


def extract_cost(
    response: Any, history_entry: dict[str, Any] | None = None
) -> float | None:
    """Return the cost of the call in USD, or None if unknown.

    Only the provider's own figure counts (OpenRouter's `usage.cost`). DSPy
    estimates a cost from a price list for the models it knows; that is not
    what the call was billed, and it is not used. A call DSPy answered from
    its cache was not billed; DSPy records it with empty usage, and it gets
    no cost here. An `n > 1` call has a cost only when every candidate
    reported one.
    """

    if response is None:
        return None
    entry = history_entry if isinstance(history_entry, dict) else {}
    if entry.get("usage") == {}:
        return None
    # Every candidate of an `n > 1` call is a billed completion.
    candidates = response if isinstance(response, (list, tuple)) else [response]
    return _complete_sum([_reported_cost(item) for item in candidates])


def _reported_cost(response: Any) -> float | None:
    if not isinstance(response, Response):
        return None
    cost = _provider_usage(response).get("cost")
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    return float(cost)


def adaptations_to_dicts(history_entry: dict[str, Any] | None) -> list[dict[str, Any]]:
    """What DSPy changed or dropped on the way to the provider, as plain data."""

    entry = history_entry if isinstance(history_entry, dict) else {}
    return [
        dataclasses.asdict(item, dict_factory=_without_empty_values)
        for item in entry.get("adaptations") or ()
        if dataclasses.is_dataclass(item) and not isinstance(item, type)
    ]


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


def request_options(request: Request) -> dict[str, Any]:
    """Generation options a canonical DSPy request carries, as DSPy holds them.

    An adapter folds every per-call option into the request, so this is where
    the effective temperature, token limit, reasoning setting, and response
    format of a call are found. The names and shapes are DSPy's own, the same
    for every provider; the provider may get them spelled differently.
    """

    config = request.config
    options: dict[str, Any] = {}
    for field in dataclasses.fields(config):
        value = getattr(config, field.name)
        if field.name == "extensions" or value is None or value == ():
            continue
        options[field.name] = _plain(value)
    options.update(config.extensions or {})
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


# Custom headers are redacted whole: any name can carry a credential.
_SENSITIVE_KEYS = frozenset(
    {"api_key", "authorization", "auth_token", "token", "headers", "extra_headers"}
)


def redact_sensitive(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_lower = str(key).strip().lower()
            if key_lower in _SENSITIVE_KEYS and item is not None:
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

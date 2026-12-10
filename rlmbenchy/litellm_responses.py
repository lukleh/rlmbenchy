"""LiteLLM pieces of the ChatGPT transport: model metadata it needs and the
reading of its Responses streams into plain Responses API payload dicts."""

from __future__ import annotations

import logging
import threading
import warnings
from typing import Any

# Models the ChatGPT backend serves that LiteLLM's pinned model map predates.
_LOCAL_MODEL_COST_OVERLAY = {
    "gpt-5.5": {
        "cache_read_input_token_cost": 5e-07,
        "cache_read_input_token_cost_above_272k_tokens": 1e-06,
        "input_cost_per_token": 5e-06,
        "input_cost_per_token_above_272k_tokens": 1e-05,
        "litellm_provider": "openai",
        "max_input_tokens": 1050000,
        "max_output_tokens": 128000,
        "max_tokens": 128000,
        "mode": "chat",
        "output_cost_per_token": 3e-05,
        "output_cost_per_token_above_272k_tokens": 4.5e-05,
        "supported_endpoints": [
            "/v1/chat/completions",
            "/v1/batch",
            "/v1/responses",
        ],
        "supported_modalities": ["text", "image"],
        "supported_output_modalities": ["text"],
        "supports_function_calling": True,
        "supports_native_streaming": True,
        "supports_parallel_function_calling": True,
        "supports_pdf_input": True,
        "supports_prompt_caching": True,
        "supports_reasoning": True,
        "supports_response_schema": True,
        "supports_service_tier": True,
        "supports_system_messages": True,
        "supports_tool_choice": True,
        "supports_vision": True,
        "supports_web_search": True,
        "supports_none_reasoning_effort": True,
        "supports_xhigh_reasoning_effort": True,
        "supports_minimal_reasoning_effort": True,
    },
    "gpt-6.2-sol": {
        "litellm_provider": "openai",
        "max_input_tokens": 500000,
        "mode": "chat",
        "supported_endpoints": ["/v1/responses"],
        "supports_native_streaming": True,
        "supports_reasoning": True,
        "supports_xhigh_reasoning_effort": True,
    },
}

_registration_lock = threading.Lock()
_registered = False


def register_chatgpt_litellm_models() -> None:
    """Add the ChatGPT models to LiteLLM's model map, once per process.

    This keeps LiteLLM's provider routing and native streaming detection for
    them deterministic.
    """

    global _registered
    with _registration_lock:
        if _registered:
            return
        litellm_logger = logging.getLogger("LiteLLM")
        previous_logger_disabled = litellm_logger.disabled
        litellm_logger.disabled = True
        try:
            import litellm
        finally:
            litellm_logger.disabled = previous_logger_disabled

        previous_suppress_debug_info = litellm.suppress_debug_info
        litellm.suppress_debug_info = True
        try:
            litellm.register_model(model_cost=_LOCAL_MODEL_COST_OVERLAY)
        finally:
            litellm.suppress_debug_info = previous_suppress_debug_info
        _registered = True


def response_to_dict(response: Any, *, _max_depth: int = 32) -> dict[str, Any]:
    """A LiteLLM response object as plain JSON data."""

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
    return payload if isinstance(payload, dict) else {}


_KNOWN_RESPONSE_USAGE_WARNING = r"Pydantic serializer warnings:[\s\S]*ResponseAPIUsage"


def _read_field(value: Any, field_name: str) -> Any:
    if isinstance(value, dict):
        return value.get(field_name)
    return getattr(value, field_name, None)


def _event_type_value(event: Any) -> str:
    raw_type = _read_field(event, "type")
    if hasattr(raw_type, "value"):
        raw_type = raw_type.value
    return str(raw_type or "").strip()


def _safe_output_index(event: Any) -> int | None:
    raw_index = _read_field(event, "output_index")
    if isinstance(raw_index, bool):
        return None
    if isinstance(raw_index, int):
        return raw_index
    if isinstance(raw_index, float):
        return int(raw_index)
    if isinstance(raw_index, str):
        stripped = raw_index.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def _normalize_stream_item(item: Any) -> dict[str, Any] | None:
    payload = response_to_dict(item)
    return payload if payload else None


def _hydrate_output_from_stream_events(events: list[Any]) -> list[dict[str, Any]]:
    output_items: dict[int, dict[str, Any]] = {}

    for event in events:
        output_index = _safe_output_index(event)
        if output_index is None:
            continue

        item = _normalize_stream_item(_read_field(event, "item"))
        if item is None:
            continue

        event_type = _event_type_value(event)
        if event_type == "response.output_item.added":
            output_items.setdefault(output_index, item)
            continue
        if event_type == "response.output_item.done":
            output_items[output_index] = item

    return [output_items[index] for index in sorted(output_items)]


def drain_litellm_responses_stream(stream: Any) -> dict[str, Any]:
    """Consume a LiteLLM responses stream and return a plain response payload."""

    events: list[Any] = []
    with warnings.catch_warnings():
        # LiteLLM mutates a Responses API usage object into a chat-style usage
        # dict for logging, which triggers a harmless serializer warning during
        # stream finalization inside pydantic.main.
        warnings.filterwarnings(
            "ignore",
            message=_KNOWN_RESPONSE_USAGE_WARNING,
            category=UserWarning,
            module=r"pydantic\.main",
        )
        events.extend(stream)

    completed = _read_field(stream, "completed_response")
    response = _read_field(completed, "response")
    if response is None:
        raise RuntimeError(
            "ChatGPT responses stream ended without a completed response."
        )

    response_dict = response_to_dict(response)
    output = response_dict.get("output")
    if not isinstance(output, list) or not output:
        hydrated_output = _hydrate_output_from_stream_events(events)
        if hydrated_output:
            response_dict["output"] = hydrated_output
    return response_dict

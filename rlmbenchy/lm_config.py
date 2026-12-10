"""Reads the ``[lm]`` table of a profile: the arguments of one ``dspy.LM``."""

from __future__ import annotations

from typing import Any

# These are convenience constants for callers that want explicit defaults.
# parse_lm_config() itself requires callers to pass defaults explicitly —
# it will NOT silently fall back to these if the config omits [lm] fields.
DEFAULT_API_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/openai/gpt-oss-20b"

VALID_LM_TRANSPORTS = {"auto", "chatgpt_responses"}

_LM_KEYS = frozenset({"api_base", "model", "api_key", "api_key_env", "transport"})


def parse_optional_secret_string(value: object) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    return normalized


def parse_lm_transport(value: object) -> str:
    if value is None:
        return "auto"
    transport = value.strip().lower() if isinstance(value, str) else None
    if transport not in VALID_LM_TRANSPORTS:
        raise ValueError(f"lm.transport must be one of {sorted(VALID_LM_TRANSPORTS)}.")
    return transport


def normalize_request_kwargs(
    request_kwargs: dict[str, Any],
    *,
    default_temperature: float | None = None,
) -> dict[str, Any]:
    """Check the settings whose mistakes DSPy would report late or not at all.

    Every other setting goes to ``dspy.LM`` as written. DSPy refuses one it
    cannot send when the first request is built.
    """
    normalized = dict(request_kwargs)

    if "temperature" in normalized:
        temperature = normalized["temperature"]
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError("lm.request.temperature must be a number.")
        normalized["temperature"] = float(temperature)
    elif default_temperature is not None:
        normalized["temperature"] = float(default_temperature)

    if "max_tokens" in normalized:
        max_tokens = normalized["max_tokens"]
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise ValueError("lm.request.max_tokens must be an integer.")
        if max_tokens <= 0:
            raise ValueError("lm.request.max_tokens must be > 0.")

    if "reasoning" in normalized and not isinstance(normalized["reasoning"], dict):
        raise ValueError(
            "lm.request.reasoning must be a table: "
            '{ effort = "low" | "medium" | "high" | "xhigh" | "max" } '
            "or { enabled = false }."
        )

    return normalized


def parse_lm_auth_config(raw: dict[str, Any]) -> tuple[str | None, str | None]:
    lm_raw = raw.get("lm", {})
    lm_raw = lm_raw if isinstance(lm_raw, dict) else {}
    api_key = parse_optional_secret_string(lm_raw.get("api_key"))
    api_key_env = parse_optional_secret_string(lm_raw.get("api_key_env"))
    return api_key, api_key_env


def parse_lm_config(
    raw: dict[str, Any],
    *,
    default_api_base: str,
    default_model: str,
    default_temperature: float | None = None,
) -> tuple[str, str, dict[str, Any], str]:
    """Return ``(api_base, model, request_kwargs, lm_transport)``.

    Callers must supply ``default_api_base`` and ``default_model`` explicitly
    so that the defaults are visible at the call site rather than buried here.
    """
    lm_raw = raw.get("lm", {})
    lm_raw = lm_raw if isinstance(lm_raw, dict) else {}

    unknown = sorted(set(lm_raw) - _LM_KEYS - {"request"})
    if unknown:
        raise ValueError(
            f"Unknown [lm] setting(s): {', '.join(unknown)}. "
            f"Known: {', '.join(sorted(_LM_KEYS))}, and the [lm.request] table."
        )

    api_base = str(lm_raw.get("api_base", default_api_base)).strip() or default_api_base
    model = str(lm_raw.get("model", default_model)).strip() or default_model
    lm_transport = parse_lm_transport(lm_raw.get("transport"))

    request_raw = lm_raw.get("request", {})
    if not isinstance(request_raw, dict):
        raise ValueError("lm.request must be a table/object.")
    request_kwargs = normalize_request_kwargs(
        dict(request_raw), default_temperature=default_temperature
    )

    return api_base, model, request_kwargs, lm_transport

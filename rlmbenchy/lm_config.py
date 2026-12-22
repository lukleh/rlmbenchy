"""Reads the ``[lm]`` table of a profile: the arguments of one ``dspy.LM``."""

from __future__ import annotations

from typing import Any

# These are convenience constants for callers that want explicit defaults.
# parse_lm_config() itself requires callers to pass defaults explicitly —
# it will NOT silently fall back to these if the config omits [lm] fields.
DEFAULT_API_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/openai/gpt-oss-20b"

# DSPy's route to the ChatGPT subscription backend. It has one fixed address
# and reads the Codex login itself.
SUBSCRIPTION_MODEL_PREFIX = "openai-codex:"

_LM_KEYS = frozenset({"api_base", "model", "api_key", "api_key_env"})


def is_subscription_model(model: object) -> bool:
    return str(model or "").strip().startswith(SUBSCRIPTION_MODEL_PREFIX)


def refuse_earlier_chatgpt_profile(model: object, api_base: object) -> None:
    """Refuse a profile written for the transport this project used to own.

    Read as it stands, it would be a Chat Completions request to the ChatGPT
    backend, which fails there with an error that explains nothing.
    """
    model_name = str(model or "").strip()
    if (
        model_name.startswith("chatgpt/")
        or "chatgpt.com/backend-api" in str(api_base or "").lower()
    ):
        raise ValueError(
            f"{model_name!r} is a profile for the earlier ChatGPT transport. "
            f'Write `model = "{SUBSCRIPTION_MODEL_PREFIX}<model>"` with no '
            "api_base and no key; see the LM profile README."
        )


def parse_optional_secret_string(value: object) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    return normalized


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
) -> tuple[str | None, str, dict[str, Any]]:
    """Return ``(api_base, model, request_kwargs)``.

    Callers must supply ``default_api_base`` and ``default_model`` explicitly
    so that the defaults are visible at the call site rather than buried here.
    A ChatGPT subscription model gets neither default: it has no ``api_base``
    and its backend rejects ``temperature``.
    """
    lm_raw = raw.get("lm", {})
    lm_raw = lm_raw if isinstance(lm_raw, dict) else {}

    unknown = sorted(set(lm_raw) - _LM_KEYS - {"request"})
    if unknown:
        raise ValueError(
            f"Unknown [lm] setting(s): {', '.join(unknown)}. "
            f"Known: {', '.join(sorted(_LM_KEYS))}, and the [lm.request] table."
        )

    model = str(lm_raw.get("model", default_model)).strip() or default_model
    api_base: str | None
    if is_subscription_model(model):
        for name in ("api_base", "api_key", "api_key_env"):
            if str(lm_raw.get(name) or "").strip():
                raise ValueError(
                    f"lm.{name} cannot be set for {model!r}: DSPy sends the "
                    "ChatGPT subscription token of `~/.codex/auth.json` to one "
                    "fixed address and ignores a key it is given."
                )
        api_base = None
        default_temperature = None
    else:
        api_base = (
            str(lm_raw.get("api_base", default_api_base)).strip() or default_api_base
        )
        refuse_earlier_chatgpt_profile(model, lm_raw.get("api_base"))

    request_raw = lm_raw.get("request", {})
    if not isinstance(request_raw, dict):
        raise ValueError("lm.request must be a table/object.")
    request_kwargs = normalize_request_kwargs(
        dict(request_raw), default_temperature=default_temperature
    )

    return api_base, model, request_kwargs

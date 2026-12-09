"""Shared LM helpers for the RLM runtime."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import dspy
from dspy.clients.engines.litellm_errors import litellm_errors
from dspy.clients.lm15_boundary import request_kwargs as request_to_sdk_kwargs
from dspy.clients.lm15_boundary import response_value
from dspy.lm15 import Config, Request, Response

from rlmbenchy.chatgpt_auth import (
    CHATGPT_CODEX_API_BASE,
    CHATGPT_OFFICIAL_API_BASE,
    DEFAULT_RESPONSES_INSTRUCTIONS,
    build_chatgpt_extra_headers,
    is_chatgpt_api_base,
    is_chatgpt_official_api_base,
    normalize_chatgpt_model_for_litellm,
    resolve_chatgpt_auth,
)
from rlmbenchy.litellm_responses import drain_litellm_responses_stream
from rlmbenchy.lm_config import VALID_LM_TRANSPORTS
from rlmbenchy.runtime_config import (
    load_project_env,
    resolve_openrouter_api_key,
    resolve_secret_for_env,
)

# Provider options the ChatGPT backend accepts next to the canonical request.
_CHATGPT_PASSTHROUGH_EXTENSIONS = ("text",)


class ChatGPTResponsesEngine:
    """DSPy engine for the ChatGPT subscription-backed Responses transport.

    DSPy owns caching, retries, history, usage accounting, and callbacks. This
    engine makes one attempt: it turns the canonical request into a streamed
    LiteLLM Responses call and reads the drained payload back as a canonical
    response.
    """

    # The transport returns reasoning summaries too unreliably for DSPy's
    # native reasoning path, so signatures keep their explicit reasoning field.
    supports_reasoning = False

    def __init__(
        self,
        *,
        api_base: str,
        api_key: str,
        extra_headers: dict[str, Any] | None = None,
        timeout: Any = None,
    ) -> None:
        self.api_base = api_base
        self._api_key = api_key
        self.extra_headers = dict(extra_headers or {})
        self.timeout = timeout

    def __repr__(self) -> str:
        return f"{type(self).__name__}(api_base={self.api_base!r})"

    def _arguments(self, request: Request) -> dict[str, Any]:
        config = request.config
        extensions = dict(config.extensions or {})
        instructions = str(extensions.get("instructions") or "").strip()
        # The backend rejects sampling and length controls, so only the
        # reasoning dial and the accepted provider options are forwarded.
        wire_request = replace(
            request,
            config=Config(
                reasoning=config.reasoning,
                extensions={
                    key: extensions[key]
                    for key in _CHATGPT_PASSTHROUGH_EXTENSIONS
                    if extensions.get(key)
                },
            ),
        )
        data = request_to_sdk_kwargs(wire_request, "responses")
        data["instructions"] = (
            instructions
            or str(data.get("instructions") or "").strip()
            or DEFAULT_RESPONSES_INSTRUCTIONS
        )
        if config.seed is not None:
            data["seed"] = config.seed
        data.update(
            # Keep the provider prefix for LiteLLM routing. LiteLLM strips it
            # before sending the model slug to the OpenAI-compatible endpoint.
            model=normalize_chatgpt_model_for_litellm(request.model),
            api_base=self.api_base,
            api_key=self._api_key,
            extra_headers=dict(self.extra_headers),
            stream=True,
            store=False,
            timeout=self.timeout,
            num_retries=0,
        )
        return data

    def complete(self, request: Request) -> Response:
        import litellm

        data = self._arguments(request)
        with litellm_errors(model=request.model):
            stream = litellm.responses(**data)
            payload = drain_litellm_responses_stream(stream)
        return response_value(payload, "responses", request)


def load_openrouter_api_key() -> str:
    return str(resolve_openrouter_api_key() or "").strip()


def resolve_model_api_key(
    *,
    api_base: str,
    api_key: str | None = None,
    api_key_env: str | None = None,
    api_key_override: str | None = None,
) -> str:
    load_project_env()

    explicit_override = str(api_key_override or "").strip()
    if explicit_override:
        return explicit_override

    explicit_key = str(api_key or "").strip()

    env_name = str(api_key_env or "").strip()
    if env_name:
        env_value = resolve_secret_for_env(env_name)
        if env_value:
            return env_value
        if explicit_key:
            return explicit_key
        raise RuntimeError(
            f"Missing model API key in environment variable {env_name!r}."
        )

    if "openrouter.ai" in str(api_base).strip().lower():
        openrouter_key = load_openrouter_api_key()
        if openrouter_key:
            return openrouter_key
        if explicit_key:
            return explicit_key
        return ""

    if explicit_key:
        return explicit_key

    chatgpt_auth = resolve_chatgpt_auth(api_base=api_base)
    if chatgpt_auth is not None:
        return chatgpt_auth.access_token

    return ""


def build_lm(
    *,
    api_base: str,
    model: str,
    api_key: str,
    request_kwargs: dict[str, Any] | None = None,
    lm_transport: str | None = None,
    **extra_kwargs: Any,
) -> dspy.LM:
    resolved_lm_transport = str(lm_transport or "auto").strip().lower() or "auto"
    if resolved_lm_transport not in VALID_LM_TRANSPORTS:
        raise ValueError(f"lm_transport must be one of {sorted(VALID_LM_TRANSPORTS)}.")

    model_name = model if "/" in model else f"openai/{model}"
    resolved_api_key = api_key
    extra_headers = dict(extra_kwargs.pop("extra_headers", {}) or {})
    model_type = extra_kwargs.pop("model_type", "chat")
    use_chatgpt_responses_lm = False

    if is_chatgpt_official_api_base(api_base):
        raise RuntimeError(
            f"{CHATGPT_OFFICIAL_API_BASE!r} is not supported by this Python runtime. "
            f"Use {CHATGPT_CODEX_API_BASE!r} instead."
        )

    if resolved_lm_transport == "chatgpt_responses":
        if not is_chatgpt_api_base(api_base):
            raise ValueError(
                "lm_transport='chatgpt_responses' requires a ChatGPT api_base."
            )
        use_chatgpt_responses_lm = True
        model_type = "responses"

    if is_chatgpt_api_base(api_base):
        model_name = normalize_chatgpt_model_for_litellm(model_name)
        chatgpt_auth = resolve_chatgpt_auth(api_base=api_base, api_key=api_key)
        if chatgpt_auth is not None:
            resolved_api_key = chatgpt_auth.access_token
            default_headers = build_chatgpt_extra_headers(
                api_base=api_base,
                account_id=chatgpt_auth.account_id,
            )
            extra_headers = {**default_headers, **extra_headers}
        use_chatgpt_responses_lm = True
        model_type = "responses"

    kwargs: dict[str, Any] = {
        "api_base": api_base,
        "api_key": resolved_api_key,
        "cache": False,
    }
    if extra_headers:
        kwargs["extra_headers"] = extra_headers
    if request_kwargs:
        kwargs.update(request_kwargs)
    kwargs.update(extra_kwargs)

    if use_chatgpt_responses_lm:
        # Client settings belong to the engine: DSPy refuses them on an LM
        # that is built around a custom engine.
        engine = ChatGPTResponsesEngine(
            api_base=str(kwargs.pop("api_base")),
            api_key=str(kwargs.pop("api_key")),
            extra_headers=kwargs.pop("extra_headers", None),
            timeout=kwargs.pop("timeout", None),
        )
        kwargs.pop("engine", None)
        return dspy.LM(model_name, model_type=model_type, engine=engine, **kwargs)

    # One engine for every profile: DSPy's default would route some profiles
    # through its native engine and others through LiteLLM, depending on which
    # request options they carry.
    kwargs.setdefault("engine", "litellm")
    return dspy.LM(model_name, model_type=model_type, **kwargs)

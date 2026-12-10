"""Shared LM helpers for the RLM runtime."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import dspy
from dspy.clients._litellm import get_litellm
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
_CHATGPT_PASSTHROUGH_EXTENSIONS = ("text", "instructions")
# Reasoning summaries only a call or a profile asks for; DSPy's own is `auto`.
_NAMED_SUMMARIES = ("concise", "detailed")
# Sampling and length settings the ChatGPT backend rejects. A profile that
# sets one still builds; the setting is not sent.
_CHATGPT_REJECTED_SETTINGS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
)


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
        reasoning_summary: str | None = None,
    ) -> None:
        self.api_base = api_base
        self._api_key = api_key
        self.extra_headers = dict(extra_headers or {})
        self.timeout = timeout
        self.reasoning_summary = reasoning_summary

    def __repr__(self) -> str:
        return f"{type(self).__name__}(api_base={self.api_base!r})"

    def request_as_sent(self, request: Request) -> Request:
        """The request with only the generation options this transport sends.

        The backend rejects sampling and length controls, so only the
        reasoning dial and the accepted provider options are kept. The
        request log reads its options from here.
        """
        config = request.config
        extensions = dict(config.extensions or {})
        reasoning = config.reasoning
        if reasoning is not None and reasoning.summary not in _NAMED_SUMMARIES:
            # DSPy asks for an `auto` summary on every reasoning request that
            # names none. This transport sends one only when the call or the
            # profile names it; a call that names `auto` itself cannot be
            # told apart and gets the profile's.
            reasoning = replace(reasoning, summary=self.reasoning_summary)
        return replace(
            request,
            config=Config(
                reasoning=reasoning,
                extensions={
                    key: extensions[key]
                    for key in _CHATGPT_PASSTHROUGH_EXTENSIONS
                    if extensions.get(key)
                },
            ),
        )

    def _arguments(self, request: Request) -> dict[str, Any]:
        config = request.config
        extensions = dict(config.extensions or {})
        instructions = str(extensions.get("instructions") or "").strip()
        data = request_to_sdk_kwargs(self.request_as_sent(request), "responses")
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
        # LiteLLM as DSPy's own LiteLLM engine loads it, with DSPy's defaults
        # applied: no help banner on stdout for each failed call.
        litellm = get_litellm(feature="the ChatGPT Responses transport")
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


def _send_reasoning_object_as_written(kwargs: dict[str, Any]) -> None:
    """Send a profile's ``reasoning`` object to the provider untouched.

    A profile's ``reasoning`` is the provider's own request field, such as
    OpenRouter's ``{"enabled": true}``. DSPy reads the same key as its effort
    dial and sends ``reasoning_effort`` in its place, which LiteLLM refuses
    for every model it does not list as reasoning-capable. Carried in
    ``extra_body``, the object reaches the request body as the profile wrote
    it, and DSPy handles a signature's reasoning field as it does for a
    profile without the setting: for a model with native reasoning it drops
    the field from the prompt and asks for low effort. An object that turns
    reasoning off keeps the field in the prompt instead, and no effort is
    asked for.

    This covers the settings an LM is built with, on LiteLLM's
    OpenAI-compatible routes. A ``reasoning`` passed to one call is still
    DSPy's effort dial, and an ``extra_body`` passed to one call replaces
    the one built here.
    """

    extra_body = dict(kwargs.get("extra_body") or {})
    if isinstance(kwargs.get("reasoning"), dict):
        extra_body.setdefault("reasoning", kwargs.pop("reasoning"))
        kwargs["extra_body"] = extra_body
    # The object may also have been written under `extra_body` itself.
    sent = extra_body.get("reasoning")
    if isinstance(sent, dict) and (
        sent.get("enabled") is False or sent.get("effort") in ("none", "off")
    ):
        # DSPy reads an effort of None as reasoning switched off: it keeps
        # the reasoning field of a signature and sends no effort of its own.
        kwargs.setdefault("reasoning_effort", None)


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
        # The backend rejects these. For a model name DSPy counts as an
        # OpenAI reasoning model (`gpt-5` names, not `gpt-6`) DSPy would
        # also refuse a sampling or length setting unless it has the one
        # value OpenAI's public API takes.
        for name in _CHATGPT_REJECTED_SETTINGS:
            kwargs.pop(name, None)
        # Client settings belong to the engine: DSPy refuses them on an LM
        # that is built around a custom engine.
        reasoning = kwargs.get("reasoning")
        engine = ChatGPTResponsesEngine(
            api_base=str(kwargs.pop("api_base")),
            api_key=str(kwargs.pop("api_key")),
            extra_headers=kwargs.pop("extra_headers", None),
            timeout=kwargs.pop("timeout", None),
            reasoning_summary=reasoning.get("summary")
            if isinstance(reasoning, dict)
            else None,
        )
        kwargs.pop("engine", None)
        return dspy.LM(model_name, model_type=model_type, engine=engine, **kwargs)

    # One engine for every profile: DSPy's default would route some profiles
    # through its native engine and others through LiteLLM, depending on which
    # request options they carry.
    kwargs.setdefault("engine", "litellm")
    _send_reasoning_object_as_written(kwargs)
    if "max_completion_tokens" in kwargs:
        # DSPy has one token limit, `max_tokens`, and sends it under the name
        # each route takes. For an OpenAI reasoning model it crashes on the
        # other spelling.
        limit = kwargs.pop("max_completion_tokens")
        if kwargs.get("max_tokens") is None:
            kwargs["max_tokens"] = limit
        elif limit is not None and limit != kwargs["max_tokens"]:
            raise ValueError(
                f"max_tokens ({kwargs['max_tokens']}) and max_completion_tokens "
                f"({limit}) are one setting; set one of them."
            )
    return dspy.LM(model_name, model_type=model_type, **kwargs)

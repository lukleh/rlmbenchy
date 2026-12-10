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
from rlmbenchy.litellm_responses import (
    drain_litellm_responses_stream,
    register_chatgpt_litellm_models,
)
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
        register_chatgpt_litellm_models()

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


# Arguments of ``dspy.LM`` that are not request settings. Written under
# ``[lm.request]`` they would change how the LM is built without a word:
# ``provider`` is DSPy's fine-tuning provider, not OpenRouter's routing table.
_NOT_REQUEST_SETTINGS = ("provider", "engine", "async_engine", "model", "model_type")
# A local server takes any key, and DSPy refuses to send none.
_KEYLESS_SERVER_API_KEY = "not-needed"


def build_lm(
    *,
    api_base: str,
    model: str,
    api_key: str,
    request_kwargs: dict[str, Any] | None = None,
    lm_transport: str | None = None,
    **extra_kwargs: Any,
) -> dspy.LM:
    """A ``dspy.LM`` for one profile, its request settings passed as written.

    ``openrouter/...`` is a provider DSPy knows and goes to it as written.
    Any other model is the id of a model on an OpenAI-compatible Chat
    Completions server at ``api_base`` and reaches that server unchanged.
    The ChatGPT subscription backend keeps its own transport.
    """
    resolved_lm_transport = str(lm_transport or "auto").strip().lower() or "auto"
    if resolved_lm_transport not in VALID_LM_TRANSPORTS:
        raise ValueError(f"lm_transport must be one of {sorted(VALID_LM_TRANSPORTS)}.")

    if is_chatgpt_official_api_base(api_base):
        raise RuntimeError(
            f"{CHATGPT_OFFICIAL_API_BASE!r} is not supported by this Python runtime. "
            f"Use {CHATGPT_CODEX_API_BASE!r} instead."
        )

    if is_chatgpt_api_base(api_base):
        return _build_chatgpt_lm(
            api_base=api_base,
            model=model,
            api_key=api_key,
            request_kwargs=request_kwargs,
            **extra_kwargs,
        )
    if resolved_lm_transport == "chatgpt_responses":
        raise ValueError(
            "lm_transport='chatgpt_responses' requires a ChatGPT api_base."
        )

    misplaced = [
        name for name in _NOT_REQUEST_SETTINGS if name in (request_kwargs or {})
    ]
    if misplaced:
        raise ValueError(
            f"lm.request.{misplaced[0]} is not a request setting: `dspy.LM` reads "
            "it as an argument of its own and would not send it."
        )
    kwargs: dict[str, Any] = {
        "api_base": api_base,
        "cache": False,
        **(request_kwargs or {}),
        **extra_kwargs,
        # DSPy's native engine and nothing else: a setting it cannot send is
        # refused by name on the first call, never handed to LiteLLM.
        "engine": "lm15",
    }
    if model.startswith("openrouter/"):
        # A provider DSPy knows: the model goes to it as written. Without a
        # key DSPy names the environment variable it looked in.
        if api_key:
            kwargs["api_key"] = api_key
        return dspy.LM(model, **kwargs)
    # The `openai/` prefix is DSPy's name for the Chat Completions wire; what
    # follows it is the provider's own model id.
    kwargs["model_type"] = "chat"
    return dspy.LM(
        f"openai/{model}", api_key=api_key or _KEYLESS_SERVER_API_KEY, **kwargs
    )


def _build_chatgpt_lm(
    *,
    api_base: str,
    model: str,
    api_key: str,
    request_kwargs: dict[str, Any] | None,
    **extra_kwargs: Any,
) -> dspy.LM:
    extra_headers = dict(extra_kwargs.pop("extra_headers", {}) or {})
    extra_kwargs.pop("model_type", None)
    model_name = normalize_chatgpt_model_for_litellm(
        model if "/" in model else f"openai/{model}"
    )
    resolved_api_key = api_key
    chatgpt_auth = resolve_chatgpt_auth(api_base=api_base, api_key=api_key)
    if chatgpt_auth is not None:
        resolved_api_key = chatgpt_auth.access_token
        default_headers = build_chatgpt_extra_headers(
            api_base=api_base,
            account_id=chatgpt_auth.account_id,
        )
        extra_headers = {**default_headers, **extra_headers}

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
    return dspy.LM(model_name, model_type="responses", engine=engine, **kwargs)

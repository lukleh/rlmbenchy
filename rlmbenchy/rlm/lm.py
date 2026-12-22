"""Shared LM helpers for the RLM runtime."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

import dspy
from dspy.clients.backend_selection import select_backend
from dspy.clients.engines.lm15_engine import LM15Engine
from dspy.clients.requests import build_request
from dspy.lm15 import RouterConfig

from rlmbenchy.lm_config import (
    check_request_settings,
    is_subscription_model,
    refuse_earlier_chatgpt_profile,
)
from rlmbenchy.runtime_config import (
    load_project_env,
    resolve_openrouter_api_key,
    resolve_secret_for_env,
)

# Settings that name the host a request goes to.
_API_BASE_SETTINGS = ("api_base", "base_url")


def _refuse_subscription_api_base(model: str, settings: dict[str, Any]) -> None:
    """Refuse to point the ChatGPT subscription route at another host.

    DSPy sends the subscription token of ``~/.codex/auth.json`` to whatever
    address the LM or the call names.
    """
    named = [name for name in _API_BASE_SETTINGS if settings.get(name)]
    if named:
        raise ValueError(
            f"{model!r} takes no {named[0]}: DSPy would send the ChatGPT "
            f"subscription token to {settings[named[0]]!r}. Remove the setting; "
            "the route has one fixed address."
        )
    # With no address on the LM or the call, DSPy reads one from the
    # environment, under the model's prefix in capitals.
    prefix = model.split("/", 1)[0].split(":", 1)[0].upper()
    for variable in (f"{prefix}_API_BASE", f"{prefix}_BASE_URL"):
        if os.environ.get(variable):
            raise ValueError(
                f"{model!r} cannot run while the environment variable {variable} "
                "is set: DSPy would send the ChatGPT subscription token to the "
                "address it names. Unset it; the route has one fixed address."
            )


def _has_no_usage(response: Any) -> bool:
    usage = getattr(response, "usage", None)
    return usage is None or (
        usage.input_tokens is None
        and usage.output_tokens is None
        and usage.total_tokens is None
    )


def _refuse_subscription_stop(model: str, stop: Any) -> None:
    """Refuse a ``stop`` sequence on the ChatGPT subscription route.

    The Responses API has no such setting. DSPy closes the stream at the
    sequence, before the usage record, and the answer then looks the same as
    one the backend failed halfway.
    """
    if stop:
        raise ValueError(
            f"{model!r} takes no stop sequence: DSPy would cut the answer itself, "
            "and it could not be told from a failed response."
        )


def _has_no_choices(response: Any) -> bool:
    """Whether a Chat Completions body came back without any choice."""
    body = getattr(response, "provider_data", None)
    if not isinstance(body, dict) or body.get("choices"):
        return False
    return not any(
        getattr(part, "text", None) or part.type == "tool_call"
        for part in response.message.parts
    )


class ProfileLM(dspy.LM):
    """The ``dspy.LM`` of every profile, with the checks DSPy lacks.

    The request, the engine and the reading of the Codex login are DSPy's own.
    This class refuses to send the ChatGPT subscription token to another
    address, and fails a call whose response is an error DSPy reads as an
    empty answer. The checks go by the model of the LM at the time of the
    call, so they hold for a copy made with another model too.
    """

    @property
    def logged_model(self) -> str:
        """The model id for logs, without the routing prefix `build_lm` adds.

        `openai/` names the wire format of a server, not who runs the model.
        An id without a vendor part keeps the prefix.
        """
        served = self.model.removeprefix("openai/")
        return served if "/" in served else self.model

    def __call__(self, prompt: Any = None, **options: Any) -> Any:
        self._check_subscription_call(prompt, options)
        return super().__call__(prompt, **options)

    async def acall(self, prompt: Any = None, **options: Any) -> Any:
        self._check_subscription_call(prompt, options)
        return await super().acall(prompt, **options)

    def _check_subscription_call(self, prompt: Any, options: dict[str, Any]) -> None:
        if not is_subscription_model(self.model):
            return
        settings = {**self.kwargs, **options}
        _refuse_subscription_api_base(self.model, settings)
        # An adapter hands over a finished request, which has its own settings.
        request = options.get("request", prompt)
        config = getattr(request, "config", None)
        _refuse_subscription_stop(
            self.model, settings.get("stop") or getattr(config, "stop", None)
        )

    def update_history(self, entry: dict[str, Any]) -> None:
        """Record the call, then fail it when the response is no answer.

        On the subscription route DSPy 3.5.0 reads a stream that ends in
        ``response.failed`` as a finished answer: the text so far, usually
        none, and an empty usage record. A completed response reports its
        tokens. On a Chat Completions route it reads a body without
        ``choices`` as an empty answer. DSPy calls this hook once for every
        call, before the call returns and inside its callbacks, so the
        failure is logged as the error of that call. By then DSPy's retries
        are over: ``num_retries`` does not cover these failures. The hook is
        not called while ``dspy.settings.disable_history`` is set.
        """
        super().update_history(entry)
        responses = entry.get("response")
        # One response, or all the candidates of an `n > 1` call.
        if not isinstance(responses, (list, tuple)):
            responses = [responses]
        if is_subscription_model(self.model):
            if any(_has_no_usage(response) for response in responses):
                raise dspy.LMProviderError(
                    "The ChatGPT backend ended the response without a usage record, "
                    "which is how DSPy 3.5.0 returns a failed response "
                    "(`response.failed`). The reason is not available.",
                    model=self.model,
                    provider="openai-codex",
                )
        elif any(_has_no_choices(response) for response in responses):
            raise dspy.LMServerError(
                "The provider answered without any choices, which DSPy 3.5.0 "
                "returns as an empty answer.",
                model=self.model,
            )


def refuse_unsendable_settings(lm: dspy.LM) -> None:
    """Raise what DSPy would raise on the first call, without a request.

    A sub-model's first call is made from the main model's code, which can
    catch the error and carry on without the sub-model.
    """
    request = build_request(lm, "settings check")
    select_backend(lm, request=request)
    engine = LM15Engine(RouterConfig(env={}), model_type=lm.model_type)
    try:
        engine.plan(request)
    finally:
        engine.close()


def _is_openrouter_address(api_base: str | None) -> bool:
    address = str(api_base or "").strip().lower()
    host = urlsplit(address if "://" in address else f"//{address}").hostname or ""
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def load_openrouter_api_key() -> str:
    return str(resolve_openrouter_api_key() or "").strip()


def resolve_model_api_key(
    *,
    api_base: str | None,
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

    if _is_openrouter_address(api_base):
        openrouter_key = load_openrouter_api_key()
        if openrouter_key:
            return openrouter_key
        if explicit_key:
            return explicit_key
        return ""

    return explicit_key


# A local server takes any key, and DSPy refuses to send none.
_KEYLESS_SERVER_API_KEY = "not-needed"


def build_lm(
    *,
    api_base: str | None,
    model: str,
    api_key: str,
    request_kwargs: dict[str, Any] | None = None,
    **extra_kwargs: Any,
) -> dspy.LM:
    """A ``dspy.LM`` for one profile, its request settings passed as written.

    ``openrouter/...`` is a provider DSPy knows and goes to it as written.
    ``openai-codex:...`` is DSPy's route to the ChatGPT subscription backend
    and goes to it as written, with no ``api_base`` and no key: DSPy reads
    the Codex login itself.
    Any other model is the id of a model on an OpenAI-compatible Chat
    Completions server at ``api_base`` and reaches that server unchanged.
    """
    refuse_earlier_chatgpt_profile(model, api_base)
    if is_subscription_model(model):
        named = {"api_base": api_base}
        for settings in (named, request_kwargs or {}, extra_kwargs):
            _refuse_subscription_api_base(model, settings)
            _refuse_subscription_stop(model, settings.get("stop"))
    kwargs: dict[str, Any] = {
        "cache": False,
        **check_request_settings(request_kwargs or {}),
        **extra_kwargs,
        # DSPy's native engine and nothing else: a setting it cannot send is
        # refused by name on the first call, never handed to another engine.
        "engine": "lm15",
    }
    if is_subscription_model(model):
        if api_key or kwargs.get("api_key"):
            raise ValueError(
                f"{model!r} takes no API key: DSPy reads the Codex login in "
                "`~/.codex/auth.json` and ignores a key it is given."
            )
        return ProfileLM(model, **kwargs)
    if api_base:
        kwargs.setdefault("api_base", api_base)
    if model.startswith("openrouter/"):
        # A provider DSPy knows: the model goes to it as written. Without a
        # key DSPy names the environment variable it looked in.
        if api_key:
            kwargs["api_key"] = api_key
        address = kwargs.get("api_base")
        if (
            address
            and not kwargs.get("api_key")
            and not _is_openrouter_address(address)
        ):
            raise ValueError(
                f"{model!r} at {address!r} needs a key of its own: DSPy would send "
                "OPENROUTER_API_KEY to that address. Set lm.api_key or "
                'lm.api_key_env; api_key_env = "OPENROUTER_API_KEY" sends that '
                "key there on purpose."
            )
        return ProfileLM(model, **kwargs)
    if not kwargs.get("api_base"):
        raise ValueError(
            f"{model!r} needs an api_base: it is read as the id of a model on an "
            "OpenAI-compatible server."
        )
    # The `openai/` prefix is DSPy's name for the Chat Completions wire; what
    # follows it is the provider's own model id.
    kwargs["model_type"] = "chat"
    return ProfileLM(
        f"openai/{model}", api_key=api_key or _KEYLESS_SERVER_API_KEY, **kwargs
    )

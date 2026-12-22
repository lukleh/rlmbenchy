"""Shared LM helpers for the RLM runtime."""

from __future__ import annotations

import os
from typing import Any

import dspy

from rlmbenchy.lm_config import is_subscription_model, refuse_earlier_chatgpt_profile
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


class SubscriptionLM(dspy.LM):
    """``dspy.LM`` on the ``openai-codex`` route, with two checks DSPy lacks.

    The route is DSPy's own: its engine, its reading of the Codex login, its
    request. This class only refuses an ``api_base`` and fails a call whose
    response carries no usage record.
    """

    def __call__(self, prompt: Any = None, **options: Any) -> Any:
        _refuse_subscription_api_base(self.model, {**self.kwargs, **options})
        return super().__call__(prompt, **options)

    async def acall(self, prompt: Any = None, **options: Any) -> Any:
        _refuse_subscription_api_base(self.model, {**self.kwargs, **options})
        return await super().acall(prompt, **options)

    def update_history(self, entry: dict[str, Any]) -> None:
        """Record the call, then fail it when the backend reported no usage.

        DSPy 3.5.0 reads a stream that ends in ``response.failed`` as a
        finished answer: the text so far, usually none, and an empty usage
        record. A completed response always reports its tokens. DSPy calls
        this hook once for every call, before the call returns and inside
        its callbacks, so the failure is logged as the error of that call.
        It is not called while ``dspy.settings.disable_history`` is set.
        """
        super().update_history(entry)
        responses = entry.get("response")
        # One response, or all the candidates of an `n > 1` call.
        if not isinstance(responses, (list, tuple)):
            responses = [responses]
        if any(_has_no_usage(response) for response in responses):
            raise dspy.LMProviderError(
                "The ChatGPT backend ended the response without a usage record, "
                "which is how DSPy 3.5.0 returns a failed response "
                "(`response.failed`). The reason is not available.",
                model=self.model,
                provider="openai-codex",
            )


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

    if "openrouter.ai" in str(api_base or "").strip().lower():
        openrouter_key = load_openrouter_api_key()
        if openrouter_key:
            return openrouter_key
        if explicit_key:
            return explicit_key
        return ""

    return explicit_key


# Arguments of ``dspy.LM`` that are not request settings. Written under
# ``[lm.request]`` they would change how the LM is built without a word:
# ``provider`` is DSPy's fine-tuning provider, not OpenRouter's routing table.
# ``cache`` would turn DSPy's response cache on; runs are made with it off
# (see SECURITY.md).
_NOT_REQUEST_SETTINGS = (
    "provider",
    "engine",
    "async_engine",
    "model",
    "model_type",
    "cache",
)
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
    misplaced = [
        name for name in _NOT_REQUEST_SETTINGS if name in (request_kwargs or {})
    ]
    if misplaced:
        raise ValueError(
            f"lm.request.{misplaced[0]} is not a request setting: `dspy.LM` reads "
            "it as an argument of its own and would not send it."
        )
    refuse_earlier_chatgpt_profile(model, api_base)
    kwargs: dict[str, Any] = {
        "cache": False,
        **(request_kwargs or {}),
        **extra_kwargs,
        # DSPy's native engine and nothing else: a setting it cannot send is
        # refused by name on the first call, never handed to another engine.
        "engine": "lm15",
    }
    if is_subscription_model(model):
        _refuse_subscription_api_base(model, {"api_base": api_base})
        _refuse_subscription_api_base(model, kwargs)
        if api_key or kwargs.get("api_key"):
            raise ValueError(
                f"{model!r} takes no API key: DSPy reads the Codex login in "
                "`~/.codex/auth.json` and ignores a key it is given."
            )
        return SubscriptionLM(model, **kwargs)
    if api_base:
        kwargs.setdefault("api_base", api_base)
    if model.startswith("openrouter/"):
        # A provider DSPy knows: the model goes to it as written. Without a
        # key DSPy names the environment variable it looked in.
        if api_key:
            kwargs["api_key"] = api_key
        return dspy.LM(model, **kwargs)
    if not kwargs.get("api_base"):
        raise ValueError(
            f"{model!r} needs an api_base: it is read as the id of a model on an "
            "OpenAI-compatible server."
        )
    # The `openai/` prefix is DSPy's name for the Chat Completions wire; what
    # follows it is the provider's own model id.
    kwargs["model_type"] = "chat"
    return dspy.LM(
        f"openai/{model}", api_key=api_key or _KEYLESS_SERVER_API_KEY, **kwargs
    )

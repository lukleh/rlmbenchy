"""Shared helpers for bundled LM profile tests."""

from __future__ import annotations

import contextlib
import signal
import socket
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import dspy
import pytest

from rlmbenchy.lm_config import is_subscription_model
from rlmbenchy.logger.otel import domain_events_from_otel_records
from rlmbenchy.logger.rlm_logger import RLMLogger
from rlmbenchy.rlm._response_extraction import extract_message
from rlmbenchy.rlm.lm import build_lm
from rlmbenchy.rlm.runtime import LMLoggingCallback, build_adapter
from rlmbenchy.runtime_config import (
    BUNDLED_LM_PROFILES_DIR,
    load_project_env,
    resolve_openrouter_api_key,
    resolve_secret_for_env,
)
from rlmbenchy.workbench.config import LMProfile, load_lm_profile

PROFILE_PATHS = tuple(sorted(BUNDLED_LM_PROFILES_DIR.glob("*.toml")))
PROFILE_PARAMS = [pytest.param(path, id=path.stem) for path in PROFILE_PATHS]
SMOKE_PROMPT = "Reply with exactly this text and no extra words: rlmbenchy-ok"
MAX_PREVIEW_CHARS = 800
LIVE_CALL_CLIENT_TIMEOUT_S = 20
LIVE_CALL_HARD_TIMEOUT_S = 45
LIVE_CALL_MAX_TOKENS = 128
# A parsed answer comes after the model's hidden reasoning, which the limit
# counts. The Qwen thinking profiles spend about 2000 tokens on it.
LIVE_JSON_CALL_MAX_TOKENS = 6000
LIVE_JSON_CALL_CLIENT_TIMEOUT_S = 120
LIVE_JSON_CALL_HARD_TIMEOUT_S = 150


def load_bundled_profile(filename: str) -> LMProfile:
    return load_lm_profile(BUNDLED_LM_PROFILES_DIR / filename)


def assert_profile_identity(
    profile: LMProfile,
    *,
    api_base: str | None,
    model: str,
    api_key_env: str | None = None,
) -> None:
    assert profile.api_base == api_base
    assert profile.model == model
    assert profile.api_key_env == api_key_env


def assert_profile_request(
    profile: LMProfile, expected_request: dict[str, Any]
) -> None:
    assert profile.request_kwargs == expected_request


def assert_profile_parses(profile: LMProfile) -> None:
    assert profile.model
    # A ChatGPT subscription model has one fixed address and names none.
    assert bool(profile.api_base) != is_subscription_model(profile.model)


def runtime_context(lm: dspy.LM) -> Any:
    """DSPy settings a task run uses: the LM and the default adapter mode."""

    return dspy.context(lm=lm, adapter=build_adapter("auto"))


def last_provider_reasoning(lm: dspy.LM) -> str:
    """The reasoning the provider returned next to the LM's latest answer.
    Empty when it returned none."""

    assert lm.history, "LM history should contain at least one entry after a call"
    message = extract_message(lm.history[-1].get("response")) or {}
    return str(message.get("reasoning_content") or "")


def _is_loopback_endpoint(api_base: str) -> bool:
    parsed = urlparse(api_base)
    return parsed.hostname in {"127.0.0.1", "localhost", "::1"}


def _skip_if_loopback_endpoint_is_unavailable(
    api_base: str,
    *,
    pytest_config: pytest.Config | None = None,
) -> None:
    parsed = urlparse(api_base)
    host = parsed.hostname
    if not host:
        return
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return
    except OSError as exc:
        _emit_live_line(
            pytest_config,
            f"[live_llm] skip: local LM endpoint {api_base!r} is not reachable: {exc}",
        )
        pytest.skip(f"local LM endpoint {api_base!r} is not reachable: {exc}")


def _emit_live_line(config: pytest.Config | None, message: str) -> None:
    capture_manager = (
        config.pluginmanager.get_plugin("capturemanager")
        if config is not None
        else None
    )
    if capture_manager is None:
        sys.__stdout__.write(f"{message}\n")
        sys.__stdout__.flush()
        return

    capture_manager.suspend_global_capture(in_=False)
    try:
        sys.__stdout__.write(f"{message}\n")
        sys.__stdout__.flush()
    finally:
        capture_manager.resume_global_capture()


def _preview_text(value: str, *, max_chars: int = MAX_PREVIEW_CHARS) -> str:
    normalized = " ".join(str(value or "").split())
    if len(normalized) <= max_chars:
        return normalized
    return f"{normalized[:max_chars]}..."


def _resolve_api_key_or_skip(
    profile: LMProfile,
    *,
    pytest_config: pytest.Config | None = None,
) -> str:
    if is_subscription_model(profile.model):
        # DSPy reads the Codex login itself. Only its presence is checked.
        if not (Path.home() / ".codex" / "auth.json").is_file():
            message = "no Codex login: run `codex login` (file-backed) first"
            _emit_live_line(pytest_config, f"[live_llm] skip: {message}")
            pytest.skip(message)
        return ""

    load_project_env()

    explicit_key = str(profile.api_key or "").strip()
    if profile.api_key_env:
        api_key = resolve_secret_for_env(profile.api_key_env, explicit=profile.api_key)
        if api_key:
            return api_key
        message = (
            f"Missing model API key in environment variable {profile.api_key_env!r}."
        )
        _emit_live_line(pytest_config, f"[live_llm] skip: {message}")
        pytest.skip(message)

    if "openrouter.ai" in str(profile.api_base or "").lower():
        api_key = resolve_openrouter_api_key(profile.api_key)
        if api_key:
            return api_key
        _emit_live_line(
            pytest_config,
            "[live_llm] skip: OPENROUTER_API_KEY not set (env or project .env)",
        )
        pytest.skip("OPENROUTER_API_KEY not set (env or project .env)")

    return explicit_key


def _extract_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        chunks: list[str] = []
        for key in ("text", "content", "answer", "reasoning", "reasoning_content"):
            nested = value.get(key)
            if isinstance(nested, str) and nested.strip():
                chunks.append(nested)
        return "\n".join(chunks)
    if isinstance(value, list):
        return "\n".join(_extract_text(item) for item in value)
    return str(value or "")


@contextlib.contextmanager
def live_call_deadline(seconds: int, message: str) -> Iterator[None]:
    can_use_alarm = (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
    )
    if not can_use_alarm:
        yield
        return

    def _raise_timeout(signum: int, frame: Any) -> None:
        del signum, frame
        raise TimeoutError(message)

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


class _SmokeAnswer(dspy.Signature):
    """Follow the instruction."""

    instruction: str = dspy.InputField()
    answer: str = dspy.OutputField()


def _live_lm(
    profile: LMProfile,
    *,
    profile_name: str | None,
    pytest_config: pytest.Config | None,
    client_timeout: int = LIVE_CALL_CLIENT_TIMEOUT_S,
) -> dspy.LM:
    """The profile's LM for one live call; skips when it cannot be reached."""

    display_name = profile_name or profile.model
    _emit_live_line(pytest_config, f"[live_llm] profile: {display_name}")
    _emit_live_line(pytest_config, f"[live_llm] endpoint: {profile.api_base}")
    _emit_live_line(pytest_config, f"[live_llm] model: {profile.model}")
    _emit_live_line(pytest_config, f"[live_llm] request: {profile.request_kwargs!r}")
    _emit_live_line(pytest_config, f"[live_llm] input: {SMOKE_PROMPT!r}")

    if profile.api_base and _is_loopback_endpoint(profile.api_base):
        _skip_if_loopback_endpoint_is_unavailable(
            profile.api_base,
            pytest_config=pytest_config,
        )

    api_key = _resolve_api_key_or_skip(profile, pytest_config=pytest_config)

    return build_lm(
        api_base=profile.api_base,
        model=profile.model,
        api_key=api_key,
        request_kwargs=profile.request_kwargs,
        timeout=client_timeout,
        num_retries=0,
    )


def _token_limit(profile: LMProfile, max_tokens: int) -> dict[str, Any]:
    """The call options that cap a live call. The ChatGPT subscription route
    has no output cap, and DSPy refuses one."""

    return {} if is_subscription_model(profile.model) else {"max_tokens": max_tokens}


def _live_call(
    call: Callable[[], Any],
    *,
    max_tokens: int,
    pytest_config: pytest.Config | None,
    client_timeout: int = LIVE_CALL_CLIENT_TIMEOUT_S,
    hard_timeout: int = LIVE_CALL_HARD_TIMEOUT_S,
) -> tuple[Any, dict[str, Any]]:
    """Run one live call. Returns its result and the `stats` the run log
    holds for the model's response."""

    _emit_live_line(
        pytest_config,
        "[live_llm] calling endpoint: "
        f"client_timeout={client_timeout}s "
        f"hard_timeout={hard_timeout}s "
        f"max_tokens={max_tokens} retries=0",
    )
    records: list[dict[str, Any]] = []
    callback = LMLoggingCallback(
        logger=RLMLogger(log_dir=None, on_event=records.append)
    )
    try:
        with (
            live_call_deadline(
                hard_timeout,
                f"live LM profile smoke timed out after {hard_timeout}s",
            ),
            dspy.context(callbacks=[callback]),
        ):
            result = call()
    except TimeoutError as exc:
        _emit_live_line(pytest_config, f"[live_llm] fail: {exc}")
        pytest.fail(str(exc))
    except Exception as exc:
        _emit_live_line(
            pytest_config,
            f"[live_llm] fail: {type(exc).__name__}: {exc}",
        )
        raise

    stats: dict[str, Any] = {}
    for event in domain_events_from_otel_records(records):
        if event.get("event_type") == "llm.response":
            stats = dict(event.get("stats") or {})
    _emit_live_line(pytest_config, f"[live_llm] logged stats: {stats!r}")
    return result, stats


def run_live_profile_smoke(
    profile: LMProfile,
    *,
    profile_name: str | None = None,
    pytest_config: pytest.Config | None = None,
) -> None:
    lm = _live_lm(profile, profile_name=profile_name, pytest_config=pytest_config)

    outputs, stats = _live_call(
        lambda: lm(SMOKE_PROMPT, **_token_limit(profile, LIVE_CALL_MAX_TOKENS)),
        max_tokens=LIVE_CALL_MAX_TOKENS,
        pytest_config=pytest_config,
    )

    rendered = _extract_text(outputs).strip()

    _emit_live_line(
        pytest_config,
        f"[live_llm] output: {_preview_text(rendered)!r}",
    )

    assert "rlmbenchy-ok" in rendered.lower()
    # The run log reads token counts out of the provider's own response.
    assert stats.get("prompt_tokens"), "run log holds no prompt token count"
    assert stats.get("generated_tokens"), "run log holds no output token count"


def run_live_profile_json_smoke(
    profile: LMProfile,
    *,
    profile_name: str | None = None,
    pytest_config: pytest.Config | None = None,
) -> None:
    """One real call in JSON adapter mode, which a run in `auto` mode falls
    back to. DSPy asks these providers for no response format: the prompt
    alone says the answer is a JSON object."""

    lm = _live_lm(
        profile,
        profile_name=profile_name,
        pytest_config=pytest_config,
        client_timeout=LIVE_JSON_CALL_CLIENT_TIMEOUT_S,
    )

    def _predict() -> dspy.Prediction:
        with dspy.context(lm=lm, adapter=build_adapter("json")):
            return dspy.Predict(_SmokeAnswer)(
                instruction=SMOKE_PROMPT,
                config=_token_limit(profile, LIVE_JSON_CALL_MAX_TOKENS),
            )

    prediction, _stats = _live_call(
        _predict,
        max_tokens=LIVE_JSON_CALL_MAX_TOKENS,
        pytest_config=pytest_config,
        client_timeout=LIVE_JSON_CALL_CLIENT_TIMEOUT_S,
        hard_timeout=LIVE_JSON_CALL_HARD_TIMEOUT_S,
    )

    _emit_live_line(
        pytest_config,
        f"[live_llm] output: {_preview_text(str(prediction.answer))!r}",
    )

    assert "rlmbenchy-ok" in str(prediction.answer).lower()

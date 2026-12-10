"""Characterize the ``_high`` OpenRouter gpt-oss-20b profile.

Layer A (always runs): parses the TOML profile and pins the intended values so
accidental edits surface as test failures.

Layer B (marked ``live_llm``, skipped without an OPENROUTER_API_KEY in either
the environment or the project ``.env``): builds a real ``dspy.LM`` from the
profile, calls ``dspy.Predict`` with a signature whose outputs are
``reasoning: str`` and ``code: str`` on a challenging combinatorics problem,
and verifies that OpenRouter returns the model's own reasoning next to the
answer (driven by ``reasoning = { effort = "high" }``).
"""

from __future__ import annotations

import dspy
import pytest

from rlmbenchy.rlm.lm import build_lm, resolve_model_api_key
from rlmbenchy.runtime_config import (
    BUNDLED_LM_PROFILES_DIR,
    resolve_openrouter_api_key,
)
from rlmbenchy.workbench.config import LMProfile, load_lm_profile
from tests.lm_profile_checks import last_provider_reasoning, runtime_context

PROFILE_PATH = BUNDLED_LM_PROFILES_DIR / "model-openrouter-openai-gpt-oss-20b_high.toml"

TILING_PROBLEM = (
    "Count the number of distinct ways to tile a 4x10 rectangle using 1x2 "
    "dominoes (each domino placed horizontally or vertically, every cell "
    "covered exactly once). Output just the integer count."
)


# ---------------------------------------------------------------------------
# Layer A — static profile assertions (no network)
# ---------------------------------------------------------------------------


@pytest.fixture
def profile() -> LMProfile:
    return load_lm_profile(PROFILE_PATH)


def test_profile_identity(profile: LMProfile) -> None:
    assert profile.model == "openrouter/openai/gpt-oss-20b"
    assert profile.api_base == "https://openrouter.ai/api/v1"
    assert profile.request_kwargs["temperature"] == 1.0
    assert profile.request_kwargs["top_p"] == 1.0


def test_profile_asks_for_high_reasoning_effort(profile: LMProfile) -> None:
    assert profile.request_kwargs == {
        "temperature": 1.0,
        "top_p": 1.0,
        "reasoning": {"effort": "high"},
    }


# ---------------------------------------------------------------------------
# Layer B — live LM characterization (opt-in, hits OpenRouter)
# ---------------------------------------------------------------------------


class _ReasoningCodeSig(dspy.Signature):
    """Given a problem, write Python code that solves it and prints the answer."""

    task: str = dspy.InputField(desc="The problem to solve")
    reasoning: str = dspy.OutputField()
    code: str = dspy.OutputField(
        desc=(
            "Python code that solves the task. "
            "Use markdown code block format: ```python\\n<code>\\n```"
        )
    )


def _build_lm_from_profile(profile: LMProfile) -> dspy.LM:
    api_key = resolve_model_api_key(
        api_base=profile.api_base,
        api_key=profile.api_key,
        api_key_env=profile.api_key_env,
    )
    return build_lm(
        api_base=profile.api_base,
        model=profile.model,
        api_key=api_key,
        request_kwargs=profile.request_kwargs,
        lm_transport=profile.lm_transport,
    )


@pytest.mark.live_llm
@pytest.mark.skipif(
    not resolve_openrouter_api_key(),
    reason="OPENROUTER_API_KEY not set (env or project .env)",
)
def test_high_surfaces_provider_reasoning_channel(
    profile: LMProfile,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lm = _build_lm_from_profile(profile)

    with runtime_context(lm):
        pred = dspy.Predict(_ReasoningCodeSig)(task=TILING_PROBLEM)

    channel = last_provider_reasoning(lm)

    with capsys.disabled():
        print("\n=== _high — provider reasoning channel (first 400 chars) ===")
        print(repr(channel[:400]))
        print("=== _high — pred.reasoning (first 400 chars) ===")
        print(repr(str(pred.reasoning)[:400]))
        print(f"=== channel length: {len(channel)} chars ===")

    assert channel, (
        "expected _high profile to surface a reasoning channel "
        "(driven by reasoning.effort=high)"
    )

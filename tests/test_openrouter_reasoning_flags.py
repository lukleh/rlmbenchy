"""Empirically characterize the reasoning effort the ``_high`` gpt-oss-20b
profile sets.

``reasoning = { effort = ... }`` reaches OpenRouter as its ``reasoning``
object. Per OpenRouter docs the levels ``xhigh|high|medium|low|minimal``
allocate 95/80/50/20/10 % of tokens to reasoning. We test that the reasoning
OpenRouter returns grows with the effort.

The test is ``live_llm``-marked and skips when no OpenRouter key is available.
It runs against ``openrouter/openai/gpt-oss-20b`` on a fixed tiling prompt so
results are comparable across runs. Temperature is 1.0 (the OpenAI-recommended
value for gpt-oss), so the assertion compares *orders of magnitude* and
*presence*, not exact lengths.
"""

from __future__ import annotations

import dspy
import pytest

from rlmbenchy.rlm.lm import build_lm
from rlmbenchy.runtime_config import resolve_openrouter_api_key
from tests.lm_profile_checks import last_provider_reasoning, runtime_context

API_BASE = "https://openrouter.ai/api/v1"
MODEL = "openrouter/openai/gpt-oss-20b"
TILING_PROBLEM = (
    "Count the number of distinct ways to tile a 4x10 rectangle using 1x2 "
    "dominoes (each domino placed horizontally or vertically, every cell "
    "covered exactly once). Output just the integer count."
)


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


def _build_lm(effort: str) -> dspy.LM:
    return build_lm(
        api_base=API_BASE,
        model=MODEL,
        api_key=resolve_openrouter_api_key() or "",
        request_kwargs={
            "temperature": 1.0,
            "top_p": 1.0,
            "reasoning": {"effort": effort},
        },
    )


@pytest.mark.live_llm
@pytest.mark.skipif(
    not resolve_openrouter_api_key(),
    reason="OPENROUTER_API_KEY not set (env or project .env)",
)
def test_reasoning_effort_scales_channel_length(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lengths: dict[str, int] = {}
    for effort in ("low", "medium", "high"):
        lm = _build_lm(effort)
        with runtime_context(lm):
            dspy.Predict(_ReasoningCodeSig)(task=TILING_PROBLEM)
        lengths[effort] = len(last_provider_reasoning(lm))

    with capsys.disabled():
        print("\n=== reasoning effort -> reasoning channel length (chars) ===")
        for effort, length in lengths.items():
            print(f"  {effort:>6s}: {length}")

    assert lengths["low"] > 0, "expected some reasoning even at low effort"
    assert lengths["high"] > lengths["low"], (
        f"expected effort=high to produce strictly more reasoning than "
        f"low. low={lengths['low']}, high={lengths['high']}"
    )

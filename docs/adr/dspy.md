# ADR: Depend on DSPy

**Status:** Accepted, 2026-04-19. Updated for DSPy 3.5.1 on 2026-12-26.

## Decision

Keep DSPy, and keep its surface narrow. It supplies adapters that parse model
answers, callbacks around every LM and tool call, REPL primitives, retries and
the LM client. Replacing it with a client of our own would mean rebuilding all
of that, with a new source of bugs in the loop and in the log.

The loop is our own (`rlmbenchy/rlm/rlm.py`), not `dspy.RLM`. Optimizers and
DSPy's evaluation framework are not used.

The cost: library users see DSPy types, and debugging an adapter means reading
DSPy's source. Not done, and not urgent: hide `type[dspy.Signature]` behind
`build_task_signature`, and return a `TaskRunResult` from `RLM.forward`.

Revisit when DSPy drops the `openai-codex` route or the `update_history` hook,
when its pin blocks another upgrade, or when we need something that does not
fit `dspy.LM`.

## Upgrading DSPy

DSPy is pinned to one version. Treat every bump as a review of the surface
below: most of what broke between 3.2.1 and 3.5.0 did not fail loudly. A bump
also brings new model metadata, which can change what a profile sends without
any change in code. `tests/test_lm_profile_wire_requests.py` pins the requests
of every bundled profile, and `tests/test_rlm_runtime.py` the text of a step.

Several imports are not part of DSPy's documented API and can move without
notice:

- `dspy.adapters.utils`, `dspy.primitives.repl_types`,
  `dspy.utils.callback.ACTIVE_CALL_ID`;
- `dspy.clients.requests`, `dspy.clients.backend_selection`,
  `dspy.clients.engines.lm15_engine`, `dspy.clients.call_result`;
- in tests, `dspy._vendor.lm15`: DSPy has no test double for its HTTP
  transport, and it works out the path of the Codex login at import.

`ProfileLM` also relies on undocumented behaviour: `update_history` runs once
for every call, before the call returns and inside the callbacks.
`tests/test_dspy_lm_auth.py` pins how DSPy returns a failed ChatGPT response, so
that a fix there is noticed. The async path (`acall`) has no offline test.

## Choices pinned in our code

- **Engine `lm15`**, DSPy's native one. It refuses a setting it cannot send and
  has no fallback. DSPy's default choice may use LiteLLM where another package
  has installed it. LiteLLM is not a dependency, and a test fails if it comes
  back.
- **An explicit adapter.** `auto` is the chat adapter, which asks again in JSON
  format only when an answer does not parse.
- **`reasoning` is a plain `str` field**, so every model is asked to write it
  and DSPy never puts the provider's hidden reasoning in its place.
- **The `Output (N chars):` line** of each step. DSPy dropped it when its own
  RLM moved to a multi-turn history. That history, and XML as the default
  adapter, are open for a later decision.
- **Token counts as the provider sent them.** DSPy withholds a count that the
  other counts contradict; OpenRouter does return such numbers.

## DSPy behaviour worth knowing

- A failed step is sent once unless the profile sets `num_retries`. One rate
  limit then ends the task with `execution_error`.
- An error inside a 200 response with a numeric code is always
  `LMServerError`, also for a rate limit or a rejected request, and is retried
  as one.
- The XML adapter fails a step that carries a field the signature lacks.
- For a schema with a `bool` output, or a `Literal` of several texts, DSPy hands
  the answer back as data instead of text. A number JSON cannot hold (`1e999`,
  `NaN`) then fails the call with `LMUnexpectedError`, even in a field nobody
  asked for.
- Callbacks end in the reverse of the order they started in.

What DSPy sends for each kind of profile is in the
[LM profile README](../../rlmbenchy/resources/lm_profiles/README.md).

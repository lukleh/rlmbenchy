# ADR: Depend on DSPy

**Status:** Accepted, 2026-04-19. DSPy facts checked with 3.5.1 on 2026-12-26.

## Decision

Keep DSPy, and keep its surface narrow. Its adapters, callbacks, REPL primitives
and LM client would have to be rebuilt otherwise, with a new source of bugs in
the loop and in the log. The loop itself is ours, so that it can be measured and
changed.

The cost: library users see DSPy types, and debugging an adapter means reading
DSPy's source.

LiteLLM was dropped in December 2026. DSPy's native engine reaches every provider
used here, has no fallback that could change a request, and saves the packages
that only LiteLLM needed.

Revisit when DSPy drops the `openai-codex` route, when its version blocks
another upgrade, or when we need something that does not fit `dspy.LM`.

Open for a later decision: XML as the default adapter, the multi-turn history of
DSPy's own RLM, and hiding DSPy types from library users.

## Upgrading DSPy

Treat every new version as a review, not a routine bump. Most of what broke
between 3.2.1 and 3.5.0 did not fail loudly.

1. List the imports from modules that DSPy does not document. They can move or
   change without notice:

   ```bash
   rg "dspy\.(adapters|clients|primitives|utils|_vendor)" rlmbenchy tests
   ```

2. Compare what the bundled profiles send before and after. New model metadata
   in the DSPy wheel can change a request without any change in code.
3. Check that `update_history` still runs once for every call, before the call
   returns and inside the callbacks. DSPy does not promise it, and failed
   ChatGPT responses are detected there. The async path has no offline test.
4. Check the behaviour below and in the
   [LM profile README](../../rlmbenchy/resources/lm_profiles/README.md) again.

## DSPy behaviour that is easy to miss

- An error inside a 200 response with a numeric code is always
  `LMServerError`, also for a rate limit or a rejected request, and is retried
  as one.
- The XML adapter fails a step that carries a field the signature lacks.
- With a JSON schema, a number JSON cannot hold (`1e999`, `NaN`) fails the call
  with `LMUnexpectedError`, even in a field nobody asked for.
- Callbacks end in the reverse of the order they started in.

# ADR — DSPy Dependence

**Status:** Accepted
**Date:** 2026-04-19
**Context:** Phase 7 of `docs/SIMPLIFICATION_PLAN.md`

## Problem

The project imports DSPy across six modules. Before we rework any of those
surfaces, we want to record — once, deliberately — how much DSPy we intend to
carry and why. The alternative to recording this is drift: future cleanup
decisions made per-file without the bigger picture.

## Current DSPy Surface

Where DSPy appears today (updated for DSPy 3.5.1):

- `rlmbenchy/rlm/rlm.py` — `class RLM(dspy.Module)`; uses
  `dspy.Signature`, `dspy.Tool`, and DSPy's REPL primitives
  (`CodeInterpreter`, `FinalOutput`, `REPLHistory`). This is our own loop,
  not `dspy.RLM`; upstream's module has since moved to `dspy.History`.
  The loop still shows its history as one block of text, rendered by
  `_StepEntry`, a small subclass of DSPy's `REPLEntry`.
- `rlmbenchy/rlm/signatures.py` — builds signatures dynamically via
  `dspy.make_signature`, `dspy.InputField`, `dspy.OutputField`.
- `rlmbenchy/rlm/lm.py` — `build_lm()` returns `dspy.LM` instances on
  DSPy's native engine, named explicitly (`engine="lm15"`). Every profile
  gets a `ProfileLM`, a `dspy.LM` subclass that only adds checks: it keeps
  the ChatGPT subscription token from any other address, and fails a call
  whose response is an error DSPy reads as an empty answer. See "Plain DSPy
  for OpenRouter, NVIDIA and local profiles" and "DSPy's built-in route for
  the ChatGPT subscription profiles" below. LiteLLM is not installed; see
  "No LiteLLM dependency".
- `rlmbenchy/rlm/runtime.py` — `build_adapter()` always returns an explicit
  `dspy.ChatAdapter`, `dspy.JSONAdapter`, or `dspy.XMLAdapter`;
  `LMLoggingCallback` implements `dspy.utils.callback.BaseCallback` and
  finds the history entry of each call by the object the call returned.
- `rlmbenchy/rlm/_response_extraction.py` — reads DSPy's canonical
  `dspy.lm15` `Request` and `Response` objects for the telemetry log.
- `rlmbenchy/rlm/executor.py` — wraps callables as `dspy.Tool` and
  consumes `dspy.Prediction`.

There is no monkey-patch on DSPy any more. The step signature's `reasoning`
field is a plain `str`, so every model is asked to write it and DSPy never
swaps it for a provider's native reasoning.

## What We Actually Use

- **Used**: `dspy.Module` (base class for `RLM`), `dspy.Signature`
  (+builder), `dspy.LM` (+a subclass that only adds checks),
  `dspy.Tool`, `dspy.Predict`, `dspy.Prediction`, `dspy.ChatAdapter`,
  `dspy.JSONAdapter`, `dspy.XMLAdapter`, `BaseCallback` (for logging),
  `CodeInterpreter` / `FinalOutput` / `REPLHistory` / `REPLEntry` (REPL
  primitives), `dspy.lm15` request/response types, DSPy's native lm15
  engine (`engine="lm15"`).
- **Not used**: `dspy.RLM`, `dspy.ChainOfThought`, `dspy.ReAct`,
  `dspy.Reasoning`, optimizers/teleprompters, DSPy's evaluate framework,
  DSPy's LiteLLM engine (LiteLLM is not installed), custom engines,
  `dspy.lm15.register_provider`.

## What DSPy Gives Us Cheaply

- **Response caching and retries** on LM calls (via `dspy.LM`).
- **Adapter-based response parsing** (ChatAdapter, JSONAdapter) — a
  non-trivial amount of free handling for structured output extraction
  and JSON-mode fallback.
- **Callback infrastructure** (`BaseCallback`, `ACTIVE_CALL_ID`) that
  `LMLoggingCallback` piggybacks on for telemetry-log hooks around every LM
  and tool call. Recreating this would be a small observability
  framework in its own right.
- **REPL primitives** (`CodeInterpreter`, `FinalOutput`,
  `REPLHistory`, `REPLEntry`) for the RLM loop; these are the shape
  our loop already speaks.

## What We Pay

- Version pin at `dspy==3.5.1` — any DSPy bump must be treated as
  a surface-area review. It also brings new model metadata, which can change
  what a profile sends without any change in code. The 3.2.1 → 3.5.0 bump
  replaced the LM extension point (`forward()` overrides became engines), the
  callback inputs, and the history entries, and most of it did not fail
  loudly.
- Imports from DSPy modules that are not part of its documented API. A
  DSPy bump can move or change any of them without notice:
  - `rlmbenchy/rlm/rlm.py`: `dspy.adapters.utils` (`parse_value`,
    `serialize_for_json`, `translate_field_type`) and
    `dspy.primitives.repl_types` (`REPLEntry`, `REPLHistory`).
  - `rlmbenchy/rlm/runtime.py`: `ACTIVE_CALL_ID` from `dspy.utils.callback`,
    and `build_request`, `CLIENT_KEYS`, `EXECUTION_KEYS` from
    `dspy.clients.requests`, to log the options of a call before it is
    sent.
  - `tests/lm_wire.py`: `dspy._vendor.lm15` (`StdlibTransport`,
    `FakeResponse`). DSPy exports no test double for the native engine's
    HTTP transport, so the offline tests replace it there, in that one
    module.
  - `tests/conftest.py`: `dspy._vendor.lm15.auth.CODEX_CLI_AUTH_PATH`. DSPy
    works out the path of the Codex login at import, so the tests point it
    at a temporary directory there.
  - `rlmbenchy/rlm/lm.py`: `build_request`, `select_backend` and
    `LM15Engine`, to check the settings of a sub-model without a request.
  - `rlmbenchy/rlm/_response_extraction.py`: `response_text` from
    `dspy.clients.call_result`.
- `ProfileLM` leans on one DSPy behaviour that is not documented as a
  contract: `update_history` is called once for every call, before the call
  returns and inside the callbacks. See the section on the ChatGPT route.
- Signature-builder ceremony: callers use `build_task_signature()` which
  returns a `type[dspy.Signature]`; DSPy types leak into
  `build_lm()`'s return type and `RLM`'s public surface. Library users
  see DSPy classes.
- Debugging signature/adapter behavior means reading DSPy source, not
  our own code.
- Choices DSPy would otherwise make for us are pinned in our code so that
  an upgrade cannot change a run silently: the engine (`lm15`), the
  API family (`model_type`) of a Chat Completions server, and the adapter.

## Plain DSPy for OpenRouter, NVIDIA and local profiles

**Date:** 2026-12-10

The OpenRouter, NVIDIA and local profiles no longer go through LiteLLM.
`build_lm` builds a plain `dspy.LM` with `engine="lm15"` and passes the
profile's `[lm.request]` settings as written:

- `openrouter/...` goes to `dspy.LM` as written.
- Any other model with an `api_base` becomes
  `dspy.LM("openai/<model as written>", model_type="chat", api_base=...)`.

`engine="lm15"` is strict: it refuses a setting it cannot send, by name, and
has no fallback engine. There is no custom engine and no registered
provider for these profiles, and nothing of ours between the profile and
DSPy except the argument check below.

What went away with it: the OpenRouter supported-parameter check and its
network request, the move of a profile's `reasoning` table into
`extra_body`, the reasoning-off marker, the merging of `max_tokens` and
`max_completion_tokens`, the LiteLLM response-shape readers in
`_response_extraction.py`, the reconstruction of request options "as sent"
from DSPy's internal conversions, `pricing.md`, and
`scripts/chatgpt_dspy_smoke.py`. `_litellm_bootstrap.py` became
`_model_metadata.py`, which only sets `LITELLM_LOCAL_MODEL_COST_MAP`.

What we still add on top of DSPy for these profiles:

- `build_lm` refuses `provider`, `engine`, `async_engine`, `model` and
  `model_type` under `[lm.request]`. `dspy.LM` takes them as arguments of
  its own without sending anything, so a profile that names OpenRouter's
  `provider` routing would otherwise be silently ignored.
- A server without a key gets a placeholder key, because DSPy refuses an
  empty one.
- `extract_usage` still fills in a token count DSPy withheld from the
  provider's own body, and `extract_cost` reads OpenRouter's `usage.cost`
  from it. DSPy has no cost estimate for these models.

Accepted behaviour changes, also listed in
`rlmbenchy/resources/lm_profiles/README.md`:

- The reasoning of a step is always the `reasoning` field the model wrote.
  For the `gpt-oss` and `qwen3.5` OpenRouter profiles it used to be the
  provider's reasoning, so their results are not comparable with earlier
  runs.
- `top_k` is not sent. DSPy drops it and the log records that under
  `adaptations`.
- Reasoning is requested with an explicit effort, not `enabled = true`.
- `chat_template_kwargs` (NVIDIA) and `reasoning_format` (local llama.cpp)
  cannot be sent.
- No `response_format` in `json` adapter mode.
- No price-list cost estimate.
- The log lists request options under DSPy's names, not the provider's, and
  `finish_reason` is DSPy's.
- A token limit reaches OpenRouter as `max_tokens` again, and any other
  server, NVIDIA included, as `max_completion_tokens`.

## DSPy's built-in route for the ChatGPT subscription profiles

**Date:** 2026-12-10

The five ChatGPT profiles are `model = "openai-codex:gpt-6.2-sol"` with a
reasoning effort, and `build_lm` hands them to DSPy as written.
`ChatGPTResponsesEngine`, `chatgpt_auth.py`, `litellm_responses.py`, the
`transport` profile key and `lm_transport` are gone, and with them the
last call into LiteLLM and the last import of a private DSPy module in
`rlmbenchy/`.

What DSPy now owns, and how it differs from our transport:

- Credentials. DSPy reads `~/.codex/auth.json` itself. When the access
  token is within five minutes of expiry it refreshes the token, rewrites
  the file, and holds a lock under `~/.cache/lm15/locks` meanwhile. Our
  transport only read the file. `$CODEX_HOME` and a supplied key are
  ignored.
- The request. DSPy adds `summary: "auto"` to the reasoning object, sends
  `originator: lm15` and its own default instructions for a call without a
  system prompt, does not send the run seed (recorded under
  `adaptations`), refuses `max_tokens`, and sends `temperature` and `top_p`
  as written. Our transport left out the seed, a token limit and the
  sampling settings without a word, and sent a summary only when the
  profile named one.
- In `json` adapter mode DSPy asks the backend for an answer that fits a
  strict JSON schema; see "The 3.5.1 Upgrade".
- DSPy marks the route experimental.

What we add, in `rlmbenchy/rlm/lm.py` and the profile loader:

- An `api_base` for an `openai-codex:` model is refused: by the loader, by
  `build_lm` before an LM exists, and by `ProfileLM` on a call or a copy,
  including a copy of another profile's LM made with an `openai-codex:`
  model. DSPy sends the subscription token to whatever address it is given.
  The loader's default `api_base` and default temperature are not applied
  to these profiles, and `api_key` / `api_key_env` are refused because DSPy
  would ignore them.
- A response without a usage record is a failed call. DSPy returns a
  stream that ends in `response.failed` as a finished answer with no text
  and empty usage; `tests/test_dspy_lm_auth.py` pins that behaviour so that
  a DSPy fix is noticed. `ProfileLM.update_history` raises
  `dspy.LMProviderError` for such a response. The hook runs inside the
  call, so the callbacks log an `llm.error`, the adapters do not retry in
  JSON format, and the run loop stops with the error instead of counting a
  parse failure. The check is not a custom engine: the engine and the route
  stay DSPy's. It runs after DSPy's retries, so `num_retries` does not cover
  this failure; the earlier transport did retry it. The same hook raises
  `dspy.LMServerError` for a Chat Completions answer without `choices`. An
  answer DSPy cuts at a `stop` sequence would lack usage too, so `stop` is
  refused on the ChatGPT route. The check does not run while
  `dspy.settings.disable_history` is set, which nothing here does, and its
  `acall` path is not covered by an offline test.

## No LiteLLM dependency

**Date:** 2026-12-10

With both changes above in place nothing imported LiteLLM any more, so the
dependency is plain `dspy` without the `litellm` extra and without a
LiteLLM pin. LiteLLM, the OpenAI SDK and the sixteen packages only they
needed (boto3, tiktoken, tokenizers, jinja2 and others) are no longer
installed: `uv.lock` went from 83 packages to 65.
`tests/test_model_metadata_offline.py` fails if either package becomes
importable again.

Two things keep a LiteLLM name without LiteLLM:

- `LITELLM_LOCAL_MODEL_COST_MAP`, set by `rlmbenchy/_model_metadata.py`.
  DSPy reads its own bundled model metadata under that variable name.
- `engine="lm15"` in `build_lm`. DSPy's default engine choice may use
  LiteLLM where it is installed, for example in an environment that has it
  for another package; naming the engine keeps a run the same there.

The section "The 3.5.0 Upgrade" below describes the state after that upgrade
and before these three changes. Where it mentions LiteLLM, the LiteLLM engine,
`extra_body`, `reasoning_effort`, LiteLLM's model list,
`ChatGPTResponsesEngine` or the ChatGPT transport, the sections above
supersede it.

## The 3.5.1 Upgrade, Checked Against 3.5.0

**Date:** 2026-12-26

DSPy 3.5.1 no longer depends on `orjson`, which has open security advisories
and no fixed release. Every bundled profile was replayed on both versions with
the network stubbed out, in every adapter mode, with good, malformed and failed
answers. Apart from what follows, prompts, results, step histories, retries and
errors are the same:

- The ChatGPT profiles get a strict JSON schema where they got plain JSON
  mode: in `json` adapter mode, and when `auto` mode asks again in JSON format.
  DSPy's new model metadata lists `gpt-6.2-sol` as taking one. The other
  bundled profiles send what they sent before. Results in JSON format are not
  strictly comparable with earlier runs.
- For a schema with a `bool` output, or a `Literal` of several texts, DSPy hands
  the answer back as data instead of text. The run log reads both. DSPy then
  checks the whole answer: a number JSON cannot hold, such as `1e999` or `NaN`,
  fails the call with `LMUnexpectedError`, also in a field nobody asked for.
  3.5.0 ignored such a field.
- DSPy loads its modules on first use, so importing it is faster and the first
  task of a process takes a fraction of a second longer.
- Callbacks end in the reverse of the order they started in. This project
  installs one.

## The 3.5.0 Upgrade, Checked Against 3.2.1

Every bundled LM profile was replayed on DSPy 3.2.1 and on 3.5.0 with the
network stubbed out: a plain call, an adapter call, an adapter call with
per-call options, and a scripted three-step RLM run. The prompts are
identical as long as the provider returns no reasoning of its own; the
second point under "An answered call" covers the other case. The request
options differ in four ways, all of them DSPy's:

- Chat requests carry `n: 1`. LiteLLM drops it again for NVIDIA NIM.
- A token limit goes out as `max_completion_tokens` instead of `max_tokens`
  on the `openrouter/` and `openai/` routes. NVIDIA NIM still receives
  `max_tokens`. An OpenAI-compatible server behind a profile has to accept
  the new name; older llama.cpp builds read only `max_tokens`.
- The ChatGPT transport no longer passes LiteLLM's `retry_strategy`. DSPy
  retries a failed call itself, `num_retries` times.
- In `json` adapter mode, the structured-output schema sent for a model
  that reasons natively no longer lists the `reasoning` field. The prompt
  never asked for it; 3.2.1 sent a schema that did.

A failed call differs in three ways:

- DSPy retries it, not LiteLLM. With `num_retries` above zero, only a rate
  limit, a timeout, a server error, or a connection error is retried, after
  1, 2, 4, … seconds. Under 3.2.1 LiteLLM retried every error, a rejected
  request or a bad key included. Task runs set `num_retries = 0` for the
  main LM unless its profile sets `num_retries` under `[lm.request]`. A
  sub-model built from `sub_lm_profile` keeps DSPy's default of three
  retries, as it did before the upgrade.
- A failed step is sent once. Under 3.2.1 the adapters sent it again in
  another format, whatever the error was: `auto` mode repeated a failed chat
  request in JSON format, and JSON format tried a strict schema first and
  plain JSON mode second. One failed step was up to three requests there,
  with `num_retries = 0`. DSPy 3.5 moves to JSON format only when an answer
  does not parse. In `auto` mode that second request used to rescue a step
  from a passing error such as a rate limit; now one such error ends the
  task with `execution_error`, unless the profile sets `num_retries`.
- The `error_type` of an `llm.error` event is DSPy's class name
  (`LMRateLimitError`, `LMInvalidRequestError`, `LMAuthError`, …) where it
  was LiteLLM's (`RateLimitError`, `BadRequestError`,
  `AuthenticationError`, …). On the native engine an error inside a
  200 response with a numeric code is always `LMServerError`, a rate limit
  or a rejected request included, and is retried as one.

An answered call differs in three ways:

- In JSON format DSPy picks the response format before the call: a strict
  schema for a model LiteLLM lists as taking one, plain JSON mode for the
  rest, and none where the transport takes none (NVIDIA NIM, ChatGPT). Of
  the bundled profiles only the two OpenRouter `gpt-oss` ones get the
  schema, and OpenRouter accepts it for both. A provider that refuses it
  fails the step; 3.2.1 asked again in plain JSON mode.
- A `reasoning` field the model was asked to write is the reasoning of the
  step. 3.2.1 put the provider's hidden reasoning in its place whenever some
  came back. This changes the step history of the profiles LiteLLM does not
  list as reasoning-capable.
- `llm_query` returns an empty string for a reply without content. 3.2.1
  returned the text `None`.

Three rarer texts that the model reads in its step history differ too:

- A failed `llm_query` shows DSPy's error class, the model name, and for a
  rate limit DSPy's multi-line advice to the application author.
- Code or output that contains DSPy's custom-type markers keeps them as
  `[CUSTOM-TYPE-START]` / `[CUSTOM-TYPE-END]` text in one message. 3.2.1
  split the message at the markers.
- The type error after a `SUBMIT` with a value outside a `Literal` is
  pydantic's message.

The `xml` adapter mode is new with 3.5 and stricter than the others: DSPy's
XML adapter fails a step that carries a field the signature does not have.

In the run log, `reasoning_text` of `llm.response` is the `reasoning` field
the model wrote whenever the prompt asked for one, on every transport. The
provider's own reasoning or summary stands in only where the answer has no
such field.

Four DSPy 3.5 defaults are deliberately not taken, each in one place:

- `build_lm` carries a profile's `reasoning` table in `extra_body`, so it
  reaches the provider as written. DSPy now reads `reasoning` as its own
  effort dial and would send `reasoning_effort` in its place, which LiteLLM
  refuses for every model it does not list as reasoning-capable.
- `ChatGPTResponsesEngine` sends a reasoning `summary` only when the
  profile names one. DSPy adds `summary: "auto"` to every reasoning request.
- `_StepEntry` keeps the `Output (N chars):` line of each REPL step. DSPy
  removed it when its own RLM moved to a multi-turn transcript.
- `extract_usage` logs the token counts the provider reported. DSPy
  withholds a count the provider's other counts contradict, for example an
  output count smaller than its reasoning part. OpenRouter returns such
  numbers.

`tests/test_lm_profile_wire_requests.py` pins what every bundled profile
sends, what the log says was sent, and how often a failed request goes out.
`tests/test_rlm_runtime.py` pins the step rendering.

Not adopted, and open for a later decision: XML as the default adapter and
the multi-turn history of upstream's RLM. DSPy's native engine and
reasoning summaries for the ChatGPT profiles were adopted later; see
above.

## Options Considered

### A. Keep DSPy, narrow surface

Hide `dspy.Signature`/`dspy.Module` behind internal adapters so the
library's public surface doesn't leak DSPy types. Keep LM callbacks,
keep the LM subclass, keep REPL primitives. Document the monkey-patch
risk explicitly so future DSPy bumps trigger a check.

- Effort: ~2 days.
- Risk: Low. No observable behavior change; mostly type-signature tidying.
- Outcome: Easier to swap DSPy later if we ever decide to; clearer
  boundary today.

### B. Replace DSPy with direct LM integration

Rewrite `RLM` to not inherit `dspy.Module`; reimplement adapters
(response-to-dict parsing); wire our own LM client with caching and
retries; rewrite the callback infrastructure that `LMLoggingCallback`
depends on.

- Effort: ~5–7 days.
- Risk: Medium-to-high. Touches the RLM loop, logging, response
  handling, and the telemetry log contract. Every rewritten piece is a new
  bug surface.
- Losses to rebuild: LM-level caching, retry logic, adapter-style
  response parsing, callback event hooks, reasoning-field signature
  logic. Each has a DSPy equivalent we'd be re-creating.

## Decision

**Accept Option A: keep DSPy, narrow its surface.**

Reasons:

1. The callback infrastructure is load-bearing for `LMLoggingCallback`.
   We haven't found evidence that DSPy's callback model constrains us;
   re-creating it is pure cost.
2. Response caching and retry behavior come free. We have no cached
   reason to regret them.
3. The ChatGPT profiles are a single point of coupling, not a distributed
   problem. They now run on DSPy's own route, with one small `dspy.LM`
   subclass in place of a monkey-patch, a `forward()` override or a custom
   engine.
4. Phases 1–6 of the simplification plan already deliver the bulk of
   the accidental-complexity reduction. The DSPy surface is real
   complexity, but it earns its keep.

## Revisit Triggers

Come back to this decision if any of these happen:

- DSPy changes or drops its `openai-codex` route, or the `update_history`
  hook `ProfileLM` relies on.
- A DSPy dependency upgrade becomes blocking (transitive conflicts
  with another critical library).
- We need a feature DSPy actively resists (e.g. a new transport shape
  that can't fit the `dspy.LM` mold without its own monkey-patch).

## Next Actions (when acted on in a future session)

Not in this change set. Sequenced proposal for when we do act:

1. Move `signatures.py` behind an internal boundary so that callers go
   through `rlmbenchy.rlm.build_task_signature` and receive an opaque
   handle, not a `type[dspy.Signature]`. Keeps the signature mechanics
   where they already live; hides the DSPy type.
2. Make `RLM.forward` return a native `TaskRunResult` directly instead
   of a `dspy.Prediction`, so callers never touch DSPy's prediction
   object.
3. Add a short section to `docs/ARCHITECTURE.md` naming DSPy as a
   load-bearing dependency and linking to this ADR. One inbound link is
   enough; the ADR is the canonical record.

None of these are urgent. Phases 1–6 land first.

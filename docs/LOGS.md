# Run logs

One run writes one append-only JSONL file of `log`, `span` and `metric`
records in OpenTelemetry shape. `schemas/otel-log-v1.schema.json` describes the
envelope; the payloads under `body` stay extensible.

- Read logs through `rlmbenchy.logger.api`, the stable interface, rather than
  from the raw records or the projection.
- `log` records alone are enough to reconstruct a run. Spans and metrics are
  derived from them for OpenTelemetry tools.
- Facts about a call are in `body.data`, measurements in `body.stats`, derived
  text in `body.summary`. The same payload is repeated under `attributes`.
- Terminal events carry outcomes only. Summaries are derived in the projection,
  so that the CLI, TUI and web viewer agree; do not write them into events.
- Readers accept only the current `schema_version`. There is no reader for the
  older audit v2 format.
- Logs hold prompts, inputs, code and answers in full. See
  [`SECURITY.md`](../SECURITY.md).

## Batch summary

`rlmbenchy run` also writes `batch_<batch_id>.json`, even when a task aborts
the batch. It only repeats what the run files hold.

- `correctness_rate` covers the tasks with a gold answer (`scored_count`). A
  task that failed or gave no answer counts as wrong. The rate is `null` when
  no task has a gold answer.
- `unscored_count` are completed tasks without a gold answer, and
  `not_completed_count` tasks that never reached evaluation because the batch
  stopped early. Neither is in the rate.

## What the fields of an LM call mean

- **Final outputs** are on `repl.final` after `SUBMIT` and on `step.finished`
  after the extract fallback, never on both.
- **Request options** on `llm.request` are the ones DSPy built, under DSPy's
  names, not what the provider received. A token limit is always `max_tokens`,
  though every server but OpenRouter gets `max_completion_tokens`. Reasoning is
  always a `reasoning` object with DSPy's `summary: "auto"`, though such a
  server gets `reasoning_effort` and no Chat Completions server gets the
  summary. An `n > 1` call is one entry, though DSPy sends one request per
  candidate.
- **`adaptations`** on a response lists what DSPy changed or dropped on the way
  to the provider, for example `top_k`, or the run `seed` on the ChatGPT route.
  It is absent when nothing was.
- **Redaction** covers `api_key`, `authorization`, `auth_token`, `token`,
  `headers` and `extra_headers`, at any depth. A credential under another name
  is logged as written.
- **`model`** is the profile's model id. An id without a vendor part on an
  OpenAI-compatible server is logged as `openai/<id>`.
- **Tokens** are the provider's counts. **Cost** is only what the provider
  reports (OpenRouter's `usage.cost`); nothing is estimated. For `n > 1` both
  cover all candidates, and a figure one candidate lacks is left out.
- **`reasoning_text`** is the `reasoning` field the model wrote in its answer;
  the provider's own reasoning stands in only when there is none. The latter is
  also kept in `response_message.reasoning_content`.
- **`finish_reason`** is DSPy's name (`stop`, `length`, ...), not the
  provider's. `provider_response` is the provider's own body.
- **Two failures that DSPy returns as an empty answer** are logged as
  `llm.error`: a Chat Completions answer without `choices` (`LMServerError`),
  and a ChatGPT response without a usage record (`LMProviderError`).

# Review Prompt Additions

Repo-specific notes for a review prompt. `docs/SPEC.md`, `docs/RLM.md`,
`docs/WORKLOADS.md` and `docs/LOGS.md` are authoritative.

## Look hardest at

- The RLM loop: step progression, persistent REPL state, `SUBMIT(...)` handling
  and termination.
- The log: wrong event names, missing lineage (`run_id`, `task_id`,
  `step_index`, `call_id`), values in the wrong one of `data`, `stats` and
  `summary`. Check both producer and consumers.
- Accounting: counters, tokens, cost, timing, and whether events and rollups
  agree. `llm_query` calls are counted apart from main-LM calls.
- Compatibility code. Legacy log formats are dropped on purpose; alias
  backfills, old event types and repair heuristics are a regression unless the
  change asks for migration support.
- Viewers that read anything but the log stream and the batch summary.
- Missing or stale tests for changed behaviour.

## Not useful

- Relitigating the architecture in an incremental fix.
- Asking for compatibility with removed log formats.
- Broad rewrites without a concrete gain in correctness or maintainability.

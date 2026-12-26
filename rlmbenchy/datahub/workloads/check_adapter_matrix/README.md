# check_adapter_matrix

Short prompts with deterministic answers, to compare models and adapters. It is
a smoke check, not a benchmark. No tools.

`tasks.json` is a JSON list; each row has a `query` and an `expected` answer in
a form `score_answer()` knows, such as `{"kind": "exact", "value": "43"}`, and
optionally a `task_id`. Any other key becomes metadata.

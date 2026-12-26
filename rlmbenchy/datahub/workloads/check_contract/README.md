# check_contract

Internal tasks that check the basic query and context contract of the
workbench. No tools. The tasks carry no gold answers, so runs are not scored.

`tasks.json` is a JSON list; each row has a `query`, a `context` string or a
list of `context_chunks`, and optionally `task_id` and `category`. Any other key
becomes metadata. A row without a usable query or context is skipped without a
message.

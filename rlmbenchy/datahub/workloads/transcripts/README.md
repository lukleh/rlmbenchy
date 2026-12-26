# Transcripts

Questions over a local collection of transcripts, in any language. Each task
selects transcripts, and its tools reach only those.

The task file is a JSON list, see `tasks.example.json`. A row has a `query`, a
selector, and optionally `id`, `answer` and `metadata`:

```json
{"id": "task_a", "query": "Summarize the selected transcripts.",
 "data": {"selector": {"mode": "FILE_COUNT", "value": 10}}}
```

| `mode` | `value` | Selects |
|---|---|---|
| `ALL` | `"ALL"` | every transcript |
| `FILE_COUNT` | a number | the first ones, sorted by hash |
| `HASH_IDS` | a list of hashes | exactly these; an unknown one is an error |

A directory whose name is not 64 lowercase hex characters, or whose
`transcript.txt` is missing or empty, is ignored.

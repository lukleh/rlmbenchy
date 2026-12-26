# LongCoT

Long multi-step reasoning problems from
[LongHorizonReasoning/longcot](https://github.com/LongHorizonReasoning/longcot):
about 2,500 questions in 5 domains and 3 difficulties. The prompt is
self-contained; there are no tools. MIT, see the
[third-party notices](../../../../THIRD_PARTY_NOTICES.md#dataset-integrations).

**Runs are not scored.** Checking an answer upstream takes a verifier per
template (chess engine, SMILES canonicalization, math equivalence, simulators),
which is out of scope here. To score offline, use `raw_answer` in the task
metadata. It is empty for every `logic` question: upstream rebuilds those
answers from problem data that the dataset does not include.

Options:

- `config`: `logic` (default), `cs`, `chemistry`, `chess`, `math` or `all`.
- `split`: `easy` (default), `medium` or `hard`.
- `max_rows`: 5 by default, for smoke runs. Raise it for a real run, for example
  `-o max_rows=500`; the largest split has 1,150 rows. Asking for one task id
  ignores it.
- `dataset_id`, `token`.

`canary` in the metadata is the marker the benchmark uses to detect leaks into
training data.

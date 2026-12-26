# OOLONG

Counting and comparison questions over a long context, from
[oolong-synth](https://huggingface.co/datasets/oolongbench/oolong-synth). The
context is behind a tool. `oolong-real` is not used.

The dataset card declares no license. Review the upstream terms before use, see
the
[third-party notices](../../../../THIRD_PARTY_NOTICES.md#dataset-integrations).

## Scoring

The gold answer is compared by its type: label, number, user id, date, month and
year, or a more/less/same comparison. The answer may stand alone or after the
prefix the question asks for (`Label: incorrect`, `Answer: 41`). The last prefix
that starts a line or sentence wins, and only its line is read. Any other words
in that line make the answer wrong, apart from a short list of known filler.

- When labels tie, the gold list holds all of them and naming any is right.
- A comparison is also right with both sides swapped and the relation reversed.
- **The score is not comparable with the published tables.** The paper gives
  partial credit for numbers (`0.75 ** abs(gold - answer)`), which this scorer
  does not, so accuracy here is usually lower. It is no strict lower bound
  either: this scorer accepts some answers that theirs rejects.

Options: `max_rows` (default 50) limits listings and batches, not a lookup by
task id. `score_kind` applies only to a gold answer that is not a list; the
public test split has none. Also `dataset_id`, `config`, `split`, `token`.

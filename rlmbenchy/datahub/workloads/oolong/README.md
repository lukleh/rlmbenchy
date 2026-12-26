# OOLONG

Counting and comparison questions over a long context, from
[oolong-synth](https://huggingface.co/datasets/oolongbench/oolong-synth). The
`oolong-real` dataset is not used.

The dataset card declares no license. Review the upstream terms before use, see
the
[third-party notices](../../../../THIRD_PARTY_NOTICES.md#dataset-integrations).

## Scoring

The accuracy is not comparable with the published tables. The paper gives partial
credit for numbers (`0.75 ** abs(gold - answer)`); here an answer is right or
wrong, so the result is usually lower. It is no strict lower bound either: this
scorer accepts some answers that theirs rejects, such as a comparison with both
sides swapped and the relation reversed.

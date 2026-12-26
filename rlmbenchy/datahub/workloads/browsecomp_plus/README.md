# BrowseComp-Plus

Questions with a set of documents each, from
[BrowseComp-Plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus).
MIT, see the
[third-party notices](../../../../THIRD_PARTY_NOTICES.md#dataset-integrations).

**Do not publish run logs.** The dataset is stored encoded so that the benchmark
does not leak into training data. The loader decodes it, and the logs hold the
plain questions, answers and documents.

The paper used a smaller sample with many documents per question; this workload
maps directly onto the public dataset.

## Scoring

A correct answer in other words is scored as wrong, because answers are compared
as text. The upstream evaluation uses a model as judge, so the numbers are not
comparable.

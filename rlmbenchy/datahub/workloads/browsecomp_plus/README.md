# BrowseComp-Plus

Questions with a set of documents each, from
[BrowseComp-Plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus).
The documents (gold, evidence and negative ones) are behind a tool. MIT, see the
[third-party notices](../../../../THIRD_PARTY_NOTICES.md#dataset-integrations).

**Do not publish run logs.** The dataset is stored encoded so that the benchmark
does not leak into training data. The loader decodes it, and the logs hold the
plain questions, answers and documents.

The paper used a smaller sample with many documents per question; this workload
maps directly onto the public dataset.

## Scoring

The answer must equal the gold answer, apart from case, accents, punctuation,
thousands separators and a leading article. A lead-in such as `Exact Answer:` or
`The answer is` is skipped. Extra words or a second candidate make it wrong.

A correct answer in other words is therefore scored as wrong. The upstream
evaluation uses a model as judge, so the numbers are not comparable.

Options: `max_docs_per_task` and `max_docs_per_tool_call` limit the documents
(default: no limit); also `dataset_id`, `config`, `split`, `token`.

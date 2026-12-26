# LongCoT

Long multi-step reasoning problems from
[LongHorizonReasoning/longcot](https://github.com/LongHorizonReasoning/longcot):
about 2,500 questions in 5 domains and 3 difficulties. MIT, see the
[third-party notices](../../../../THIRD_PARTY_NOTICES.md#dataset-integrations).

**Runs are not scored.** Checking an answer upstream takes a verifier per
template (chess engine, SMILES canonicalization, math equivalence, simulators),
which is out of scope here. To score offline, use the upstream answer in the
task metadata. It is empty for every `logic` question: upstream rebuilds those
answers from problem data that the dataset does not include.

Each row carries a canary that the benchmark uses to detect leaks into training
data. It stays in the metadata.

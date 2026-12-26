# Docs

These files hold what the code does not say: intent, reasons, and how DSPy and
the providers behave.

- [`SPEC.md`](SPEC.md): intent, invariants, terms.
- [`RLM.md`](RLM.md): where the loop differs from the paper, and why.
- [`WORKLOADS.md`](WORKLOADS.md): rules for workloads and task ids.
- [`LOGS.md`](LOGS.md): how to read the run logs.
- [`adr/dspy.md`](adr/dspy.md): why the project is built on DSPy, and what to
  check when DSPy is upgraded.
- [`guides/REVIEW_PROMPT_ADDITIONS.md`](guides/REVIEW_PROMPT_ADDITIONS.md):
  notes for reviewers.
- [`reference/`](reference/README.md): converted copies of the RLM paper, and
  reading notes.

LM profiles are described in
[`rlmbenchy/resources/lm_profiles/README.md`](../rlmbenchy/resources/lm_profiles/README.md),
each workload in its own directory under `rlmbenchy/datahub/workloads/`.

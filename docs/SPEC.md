# Specification

## Intent

A clean-room implementation of a Recursive Language Model (RLM): an LLM that
answers questions by writing and executing code in a persistent REPL, until it
calls `SUBMIT(...)` or reaches the iteration limit. The project owns prompt
assembly, REPL runtime and loop control, so that each can be measured and
changed on its own. DSPy supplies signatures, adapters and LM calls; see
[`adr/dspy.md`](adr/dspy.md).

## Invariants

- REPL state persists across the steps of a task and is isolated between tasks.
- Each step sees the output of the steps before it.
- `rlmbenchy.rlm` knows nothing of the workbench. Dependencies only flow
  workbench → library.
- The JSONL log is the contract between runtime and viewers. A run can be
  reconstructed from it alone; no load-bearing state lives only in memory.
- There is one RLM loop, one workload surface and one logging model. No
  parallel implementations.
- HTTP, parsing, code execution and termination must be reliable before the
  algorithm is changed.

There is no time limit on model-generated code: a step that never returns
blocks the run.

## Terms

- **step**: one LM call plus one REPL execution.
- **task** and **run**: a run is the execution and logging envelope around
  tasks. Today every run holds one task; the two are kept apart so that a run
  with several tasks would not change the log schema.
- **extract**: a separate LM call that produces a final answer from the history
  when the iteration limit is reached without `SUBMIT`.
- **projection**: the viewer model derived from the raw log records.

A change that weakens an invariant or shifts the intent updates this file
first, or `RLM.md` for the semantics of the loop.

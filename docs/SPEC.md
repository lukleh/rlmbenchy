# Specification

## Intent

A clean-room implementation of a Recursive Language Model (RLM). The project
owns prompt assembly, the REPL runtime and loop control, so that each can be
measured and changed on its own. DSPy supplies the rest; see
[`adr/dspy.md`](adr/dspy.md).

## Rules for changes

General:

- REPL state persists between the steps of a task and never between tasks.
- `rlmbenchy.rlm` must not depend on the workbench.
- One RLM loop, one workload surface, one logging model. No parallel
  implementations.
- HTTP, parsing, code execution and termination must be reliable before the
  algorithm is changed.

Logs:

- A run can be reconstructed from its log file alone. No load-bearing state
  lives only in memory.
- Records are append-only. Summaries are derived when a log is read, so that the
  CLI, TUI and web viewer agree; never write them into the events.
- Old log formats are dropped, not supported.
- A run is an envelope around tasks and holds one task today. Keep the two
  apart, so that a run with several tasks does not need a new schema.

Workloads:

- Everything specific to a dataset stays in its workload, with a signature of
  its own. A shared task schema would push special cases into the runner.
- Large corpora go behind a tool, not into the inputs. That keeps prompts small
  and the use of the data visible in the log.
- Task metadata is never shown to the model.
- The same source and options give the same tasks.
- Build the id of a dataset task from everything that makes it distinct, such as
  config, split, row and query index. A source id is unique only within one
  view.
- A lookup of one task id must find it beyond any row or task limit.
- A new workload directory needs a `README.md` and a `setup.md`.

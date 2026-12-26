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
- Records are append-only. Rollups over child events are derived when a log is
  read, so that the CLI, TUI and web viewer agree; never repeat them in the events
  that finish a step, task or run.
- Old log formats are dropped, not supported.
- Keep runs and tasks apart, even while a run holds a single task, so that a run
  with several tasks does not need a new schema.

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
- A lookup of one task id must find it beyond any row or task limit. For a large
  or remote source, check the id while reading the rows and stop at the match; do
  not build all tasks first.

# Workloads

A workload supplies tasks, a DSPy signature, REPL tools and metadata; the types
are in `rlmbenchy/datahub/types.py`. The library knows nothing of datasets, so
everything specific to one is settled in the workload. To add one, copy the
shape of an existing directory under `rlmbenchy/datahub/workloads/`, `README.md`
and `setup.md` included, and register it in `catalog_builtins.py`.

## Rules

- The keys of `WorkloadTask.inputs` match the input fields of the signature.
- Metadata is JSON-serializable and never shown to the model.
- The same source and options give the same tasks.
- Large corpora go behind a tool, not into `inputs`. That keeps prompts small
  and the use of the data visible in the log.
- Each workload has its own signature. One shared schema would push
  special cases into the runner.

## Task ids

- A task id is matched exactly, after trimming.
- For a remote dataset, build the id from everything that makes the task
  distinct (config, split, direction, query index, row, source id). A source id
  alone is unique only within one view. Keep it in the metadata.
- In a local task file, a duplicate id is an error, never rewritten.
- Asking for one id must find it beyond `task_limit` and `max_rows`, and should
  stop reading there. Such a lookup cannot notice a duplicate later in the
  source; a full load does.
- What `task_limit` counts is up to the workload. Document it there when it is
  not obvious.

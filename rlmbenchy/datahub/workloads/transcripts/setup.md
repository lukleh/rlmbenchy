# Setup

The workload needs two things that are not in the repository:

- `root`: a directory of transcripts, `<root>/<64 hex characters>/transcript.txt`,
  one segment per line;
- `tasks_path`: a task file, see `README.md`.

Each is looked up in this order:

1. the workload option (`-o root=... -o tasks_path=...`);
2. `transcripts.toml` in the config directory:

   ```toml
   root = "/abs/path/to/transcripts"
   tasks_path = "/abs/path/to/tasks.json"
   ```

3. the default paths that `rlmbenchy paths` prints.

Relative paths start at the current directory on the command line, and at the
directory of `transcripts.toml` inside that file. In a run profile, write
absolute paths.

```bash
uv run rlmbenchy workloads tasks transcripts --limit 1
```

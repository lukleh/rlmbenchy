# Setup

The transcripts and the tasks are yours; the repository has neither.

1. Put each transcript into `<root>/<64 lowercase hex characters>/transcript.txt`, one
   segment per line.
2. Copy `tasks.example.json` and edit it.
3. Name both in the `transcripts.toml` that `rlmbenchy paths` names:

   ```toml
   root = "/abs/path/to/transcripts"
   tasks_path = "/abs/path/to/tasks.json"
   ```

4. Check it with `uv run rlmbenchy workloads tasks transcripts --limit 1`.

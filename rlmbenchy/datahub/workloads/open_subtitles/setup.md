# Setup

No account or token is needed. The first load of a language pair downloads its
archive from OPUS, so it is slow; later loads are offline.

```bash
uv run rlmbenchy workloads tasks open_subtitles --limit 1 -o max_rows=1
```

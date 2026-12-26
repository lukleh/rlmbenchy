# Setup

The dataset is public and downloads from Hugging Face on first use, into the
Hugging Face cache: `~/.cache/huggingface`, or `HF_HOME` if you set it.
`rlmbenchy paths` does not list it. The whole dataset is loaded even for one
task, also by the check below: about 35 GB on disk (2026-12-26), shared with
`oolong`.

If anonymous access fails, set `HF_TOKEN`, or put the token into the
`secrets.toml` that `rlmbenchy paths` names:

```toml
[providers.huggingface]
token = "hf_xxx"
```

Check it with:

```bash
uv run rlmbenchy workloads tasks oolong_pairs --limit 1
```

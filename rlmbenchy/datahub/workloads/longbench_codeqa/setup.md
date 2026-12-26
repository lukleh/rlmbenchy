# Setup

The dataset is public and downloads from Hugging Face on first use into
`~/.cache/huggingface/datasets/`; later runs work offline.

If anonymous access fails, pass `-o token=...`, set `HF_TOKEN`, or put the
token into `secrets.toml` (`rlmbenchy paths` shows where), in that order of
precedence:

```toml
[providers.huggingface]
token = "hf_xxx"
```

Check it with:

```bash
uv run rlmbenchy workloads tasks longbench_codeqa --limit 1
```

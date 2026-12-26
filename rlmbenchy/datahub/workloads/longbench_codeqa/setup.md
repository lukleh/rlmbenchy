# Setup

The dataset is public and downloads from Hugging Face on first use. If anonymous
access fails, set `HF_TOKEN`, or put the token into the `secrets.toml` that
`rlmbenchy paths` names:

```toml
[providers.huggingface]
token = "hf_xxx"
```

Check it with:

```bash
uv run rlmbenchy workloads tasks longbench_codeqa --limit 1
```

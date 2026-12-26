# Setup

The dataset is public and downloads from Hugging Face on first use, into the
Hugging Face cache: `~/.cache/huggingface`, or `HF_HOME` if you set it.
`rlmbenchy paths` does not list it.

If anonymous access fails, set `HF_TOKEN`, or put the token into the
`secrets.toml` that `rlmbenchy paths` names:

```toml
[providers.huggingface]
token = "hf_xxx"
```

Check it with:

```bash
uv run rlmbenchy workloads tasks longcot --limit 1
```

The default is the `logic` config, which has no reference answers, and the `easy` split.
The dataset also has the configs `all`, `cs`, `chemistry`, `chess` and `math`, and the
splits `medium` and `hard`:

```bash
uv run rlmbenchy workloads tasks longcot --limit 1 -o config=math -o split=hard
```

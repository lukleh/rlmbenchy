# Run Profiles

A run profile is a TOML file that names an LM profile and a workload:

```toml
lm_profile = "model-openrouter-openai-gpt-oss-120b_high"
sub_lm_profile = "model-openrouter-openai-gpt-oss-20b_high"  # for llm_query; optional
workload = "longcot"
task_limit = 1
adapter_mode = "auto"

[workload_options]
config = "math"
```

- `adapter_mode` is `auto`, `chat`, `json` or `xml`. `auto` is the chat adapter
  with DSPy's JSON fallback; `chat` and `xml` never fall back.
- The REPL runs in Docker unless `[repl]` sets `backend = "local"`, which runs
  model-generated code as your user.
- The remaining keys and their defaults are in `BenchRunConfig`
  (`rlmbenchy/workbench/config.py`).
- Endpoint and request settings belong in an LM profile, not here.

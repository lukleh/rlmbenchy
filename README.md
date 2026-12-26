# rlmbenchy

A clean-room Recursive Language Model (RLM) implementation for experimentation. An RLM is an LLM that writes and executes code in a persistent REPL to answer questions, iterating until it calls `SUBMIT(...)` or reaches the iteration limit. Built on DSPy.

The [documentation](https://github.com/lukleh/rlmbenchy/tree/main/docs) covers
intent, differences from the paper, and the log format. This is experimental
research software.

## Prerequisites

- Python 3.12 or 3.13
- [uv](https://docs.astral.sh/uv/)
- Docker, unless you run with `--repl-backend local` (see the warning below)

## Quick Start

From a checkout:

```bash
git clone https://github.com/lukleh/rlmbenchy.git
cd rlmbenchy
uv sync --frozen --dev
```

From a built wheel (`dist/` is not checked in, so build it first):

```bash
uv build
uv tool install ./dist/rlmbenchy-*.whl
rlmbenchy workloads list
```

## Main Commands

```bash
uv run rlmbenchy workloads list
uv run rlmbenchy workloads tasks tasks_v0 --limit 3
uv run rlmbenchy run --config config/run_profiles/smoke-3-tasks-v0-oss.toml
uv run rlmbenchy logs latest
uv run python -m rlmbenchy.visualizers.web
uv run python -m rlmbenchy.visualizers.tui
```

The smoke profiles call OpenRouter and need `OPENROUTER_API_KEY`, in the
environment, in `.env`, or in `secrets.toml`:

```toml
[providers.openrouter]
api_key = "..."
```

`uv run rlmbenchy paths` shows where `secrets.toml`, your own LM profiles, logs
and caches live. `RLMBENCHY_CONFIG_DIR`, `RLMBENCHY_STATE_DIR`,
`RLMBENCHY_SHARE_DIR` and `RLMBENCHY_CACHE_DIR` move them.

After a run, `rlmbenchy run` prints how many tasks were correct and writes the
same summary to `batch_<batch_id>.json` in the log directory. See
[docs/LOGS.md](https://github.com/lukleh/rlmbenchy/blob/main/docs/LOGS.md#batch-summary)
for what the accuracy covers.

## Library Use

The supported library surface is `rlmbenchy.rlm`, and `rlmbenchy.logger.api` for
reading logs.

```python
from rlmbenchy.rlm import (
    LocalProcessReplRuntime,
    RLMRunConfig,
    SignatureFieldSpec,
    build_task_signature,
    run_task,
)

signature = build_task_signature(
    name="ExampleTask",
    instructions="Answer the question using the provided context.",
    inputs=[
        SignatureFieldSpec("query", str, "Question to answer."),
        SignatureFieldSpec("context", str, "Supporting context."),
    ],
    outputs=[
        SignatureFieldSpec("answer", str, "Final answer."),
    ],
)

task_run, _logger = run_task(
    signature=signature,
    run_config=RLMRunConfig(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/openai/gpt-oss-20b",
        api_key="...",
        adapter_mode="chat",
        request_kwargs={"temperature": 0.0},
    ),
    task_inputs={"query": "What is 2 + 2?", "context": "Arithmetic only."},
    runtime=LocalProcessReplRuntime(),
)

print(task_run.final_outputs["answer"])
```

Keep signatures, tools and clients of your domain in your application;
`rlmbenchy.rlm` does not need to know of them.

## Execution, Costs, and Data

- Live runs call model providers and may cost money. The default pytest suite
  excludes tests marked `live_llm`; opt in only when you intend to use real
  credentials and incur provider usage.
- `LocalProcessReplRuntime` executes model-generated Python with the current
  user's filesystem, network, and environment access. Use it only with models
  and inputs you trust. The Docker backend provides a more isolated runtime.
- JSONL logs intentionally preserve configuration, prompts, generated code,
  model responses, and tool results for reproducibility. Do not run sensitive
  inputs unless storing those details in the configured log directory is
  acceptable.
- The web viewer has no authentication and defaults to `127.0.0.1`. Binding it
  to `0.0.0.0` can expose complete run logs to other machines on the network.
- Remote dataset workloads download data under the upstream dataset's terms.
  See the [third-party notices](https://github.com/lukleh/rlmbenchy/blob/main/THIRD_PARTY_NOTICES.md#dataset-integrations).

### Experimental ChatGPT subscription profiles

The bundled ChatGPT profiles call the Codex Responses backend with your ChatGPT
subscription, through DSPy's `openai-codex` route. DSPy marks the route
experimental. It is not a stable OpenAI Platform API and may change without
notice.

- Create the login with `codex login -c cli_auth_credentials_store=file`. It
  stores tokens in plaintext in `~/.codex/auth.json`; protect that file like a
  password.
- DSPy reads that file itself, and refreshes and rewrites it when the token is
  about to expire.

See the [LM profile README](https://github.com/lukleh/rlmbenchy/blob/main/rlmbenchy/resources/lm_profiles/README.md)
for the details.

## Project Policies

- [Contributing](https://github.com/lukleh/rlmbenchy/blob/main/CONTRIBUTING.md)
- [Security](https://github.com/lukleh/rlmbenchy/blob/main/SECURITY.md)
- [Third-party notices](https://github.com/lukleh/rlmbenchy/blob/main/THIRD_PARTY_NOTICES.md)
- [MIT license](https://github.com/lukleh/rlmbenchy/blob/main/LICENSE)

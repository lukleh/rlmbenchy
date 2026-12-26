# rlmbenchy

A clean-room implementation of the Recursive Language Model (RLM) from the
[paper by that name](https://arxiv.org/abs/2512.24601v2), with a workbench to run
it on benchmarks and look at what it did. Built on DSPy.

An RLM is an LLM that answers a question by writing and running Python in a
persistent REPL. The input stays in REPL variables instead of the prompt, so it
can be much longer than what the model could read at once. The model looks at
parts of it with code, can ask an LLM about a part with `llm_query(...)`, and
repeats until it calls `SUBMIT(...)` or reaches the iteration limit.

Use it to:

- try the RLM approach on your own long inputs, from the command line or as a
  Python library;
- compare models, or a strong main model with a cheaper one for `llm_query`, on
  the same tasks;
- follow a run step by step: prompts, code, output and answers.

This is experimental research software.

## What Is Inside

- **RLM runtime**: runs the generated code in Docker or in a local process.
- **Workloads**: long-context and reasoning benchmarks (OOLONG, BrowseComp-Plus,
  LongBench-v2 code questions, LongCoT), a needle-in-a-haystack generator,
  subtitle translation, questions over your own transcripts, and small checks.
  Runs of OOLONG, BrowseComp-Plus, LongBench-v2, the needle generator, the
  subtitles and `check_adapter_matrix` are scored. LongCoT, `oolong_pairs`,
  `check_contract` and the bundled `tasks_v0` are not. Your own tasks for
  `tasks_v0` and `transcripts` are scored when you give them an answer.
- **LM profiles**: ready settings for models on OpenRouter, NVIDIA, a local
  llama.cpp server, and a ChatGPT subscription (experimental).
- **Logs and viewers**: every run is a JSONL file that you can open in a web or a
  terminal viewer.

## Prerequisites

- Python 3.12 or 3.13
- [uv](https://docs.astral.sh/uv/)
- Docker, unless the run profile or `--repl-backend` selects the local REPL (see
  the warning below)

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

## First Run

The example calls OpenRouter, which costs a little money, and runs the generated
code in Docker. Set `OPENROUTER_API_KEY` in the environment or in `.env`, or put
the key in `secrets.toml`:

```toml
[providers.openrouter]
api_key = "..."
```

Then let the model find one value in 120 generated lines, and open the log in the
browser:

```bash
uv run rlmbenchy run --config config/run_profiles/smoke-4-s-niah-oss.toml
uv run python -m rlmbenchy.visualizers.web
```

The run ends with a summary; `correctness 1/1` means that the answer was right.
The other files in
[`config/run_profiles/`](https://github.com/lukleh/rlmbenchy/tree/main/config/run_profiles)
run the other workloads; copy one to make your own.

These commands are for a checkout. The wheel does not contain the run profiles, so if
you installed it, download one from there first, then:

```bash
rlmbenchy run --config smoke-4-s-niah-oss.toml
"$(uv tool dir)/rlmbenchy/bin/python" -m rlmbenchy.visualizers.web
```

More commands:

```bash
uv run rlmbenchy workloads list                      # all workloads
uv run rlmbenchy workloads tasks tasks_v0 --limit 3  # tasks of one workload
uv run rlmbenchy logs latest                         # path of the newest log
uv run rlmbenchy logs stats                          # statistics of the newest run
uv run python -m rlmbenchy.visualizers.tui           # terminal viewer
```

`uv run rlmbenchy paths` shows where `secrets.toml`, your own LM profiles, logs
and caches live.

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
  and inputs you trust. The Docker backend provides a more isolated runtime. A
  run profile can select the local one, so read it before you run it.
- Generated code has no time limit in either backend. A loop that never ends
  blocks the run until you stop it.
- JSONL logs intentionally preserve configuration, prompts, generated code,
  model responses, and tool results for reproducibility. Do not run sensitive
  inputs unless storing those details in the configured log directory is
  acceptable. Only credentials under well-known names are redacted.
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

## Read More

- [Differences from the paper](https://github.com/lukleh/rlmbenchy/blob/main/docs/RLM.md), and why
- [Intent and rules for changes](https://github.com/lukleh/rlmbenchy/blob/main/docs/SPEC.md)
- [Why DSPy](https://github.com/lukleh/rlmbenchy/blob/main/docs/adr/dspy.md), and how to upgrade it
- [LM profiles](https://github.com/lukleh/rlmbenchy/blob/main/rlmbenchy/resources/lm_profiles/README.md): how the providers
  behave
- [Workloads](https://github.com/lukleh/rlmbenchy/tree/main/rlmbenchy/datahub/workloads):
  source, licence and setup of each
- [All documentation](https://github.com/lukleh/rlmbenchy/tree/main/docs)

## Project Policies

- [Contributing](https://github.com/lukleh/rlmbenchy/blob/main/CONTRIBUTING.md)
- [Security](https://github.com/lukleh/rlmbenchy/blob/main/SECURITY.md)
- [Third-party notices](https://github.com/lukleh/rlmbenchy/blob/main/THIRD_PARTY_NOTICES.md)
- [MIT license](https://github.com/lukleh/rlmbenchy/blob/main/LICENSE)

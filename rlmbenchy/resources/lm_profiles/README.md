# LM Profiles

One TOML file is one endpoint with its request settings. `[lm]` names the model
and the server, `[lm.request]` goes to `dspy.LM` as written. A setting that
DSPy would ignore or misread is refused by name when the profile is loaded; the
error says what to write instead.

**Your own profiles** go to the `lm_profiles_dir` that `rlmbenchy paths` prints.
A file with the name of a bundled profile replaces it as a whole. Nothing is
merged, so copy the bundled file first.

**Names**: `model-<provider>-<model>.toml`, with `_<level>` for the reasoning
effort when there are several.

## Where requests go

| `model` | Goes to |
|---|---|
| `openrouter/<vendor>/<model>` | OpenRouter, with `OPENROUTER_API_KEY`. Another `api_base` needs a key of its own, so that this one is not sent there. |
| `openai-codex:<model>` | The ChatGPT subscription backend, see below. Takes no `api_base` and no key. |
| anything else | An OpenAI-compatible Chat Completions server at `api_base`. The id is sent unchanged, so add no provider prefix. |

`OPENAI_API_KEY` is not picked up by itself; name it with `api_key_env`.

## How DSPy treats the settings

- `reasoning = { effort = "medium" }` turns reasoning on, `{ enabled = false }`
  off. `{ enabled = true }` alone means `medium`. OpenRouter gets its own
  `reasoning` object, any other server `reasoning_effort` (off is `"none"`).
- `max_tokens` reaches OpenRouter under that name and any other server as
  `max_completion_tokens`. Older llama.cpp builds ignore the new name, and with
  it the limit.
- `top_k` is dropped. The run log records that under `adaptations`.
- Other provider-specific settings (`chat_template_kwargs`,
  `reasoning_format`, `include_reasoning`, `extra_body`, ...) cannot be sent and
  fail the first call. DSPy's error suggests its LiteLLM engine, which this
  project does not install.
- `num_retries` repeats a call after a rate limit, a timeout, a server or a
  connection error. Without it, the main model's call is sent once and such an
  error ends the task; a sub-model gets DSPy's default of three retries. DSPy
  waits as long as the provider's `Retry-After` asks, without an upper limit.
  An answer without `choices` and a failed ChatGPT response are not retried.
- A model id that reads like an OpenAI reasoning model (`o1`, `o3`, `o4`, `o5`,
  `gpt-5` but not `-chat`) needs `temperature = 1.0`, and `max_tokens` of at
  least 16000 or none.

### JSON answers

In `json` adapter mode, and when `auto` asks again in JSON format, DSPy sends a
strict JSON schema to a model that its metadata lists as taking one. In DSPy
3.5.1 that is the model of the ChatGPT profiles and none of the other bundled
ones. If the provider refuses the schema, the step fails.

With a schema, declare task outputs as `str`, a number, `bool`, `Literal`, a
typed model or a top-level `dict[str, T]`, which stays in plain JSON mode. The
schema for a bare `dict`, or a `dict` inside a list or a model, allows only an
empty object.

The metadata comes from the installed DSPy wheel, not from GitHub; see
`rlmbenchy/_model_metadata.py`.

## ChatGPT subscription

DSPy marks its `openai-codex` route experimental. It is not a stable OpenAI
Platform API and may change without notice.

- Create the login with `codex login -c cli_auth_credentials_store=file`. A
  login kept only in the system keyring is not found. The file holds tokens in
  plaintext; protect it like a password.
- DSPy reads `~/.codex/auth.json` and ignores `$CODEX_HOME`. When the token is
  within five minutes of expiry, DSPy refreshes it and rewrites the file, under
  a lock in `~/.cache/lm15/locks` that the Codex CLI does not take. If
  `auth.json` is a symlink, the refresh replaces the link with a file and leaves
  the old login where it pointed.
- DSPy sends the token to whatever address it is given, so an `api_base` is
  refused everywhere, also from the environment.
- DSPy always asks for a reasoning summary, uses `lm15` as originator, and
  sends default instructions with a call that has no system prompt.
- The run seed is not sent. `max_tokens` and `stop` are refused. The backend has
  rejected `temperature` and `top_p`, so leave them out.
- When the backend fails a response, the task stops with an error that cannot
  name the reason: DSPy does not pass it on.
- There is no `ultra` profile: in Codex that is a mode that hands work to
  subagents, which one request cannot reproduce. There is none for
  `gpt-6.2-astra` because it is much more expensive to run.

## Notes on models

- **gpt-oss on OpenRouter**: the effort is a share of the output tokens
  (`xhigh` 95%, `high` 80%, `medium` 50%, `low` 20%, `minimal` 10%;
  [guide](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)).
- **Gemma and Qwen on OpenRouter**: OpenRouter lists no effort levels for them,
  so `medium` only means "on". Their recipes also name a `top_k`, which cannot
  be sent.
- **`qwen3.5-35b-a3b`** can write hundreds of thousands of characters of
  reasoning before it answers. Consider a `max_tokens`.
- **NVIDIA Nemotron**: its thinking switch is a chat-template argument, which
  cannot be sent. The server's default applies.
- **Local llama.cpp**: start the server so that it separates the reasoning
  (`--reasoning-format`). Otherwise `<think>` text can end up in an output
  field.

## Comparing with older runs

- Until LiteLLM was dropped on 2026-12-22, the `gpt-oss` and `qwen3.5` profiles
  on OpenRouter used the provider's hidden reasoning as the reasoning of a step;
  now it is always the field the model writes. The Gemma and Qwen profiles also
  sent `top_k`, and a missing cost was estimated from a price list.
- Since DSPy 3.5.1 (2026-12-26), the ChatGPT profiles get a strict schema for
  JSON answers instead of plain JSON mode.

## Live tests

They call the real endpoints and may cost money. They need
`OPENROUTER_API_KEY`, `NVIDIA_API_KEY`, the Codex login (which DSPy may rewrite)
or a running local server; a profile without its credentials is skipped.

```bash
uv run pytest -m live_llm tests/test_lm_profile_all_live.py -q -s -rs
```

Every new profile also needs a test file of its own; the offline tests say so
when it is missing.

# LM Profiles

One TOML file is one endpoint with its request settings. This file holds what
the profiles and the error messages do not say: how DSPy (3.5.1) and the
providers behave.

To change a bundled profile, copy the whole file into the `lm_profiles_dir` that
`rlmbenchy paths` prints, and edit the copy.

Name a profile `model-<provider>-<model>.toml`, with `_<level>` for the
reasoning effort when there are several.

## DSPy

- `reasoning = { enabled = true }` alone means effort `medium`.
- `max_tokens` reaches OpenRouter under that name and any other Chat Completions
  server as `max_completion_tokens`. Older llama.cpp builds ignore the new name,
  and with it the limit.
- `top_k` is dropped without an error; only the run log records it. Settings
  such as `chat_template_kwargs` or `reasoning_format` fail the first call. The
  error suggests DSPy's LiteLLM engine, which this project does not install.
- `num_retries` covers rate limits, timeouts, server and connection errors. DSPy
  waits as long as the provider's `Retry-After` asks, without an upper limit.
- For JSON answers, DSPy sends a strict schema to a model that its metadata lists
  as taking one: the ChatGPT model, and none of the other bundled ones. If the
  provider refuses the schema, the step fails. The schema for a bare `dict`, or a
  `dict` inside a list or a model, allows only an empty object, so do not declare
  task outputs that way.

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
- DSPy sends the subscription token to whatever address it is given. Never weaken
  the checks that refuse an `api_base` for these profiles.
- DSPy always asks for a reasoning summary, uses `lm15` as originator, and sends
  default instructions with a call that has no system prompt. It does not send
  the run seed.
- The backend has rejected `temperature` and `top_p`, so leave them out.
- There is no `ultra` profile: in Codex that is a mode that hands work to
  subagents, which one request cannot reproduce. There is none for
  `gpt-6.2-astra` because it is much more expensive to run.

## Other models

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
  on OpenRouter used the provider's hidden reasoning as the reasoning of a step
  instead of the field the model writes. The Gemma and Qwen profiles also sent
  `top_k`, and a missing cost was estimated from a price list.
- Before DSPy 3.5.1 (2026-12-26), the ChatGPT profiles got plain JSON mode
  instead of a strict schema.

## Live tests

They call the real endpoints and may cost money. Set `OPENROUTER_API_KEY` and
`NVIDIA_API_KEY`, log in to Codex (DSPy may rewrite that login), and start the
local server; a profile without its credentials is skipped.

```bash
uv run pytest -m live_llm tests/test_lm_profile_all_live.py -q -s -rs
```

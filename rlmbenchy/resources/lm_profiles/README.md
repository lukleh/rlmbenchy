# LM Profiles

Shared LM connection/request profiles live here.

These TOMLs are bundled package resources so every installed `rlmbenchy`
command has the same reusable defaults.

## Local overrides

Drop a file with the same name in
`~/.config/lukleh/rlmbenchy/lm_profiles/` (the user `lm_profiles_dir`) to
replace the bundled profile entirely. There is no partial merge — the user file
wins in full, so it must be complete. This keeps override behavior obvious:
what you see in the user file is exactly what the runner loads. Use overrides
for secret-bearing adjustments (e.g. swapping `api_key`) by copying the bundled
profile first, then editing.

An LM profile is exactly one LM endpoint/settings bundle. It should not contain
workload wiring or references to another LM profile.

Naming convention:

- Profiles vary along one axis — reasoning/thinking level. Filenames encode
  what makes each profile distinct.
- Multiple profiles per endpoint: `model-<provider>-<model>_<level>.toml`
  (e.g. `_low`, `_medium`, `_high`, `_xhigh`).
- Single profile per endpoint: unadorned `model-<provider>-<model>.toml`.
- No `_default` or `_checks` suffix — the content embodies what the profile
  is; the filename announces its axis value.

Profile schema:

- `[lm].model` and `[lm].api_base` select the model and the endpoint.
- `[lm].api_key` or `[lm].api_key_env` are optional for providers that need an
  explicit API key.
- `[lm].transport` is optional and concerns only the ChatGPT profiles. Use
  `chatgpt_responses` when a profile should name the
  `ChatGPTResponsesEngine` transport instead of relying on API-base
  autodetection. Omit it or set `auto` otherwise.
- `[lm.request]` holds the request settings, in DSPy's vocabulary. They are
  passed to `dspy.LM` as written.
- Any other key or table under `[lm]` is refused when the profile is loaded,
  by name.

Sub-model routing belongs in run configs (`sub_lm_profile = "..."` or an
inline `[sub_lm]` block), not inside the LM profile itself.

Where a profile's requests go:

- `openrouter/<vendor>/<model>` is a provider DSPy knows. `build_lm` hands
  the model to `dspy.LM` as written.
- Any other model with an `api_base` is the id of a model on an
  OpenAI-compatible Chat Completions server (NVIDIA NIM, llama.cpp, vLLM,
  ...). `build_lm` builds `dspy.LM("openai/<model as written>",
  model_type="chat", api_base=...)`, and the server receives the model id
  unchanged. A server that needs no key gets a placeholder one.
- A ChatGPT `api_base` selects the ChatGPT subscription transport described
  below.
- The first two run on DSPy's native engine, named explicitly
  (`engine="lm15"`). That engine never falls back to LiteLLM: a setting it
  cannot send fails the call.

`[lm.request]` settings:

- `temperature`, `top_p`, `max_tokens`, `seed`.
- `reasoning = { effort = "low" | "medium" | "high" | "xhigh" | "max" }` asks
  for reasoning at that effort; `reasoning = { enabled = false }` turns it
  off. OpenRouter receives it as its `reasoning` object (`{"effort": ...}`,
  `{"enabled": false}`), any other server as `reasoning_effort` (off is
  `"none"`). There is no bare "on": `{ enabled = true }` is read by DSPy as
  effort `medium`, so write the effort.
- `num_retries` sets how often DSPy repeats a call that failed with a rate
  limit, a timeout, a server error or a connection error. Without it the
  main model's call is sent once and such an error ends the task.
- `max_tokens` reaches OpenRouter as `max_tokens` and any other server as
  `max_completion_tokens`. A local server must read the new name: recent
  llama.cpp builds do, older ones would ignore the limit.
- A setting DSPy does not know fails the first call with an error that names
  it (`LMUnsupportedFeatureError`). That covers the provider-specific
  settings earlier profiles carried: `include_reasoning`,
  `chat_template_kwargs`, `reasoning_format`, `usage`, `extra_body`,
  `extra_headers`.
- `reasoning_effort = "high"` is an older DSPy spelling of
  `reasoning = { effort = "high" }` and is still taken. The bundled
  profiles use the table.
- `provider`, `engine`, `async_engine`, `model` and `model_type` are refused
  when the LM is built. They are arguments of `dspy.LM` itself, which would
  take them without sending anything; `provider` in particular is not
  OpenRouter's routing preference.
- `top_k` is the one known setting that is neither sent nor refused: the
  Chat Completions wire has no such field, so DSPy drops it and records the
  fact. The run log lists it under `adaptations` of the `llm.response`
  event.
- A model id that reads like an OpenAI reasoning model (`o1`, `o3`, `o4`,
  `o5`, `gpt-5` other than the `-chat` models) needs `temperature = 1.0`,
  which is the default, and a token limit of at least 16000 or none. DSPy
  refuses to build the LM otherwise.

`tests/test_lm_profile_wire_requests.py` builds every bundled profile and
pins the URL and the complete request body offline.

What changed when the profiles moved to plain DSPy, and what it means for
comparing runs:

- The reasoning of a step is always the `reasoning` field the model writes
  in its answer. The prompt asks every model for it. Before, DSPy removed the
  field for models LiteLLM listed as reasoning-capable (`gpt-oss-20b`,
  `gpt-oss-120b`, `qwen3.5-27b`, `qwen3.5-35b-a3b` on OpenRouter) and used
  the provider's hidden reasoning as the reasoning of the step. Results of
  those four profiles are not comparable with earlier runs. The provider's
  own reasoning is still logged (`response_message.reasoning_content`).
- `top_k` is no longer sent (Gemma had 65, Qwen 20).
- Reasoning is asked for with an explicit effort. The Gemma and Qwen
  profiles had `reasoning = { enabled = true }` and now have
  `{ effort = "medium" }`; the `gpt-oss` profiles had
  `reasoning_effort = "high"` plus `include_reasoning = true` and now have
  `{ effort = "high" }`.
- The NVIDIA profile no longer sends
  `chat_template_kwargs = { enable_thinking = true, force_nonempty_content = true }`,
  and the local profile no longer sends `reasoning_format = "deepseek"`.
  Whether those models think, and where the thoughts appear, is the
  server's default now.
- OpenRouter routing preferences (`provider = { sort = "price" }`) are gone
  from the profiles. They were never sent.
- In `json` adapter mode no `response_format` is sent. DSPy knows none of
  these models as taking one, so the JSON shape is asked for in the prompt
  only.
- The cost of a call is the one the provider reports (OpenRouter's
  `usage.cost`). There is no price-list estimate any more: a call to a
  provider that reports none has no cost in the log.
- The OpenRouter supported-parameter check (`[lm.supported_params]`) is
  gone, with its network request at run start.
- The run log lists request options under DSPy's names, the same for every
  provider. See `docs/LOGS.md`.

Live profile tests:

- Every bundled `*.toml` profile is covered by
  `tests/test_lm_profile_all_live.py`.
- Every bundled profile also has a profile-specific
  `tests/test_lm_profile_*.py` module that pins its endpoint, model ID,
  request defaults, and auth/transport expectations. The all-profile test
  includes an offline guard so new profiles must add a specific test file too.
- Normal test runs exclude these endpoint calls. To run the real smoke for
  every profile, use
  `uv run pytest -m live_llm tests/test_lm_profile_all_live.py -q -s -rs`.
- To run both the generic all-profile smoke and the profile-specific live
  checks, use
  `uv run pytest -m live_llm tests/test_lm_profile_*.py -q -s -rs`.
- To smoke just one profile, target its parametrized case, for example
  `uv run pytest -m live_llm 'tests/test_lm_profile_all_live.py::test_live_bundled_lm_profile_answers[model-chatgpt-gpt-6.2-sol_medium]' -q -s -rs`.
- Live tests print progress before each endpoint call. The generic all-profile
  smoke also prints the profile filename, endpoint, model, request kwargs,
  prompt, and a truncated response preview.
- The generic smoke disables client retries, uses a small output budget, and
  wraps each provider call in a hard timeout so a slow endpoint fails instead
  of leaving the run looking stuck.
- Set `OPENROUTER_API_KEY` for OpenRouter profiles and `NVIDIA_API_KEY` for
  NVIDIA NIM profiles. ChatGPT profiles read file-backed Codex auth from
  `~/.codex/auth.json` (or `$CODEX_HOME/auth.json`); local profiles require
  their configured loopback server to be running.
- Missing auth or an unavailable loopback endpoint skips only the affected
  profile. Provider/API failures after auth is available fail the test.

ChatGPT/Codex via your ChatGPT subscription:

- GPT-6.2 profiles: `model-chatgpt-gpt-6.2-sol_<effort>.toml`, the fast
  go-to model for coding and everyday work.
- No profile is bundled for `gpt-6.2-astra`, the other GPT-6.2 model: it
  is much more expensive to run. GPT-6.2 has no Terra or Luna variant.
- There are `low`, `medium`, `high`, `xhigh`, and `max` effort variants.
  Start with `medium` and increase it only when the task needs more depth.
- `ultra` is intentionally not a profile effort: in Codex it is an
  orchestration mode that delegates work to subagents, which a single
  subscription-backed Responses request cannot reproduce.
- The `gpt-5.5` and `gpt-5.6` profiles are gone: the ChatGPT backend has
  stopped serving `gpt-5.5` to a subscription account and is retiring
  `gpt-5.6`.
- These target `https://chatgpt.com/backend-api/codex` and the runtime now
  translates requests onto the subscription-backed `responses` transport.
- The bundled ChatGPT profiles set `transport = "chatgpt_responses"` explicitly
  so the runtime does not have to infer that wrapper choice.
- The bundled profiles intentionally set only `reasoning.effort` under
  `[lm.request]`. A reasoning summary is requested only when a profile also
  sets `reasoning.summary`, or a call names one. No other key of the `reasoning` table is sent,
  a table without `effort` is sent with `medium`, and an effort outside
  DSPy's list (`off` or `none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
  `max`) fails the first call.
- The run seed is not sent. LiteLLM leaves `seed` out of Responses
  requests, as it did before DSPy 3.5.
- That transport ignores normal sampling/token-limit knobs such as
  `temperature`, `top_p`, and `max_tokens`; `rlmbenchy` strips them if they are
  added manually instead of forwarding unsupported parameters.
- Some other settings are refused: connection settings (`headers`,
  `api_version`, `organization`, `extra_query`) when the LM is built, and
  reasoning switches of other servers (`chat_template_kwargs`,
  `reasoning_format`, `thinking`) on the first call. Any further key apart
  from `reasoning`, `text` and `instructions` (`top_k`, `stop`,
  `response_format`, `extra_body`, ...) is dropped without an error, as
  before DSPy 3.5. `reasoning_effort` sets the effort like
  `reasoning.effort`.
  A reasoning `summary` of `concise` or `detailed` passed to a single call
  is sent in place of the profile's. `auto` passed to a call is not told
  apart from the one DSPy adds by itself, and the profile's is sent.
- This is an experimental compatibility transport, not a stable OpenAI
  Platform API. It calls the Codex Responses backend directly and may need
  updates when that backend changes.
- Requests identify their originator as `rlmbenchy`.
- Normal benchmark runs read a current ChatGPT access token from file-backed
  Codex auth at `~/.codex/auth.json` (or `$CODEX_HOME/auth.json`).
- rlmbenchy treats that credential file as read-only: it never refreshes tokens
  or rewrites the file. If the token is missing or expired, run
  `codex login -c cli_auth_credentials_store=file` and retry.
- Codex credentials stored only in an operating-system keyring are not
  available to this transport.
- File-backed Codex authentication stores sensitive tokens in plaintext;
  protect `auth.json` like a password.
- A value supplied through `api_key` or `api_key_env` for this transport must
  be a ChatGPT/Codex OAuth access token, not an OpenAI Platform API key.
- The official Codex websocket base `https://chatgpt.com/backend-api` still
  is intentionally rejected by `rlmbenchy`; use
  `https://chatgpt.com/backend-api/codex` instead.

OpenRouter `gpt-oss-20b` and `gpt-oss-120b` (`_high`):

- Profiles: `model-openrouter-openai-gpt-oss-20b_high.toml`,
  `model-openrouter-openai-gpt-oss-120b_high.toml`.
- `reasoning = { effort = "high" }`. OpenRouter's effort levels allocate a
  fraction of the output-token budget to reasoning: `xhigh` (95%), `high`
  (80%), `medium` (50%), `low` (20%), `minimal` (10%).
- Sampling follows OpenAI's recommendation for gpt-oss
  (`temperature = 1.0`, `top_p = 1.0`).
- Tests: `tests/test_lm_profile_gpt_oss_20b_high.py` (profile drift guard +
  single live call), `tests/test_openrouter_reasoning_flags.py` (live: the
  returned reasoning grows with the effort).
- Source: OpenRouter reasoning-tokens guide
  (https://openrouter.ai/docs/guides/best-practices/reasoning-tokens).

OpenRouter Gemma 4 and Qwen 3 / 3.5 profiles:

- Profiles:
  - `model-openrouter-google-gemma-4-31b_thinking.toml` (dense 31B)
  - `model-openrouter-google-gemma-4-26b-a4b_thinking.toml` (26B total / 4B active MoE)
  - `model-openrouter-qwen-qwen3-14b.toml`
  - `model-openrouter-qwen-qwen3.5-27b_thinking.toml`
  - `model-openrouter-qwen-qwen3.5-35b-a3b_thinking.toml`
- `reasoning = { effort = "medium" }` turns reasoning on. OpenRouter does
  not list effort levels for these models, so `medium` stands for "on"; the
  live test checks that reasoning comes back.
- Output surfacing: Gemma 4 emits reasoning inside
  `<|channel>thought\n…<channel|>` tags; Qwen 3 / 3.5 emit
  `<think>…</think>` tags. OpenRouter parses both into `message.reasoning`,
  which the run log keeps as `response_message.reasoning_content`.
- Sampling: Gemma follows Google's Gemma 4 Best Practices
  (`temperature = 1.0`, `top_p = 0.95`). Qwen follows Qwen's thinking-mode
  recipe (`temperature = 0.6`, `top_p = 0.95`). Both recipes also name a
  `top_k`, which cannot be sent.
- Caveat for `qwen3.5-35b-a3b`: at the default thinking budget this model
  can emit hundreds of thousands of characters of reasoning before
  answering. For production workloads with this profile, consider setting
  `max_tokens` to a reasonable budget or using a shorter prompt.
- Tests: `tests/test_lm_profile_gemma_qwen_reasoning.py` (parameterized
  live call across all five profiles, gated on `live_llm`).

NVIDIA NIM Nemotron 3.5 Super VL:

- Profile: `model-nvidia-nemotron-3.5-super-vl-120b-a12b.toml`
- Targets `https://integrate.api.nvidia.com/v1` with model
  `nvidia/nemotron-3.5-super-vl-120b-a12b`. It replaced Nemotron 3
  Super and Gemma 3 27B IT, which NVIDIA retired from the endpoint.
- Auth uses `api_key_env = "NVIDIA_API_KEY"`. If your shell sources
  `~/.secrets`, export it there.
- Sampling is carried over from the Nemotron 3 Super profile:
  `temperature = 1.0` and `top_p = 0.95`.
- The profile has no reasoning setting. The model's thinking switch is a
  chat-template argument, which DSPy cannot send.
- Tests: `tests/test_lm_profile_nvidia_nemotron_3_5_super_vl_120b_a12b.py`
  (static drift checks + optional live smoke).

Local llama.cpp `gpt-oss-20b`:

- Profile: `model-local-gpt-oss-20b.toml`, for a server on
  `http://127.0.0.1:8001/v1`.
- The server decides how reasoning is returned (`--reasoning-format` at
  startup). If it leaves `<think>…</think>` tags in the content, DSPy may
  assign that text to an output field.

Model metadata:

DSPy reads what a model supports from a metadata file. It would fetch the
current one from GitHub `main` on first use, so an answer could change
without a version bump. `LITELLM_LOCAL_MODEL_COST_MAP=True` makes DSPy use
the snapshot in its installed wheel and fetch nothing. Two hooks set the
variable before DSPy is imported, both with `os.environ.setdefault`, so an
explicit value in the shell still wins:

- `rlmbenchy/_model_metadata.py`, imported at the top of
  `rlmbenchy/__init__.py` (covers CLI and library imports).
- Repo-root `conftest.py` (covers `pytest` runs).

`tests/test_model_metadata_offline.py` checks, in a fresh process with every
socket refused, that importing `rlmbenchy` sets the variable and that an LM
can then be built and asked about its capabilities without LiteLLM being
loaded.

Nothing in a run depends on that metadata today. The step prompt asks every
model for a `reasoning` field (it is a plain text field, not
`dspy.Reasoning`), and DSPy lists none of the bundled OpenRouter, NVIDIA or
local models as taking a response schema.

LiteLLM reads the same variable for its own copy of the file. Only the
ChatGPT transport still calls LiteLLM. When its engine is built,
`rlmbenchy/litellm_responses.py` adds `gpt-5.5` and `gpt-6.2-sol` to
LiteLLM's local model map, because the pinned LiteLLM data predates those
models. This keeps LiteLLM's provider routing and native streaming detection
deterministic. The transport does not take its capabilities from the map: it
is a custom DSPy engine (`ChatGPTResponsesEngine`) that declares its own.

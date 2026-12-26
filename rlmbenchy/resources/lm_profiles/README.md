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
- A ChatGPT subscription profile (`model = "openai-codex:..."`) has a model
  and nothing else under `[lm]`: `api_base`, `api_key` and `api_key_env` are
  refused when the profile is loaded.
- `[lm.request]` holds the request settings, in DSPy's vocabulary. They are
  passed to `dspy.LM` as written.
- Any other key or table under `[lm]` is refused when the profile is loaded,
  by name.

Sub-model routing belongs in run configs (`sub_lm_profile = "..."` or an
inline `[sub_lm]` block), not inside the LM profile itself.

Where a profile's requests go:

- `openrouter/<vendor>/<model>` is a provider DSPy knows. `build_lm` hands
  the model to `dspy.LM` as written. With an `api_base` other than
  OpenRouter's it needs `api_key` or `api_key_env`: `OPENROUTER_API_KEY` is
  not sent to another host unless the profile names it.
- Any other model with an `api_base` is the id of a model on an
  OpenAI-compatible Chat Completions server (NVIDIA NIM, llama.cpp, vLLM,
  ...). `build_lm` builds `dspy.LM("openai/<model as written>",
  model_type="chat", api_base=...)`, and the server receives the model id
  unchanged. A server that needs no key gets a placeholder one.
- `openai-codex:<model>` is DSPy's route to the ChatGPT subscription
  backend, described below. `build_lm` hands the model to DSPy as written,
  without an `api_base` and without a key.
- All three run on DSPy's native engine, named explicitly
  (`engine="lm15"`). That engine has no fallback: a setting it cannot send
  fails the call. LiteLLM is not a dependency of this package.
- A profile without an `api_base` gets OpenRouter's, except a ChatGPT
  subscription profile, which never gets one.

`[lm.request]` settings:

- `temperature`, `top_p`, `max_tokens`, `seed`.
- `reasoning = { effort = "low" | "medium" | "high" | "xhigh" | "max" }` asks
  for reasoning at that effort; `reasoning = { enabled = false }` turns it
  off. OpenRouter receives it as its `reasoning` object (`{"effort": ...}`,
  `{"enabled": false}`), any other server as `reasoning_effort` (off is
  `"none"`). There is no bare "on": `{ enabled = true }` is read by DSPy as
  effort `medium`, so write the effort. `summary` is the only other key; any
  other one (OpenRouter's `max_tokens` and `exclude`, or a typo) is refused
  when the profile is loaded, because DSPy would ignore it. So is an
  `enabled` that is not `true` or `false`, or that contradicts the effort.
- `n`, the number of answers to one call, must be a positive integer.
- `num_retries` sets how often DSPy repeats a call that failed with a rate
  limit, a timeout, a server error or a connection error. Without it the
  main model's call is sent once and such an error ends the task; a
  sub-model gets DSPy's default of three retries. DSPy waits as long as the
  provider's `Retry-After` asks, with no upper limit, and 1, 2, 4, ...
  seconds without one. Two failures are not retried, because they are
  noticed only after DSPy's retries: an answer without any `choices`, and a
  `response.failed` of the ChatGPT route.
- `max_tokens` reaches OpenRouter as `max_tokens` and any other server as
  `max_completion_tokens`. A local server must read the new name: recent
  llama.cpp builds do, older ones would ignore the limit.
  `max_completion_tokens` in a profile is read as `max_tokens`.
- A setting DSPy does not know fails the first call with an error that names
  it (`LMUnsupportedFeatureError`). That covers the provider-specific
  settings earlier profiles carried: `include_reasoning`,
  `chat_template_kwargs`, `reasoning_format`, `usage`, `extra_body`,
  and the `instructions` and `text` settings of the earlier ChatGPT
  profiles. DSPy's error suggests its LiteLLM engine for such a setting;
  this project does not install it. In a sub-model profile such a setting
  stops the run before the first task.
- `headers` and `extra_headers` are refused when the profile is loaded, so
  that a credential in them never reaches the run log.
- `reasoning_effort = "high"` is an older DSPy spelling of
  `reasoning = { effort = "high" }` and is still taken. The bundled
  profiles use the table.
- `provider`, `engine`, `async_engine`, `model`, `model_type`, `cache`,
  `callbacks`, `finetuning_model`, `launch_kwargs`, `train_kwargs`,
  `use_developer_role` and `rollout_id` are refused when the profile is
  loaded. They are arguments of `dspy.LM` itself,
  which would take them without sending anything; `provider` in particular
  is not OpenRouter's routing preference, and `cache` would turn on DSPy's
  response cache, which runs are always made without. `api_base`,
  `base_url` and `api_key` are refused too: they belong under `[lm]`, where
  the key is chosen for the address it goes to.
- `top_k` is neither sent nor refused: the Chat Completions wire has no
  such field, so DSPy drops it and records the fact. The run log lists it
  under `adaptations` of the `llm.response` or `subllm.response` event.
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
- A model id for an OpenAI-compatible server is sent as written. LiteLLM
  removed a provider prefix first, so a user profile with
  `model = "openai/my-model"`, `"hosted_vllm/my-model"` or
  `"nvidia_nim/vendor/model"` has to drop it. Keep a prefix only when it is
  part of the server's own id for the model.
- `OPENAI_API_KEY` is no longer picked up for a profile without a key. Set
  `api_key_env = "OPENAI_API_KEY"` where it is wanted.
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
- The ChatGPT profiles run on DSPy's own `openai-codex` route. DSPy now
  refreshes and rewrites the Codex login, requests a reasoning summary, and
  sends its own originator and default instructions; `$CODEX_HOME` and a
  supplied key no longer count. Details are in the ChatGPT section below.

Live profile tests:

- Every bundled `*.toml` profile is covered by
  `tests/test_lm_profile_all_live.py`.
- Every bundled profile also has a profile-specific
  `tests/test_lm_profile_*.py` module that pins its endpoint, model ID,
  request defaults, and auth expectations. The all-profile test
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
  of leaving the run looking stuck. ChatGPT profiles run without the output
  budget: their route takes no token limit.
- Set `OPENROUTER_API_KEY` for OpenRouter profiles and `NVIDIA_API_KEY` for
  NVIDIA NIM profiles. For ChatGPT profiles DSPy reads the Codex login in
  `~/.codex/auth.json`, and may rewrite it (see below); local profiles
  require their configured loopback server to be running.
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
- The profiles are `model = "openai-codex:gpt-6.2-sol"` plus
  `reasoning = { effort = ... }`, and go to DSPy's built-in `openai-codex`
  route as written. There is no rlmbenchy transport, engine or credential
  code behind them any more. DSPy marks the route experimental, and it is
  not a stable OpenAI Platform API: the backend may change without notice.
- Requests go to `https://chatgpt.com/backend-api/codex/responses`, the one
  address the route has. An `api_base` for an `openai-codex:` model is
  refused: when the profile is loaded, when the LM is built, and on a call.
  DSPy would send the subscription token to whatever address it is given.
  The loader's default `api_base` is never applied to such a profile.
- Credentials: DSPy reads the Codex login in `~/.codex/auth.json` itself.
  When the access token is within five minutes of expiry, DSPy refreshes it
  with the stored refresh token and rewrites that file. For the refresh it
  takes a lock under `~/.cache/lm15/locks` (`$XDG_CACHE_HOME` or
  `$LM15_LOCK_DIR` move it). The Codex CLI does not take that lock. If
  `auth.json` is a symlink, the refresh replaces the link with a regular
  file and leaves the old login in the file it pointed to. Earlier versions
  of rlmbenchy only read the file and never refreshed or rewrote it; that no
  longer holds.
- `$CODEX_HOME` is ignored: the login is read from `~/.codex/auth.json`
  only. A key is ignored by DSPy too, so `api_key` and `api_key_env` are
  refused for these profiles.
- Create the login with `codex login -c cli_auth_credentials_store=file`.
  A login stored only in an operating-system keyring is not available.
  The file holds sensitive tokens in plaintext; protect it like a password.
- What DSPy sends: the model, the `reasoning` object, `stream: true` and
  `store: false`. DSPy adds `summary: "auto"` to the reasoning object, so a
  reasoning summary is always requested; `reasoning.summary` in a profile
  names another one. The system prompt of a step goes out as
  `instructions`; a plain prompt call gets DSPy's default instructions.
  Requests identify their originator as `lm15`. In `json` adapter mode, and
  when `auto` mode asks again in JSON format, DSPy also sends a strict JSON
  schema of the answer (`text.format`). See "Model metadata" below.
- The run seed is not sent: the Responses wire has no field for it. DSPy
  records that, and the run log lists it under `adaptations` of each
  `llm.response` (`config.seed` / `dropped`).
- `max_tokens` is refused on the first call, by name: the backend has no
  output cap and DSPy does not drop one silently. `stop` is refused when the
  LM is built and on a call: DSPy would cut the answer itself and lose its
  usage record, which is how a failed response looks. `temperature` and `top_p`
  are sent as written, and the backend has rejected them, so leave them
  out. No default temperature is filled in for these profiles.
- A response that ends in `response.failed` is a failed call. DSPy
  returns such a stream as an answer with no text and no usage record, so
  the `dspy.LM` subclass `build_lm` returns (`ProfileLM`) raises
  `dspy.LMProviderError` for a response without usage. The run log
  shows an `llm.error`, and the task stops with that error instead of
  counting a parse failure. The reason the backend gave is not available.
- No cost is logged: a subscription call has no price.
- A user profile written for the earlier transport
  (`api_base = "https://chatgpt.com/backend-api/codex"`,
  `model = "chatgpt/..."`, `transport = "chatgpt_responses"`) no longer
  loads. The error names the new form. Copy a bundled profile.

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
can then be built and asked about its capabilities. The same file checks
that neither LiteLLM nor the OpenAI SDK is installed.

The metadata decides one thing in a run: the answer format DSPy asks for in
`json` adapter mode, and when `auto` mode asks again in JSON format. A model it
lists as taking a response schema gets a strict one, except for a task whose
output is a top-level `dict[str, T]`, which stays in plain JSON mode. DSPy
3.5.1 lists the model of the ChatGPT profiles, which 3.5.0 did not, and none of
the bundled OpenRouter, NVIDIA or local models. A profile of your own can name a
listed model. If the provider refuses the schema, the step fails: DSPy does not
ask again without it.

With a schema, declare task outputs as `str`, a number, `bool`, `Literal`, a
typed model or a top-level `dict[str, T]`. The schema DSPy writes for a bare
`dict`, or a `dict` inside a list or a model, allows only an empty object there.

LiteLLM is not installed. The variable keeps its LiteLLM name because DSPy
reads it under that name.

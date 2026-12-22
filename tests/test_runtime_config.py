from __future__ import annotations

import os
import tomllib
from pathlib import Path

import pytest

from rlmbenchy.runtime_config import BUNDLED_LM_PROFILES_DIR, load_runtime_toml
from rlmbenchy.workbench.config import (
    BenchRunConfig,
    LMProfile,
    ReplSpec,
    WorkloadSpec,
    load_bench_run_config,
    load_lm_profile,
    resolve_lm_profile_path,
)


def test_load_project_env_discovers_dotenv_from_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rlmbenchy import runtime_config

    (tmp_path / ".env").write_text(
        "RLMBENCHY_TEST_DOTENV=loaded-from-cwd\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RLMBENCHY_TEST_DOTENV", raising=False)
    monkeypatch.setattr(runtime_config, "_ENV_LOADED", False)

    runtime_config.load_project_env()

    assert os.environ["RLMBENCHY_TEST_DOTENV"] == "loaded-from-cwd"


def test_load_lm_profile_returns_lm_profile(tmp_path: Path) -> None:
    profile_path = tmp_path / "profile.toml"
    profile_path.write_text(
        (
            "[lm]\n"
            'api_base = "https://openrouter.ai/api/v1"\n'
            'model = "openrouter/openai/gpt-oss-20b"\n'
            "\n"
            "[lm.request]\n"
            "temperature = 0.3\n"
        ),
        encoding="utf-8",
    )

    profile = load_lm_profile(profile_path)

    assert isinstance(profile, LMProfile)
    assert profile.api_base == "https://openrouter.ai/api/v1"
    assert profile.model == "openrouter/openai/gpt-oss-20b"
    assert profile.request_kwargs["temperature"] == 0.3


def _write_profile(tmp_path: Path, body: str) -> Path:
    profile_path = tmp_path / "profile.toml"
    profile_path.write_text(
        '[lm]\nmodel = "openrouter/openai/gpt-oss-20b"\n' + body, encoding="utf-8"
    )
    return profile_path


def test_load_lm_profile_passes_request_settings_as_written(tmp_path: Path) -> None:
    profile = load_lm_profile(
        _write_profile(
            tmp_path,
            "[lm.request]\n"
            "top_p = 0.9\n"
            "max_tokens = 2000\n"
            "seed = 3\n"
            'reasoning = { effort = "xhigh" }\n'
            "num_retries = 2\n",
        )
    )

    assert profile.api_base == "https://openrouter.ai/api/v1"
    assert profile.request_kwargs == {
        # The profile loader's default.
        "temperature": 1.0,
        "top_p": 0.9,
        "max_tokens": 2000,
        "seed": 3,
        "reasoning": {"effort": "xhigh"},
        "num_retries": 2,
    }


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('[lm.supported_params]\nmode = "off"\n', r"Unknown \[lm\].*supported_params"),
        ('provider = "openrouter"\n', r"Unknown \[lm\].*provider"),
        ('transport = "chatgpt_responses"\n', r"Unknown \[lm\].*transport"),
        ('[lm.request]\ntemperature = "hot"\n', "lm.request.temperature"),
        ("[lm.request]\nmax_tokens = 0\n", "lm.request.max_tokens must be > 0"),
        ("[lm.request]\nmax_tokens = 1.5\n", "lm.request.max_tokens"),
        ('[lm.request]\nreasoning = "high"\n', "lm.request.reasoning must be a table"),
        ("[lm.request]\nreasoning = true\n", "lm.request.reasoning must be a table"),
        ("[lm.request]\nreasoning = { max_tokens = 2000 }\n", "max_tokens"),
        ('[lm.request]\nreasoning = { efort = "high" }\n', "efort"),
        (
            '[lm.request]\nreasoning = { effort = "high", exclude = true }\n',
            "exclude",
        ),
        ("[lm.request]\nreasoning = {}\n", "needs an effort"),
        ('[lm.request]\nreasoning = { summary = "auto" }\n', "needs an effort"),
        ('[lm.request]\nbase_url = "http://x/v1"\n', "base_url.*write lm.api_base"),
        ('[lm.request]\napi_base = "http://x/v1"\n', "api_base.*write lm.api_base"),
        ('[lm.request]\napi_key = "k"\n', "api_key.*write lm.api_key"),
        ("[lm.request]\nn = -1\n", "lm.request.n must be a positive"),
        ("[lm.request]\nn = 0\n", "lm.request.n must be a positive"),
        ("[lm.request]\nn = true\n", "lm.request.n must be a positive"),
        ("[lm.request]\nn = 1.5\n", "lm.request.n must be a positive"),
        ("[lm.request]\nnum_generations = 0\n", "num_generations must be a positive"),
        ('[lm.request]\nreasoning = { enabled = "false" }\n', "true or false"),
        ("[lm.request]\nreasoning = { enabled = 0 }\n", "true or false"),
        (
            '[lm.request]\nreasoning = { enabled = false, effort = "high" }\n',
            "contradicts itself",
        ),
        (
            '[lm.request]\nreasoning = { enabled = true, effort = "none" }\n',
            "contradicts itself",
        ),
        ('[lm.request]\nextra_headers = { X-Key = "k" }\n', "extra_headers"),
        ('[lm.request]\nfinetuning_model = "x"\n', "finetuning_model is not a"),
        ("[lm.request]\nrollout_id = 1\n", "rollout_id is not a request"),
        (
            "[lm.request]\nmax_tokens = 20000\nmax_completion_tokens = 30000\n",
            "are one setting",
        ),
    ],
)
def test_load_lm_profile_names_the_setting_it_refuses(
    tmp_path: Path, body: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_lm_profile(_write_profile(tmp_path, body))


def test_load_lm_profile_takes_the_token_limit_under_its_other_name(
    tmp_path: Path,
) -> None:
    body = "[lm.request]\nmax_completion_tokens = 20000\n"

    profile = load_lm_profile(_write_profile(tmp_path, body))

    assert profile.request_kwargs["max_tokens"] == 20000
    assert "max_completion_tokens" not in profile.request_kwargs


@pytest.mark.parametrize(
    "setting",
    [
        "n = 2",
        "reasoning = { enabled = false }",
        "reasoning = { enabled = true }",
        'reasoning = { enabled = true, effort = "high" }',
        'reasoning = { enabled = false, effort = "none" }',
        'reasoning = { effort = "none" }',
    ],
)
def test_load_lm_profile_takes_consistent_settings_as_written(
    tmp_path: Path, setting: str
) -> None:
    (name,) = tomllib.loads(setting)

    profile = load_lm_profile(_write_profile(tmp_path, f"[lm.request]\n{setting}\n"))

    assert profile.request_kwargs[name] == tomllib.loads(setting)[name]


def test_a_complete_earlier_chatgpt_profile_is_pointed_to_the_new_form(
    tmp_path: Path,
) -> None:
    """Such a profile also has `[lm]` keys that are unknown now. Naming those
    first would leave the reader to find out the rest one error at a time."""
    path = tmp_path / "earlier.toml"
    path.write_text(
        """
[lm]
api_base = "https://chatgpt.com/backend-api/codex"
model = "chatgpt/gpt-6.2-sol"
transport = "chatgpt_responses"

[lm.supported_params]
mode = "off"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="openai-codex:<model>"):
        load_lm_profile(path)


def test_load_bench_run_config_with_inline_lm(tmp_path: Path) -> None:
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'log_dir = "./logs"\n'
            "\n"
            "[workload]\n"
            'name = "tasks_v0"\n'
            "task_limit = 5\n"
            "\n"
            "[lm]\n"
            'api_base = "https://openrouter.ai/api/v1"\n'
            'model = "openrouter/openai/gpt-oss-20b"\n'
            "\n"
            "[lm.request]\n"
            "temperature = 0.0\n"
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert isinstance(config, BenchRunConfig)
    assert config.workload.name == "tasks_v0"
    assert config.workload.task_limit == 5
    assert config.workload.options == {}
    assert config.lm.model == "openrouter/openai/gpt-oss-20b"
    assert config.sub_lm is None
    assert config.log_dir == (tmp_path / "logs").resolve()


def test_load_bench_run_config_with_referenced_lm_profile(tmp_path: Path) -> None:
    profile_path = tmp_path / "main.toml"
    profile_path.write_text(
        (
            "[lm]\n"
            'api_base = "https://openrouter.ai/api/v1"\n'
            'model = "openrouter/openai/gpt-oss-20b"\n'
        ),
        encoding="utf-8",
    )
    sub_profile_path = tmp_path / "sub.toml"
    sub_profile_path.write_text(
        ('[lm]\nmodel = "openai-codex:gpt-6.2-sol"\n'),
        encoding="utf-8",
    )
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            "task_limit = 2\n"
            'lm_profile = "./main.toml"\n'
            'sub_lm_profile = "./sub.toml"\n'
            "\n"
            "[repl]\n"
            'backend = "local"\n'
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert config.workload.name == "tasks_v0"
    assert config.workload.task_limit == 2
    assert config.lm.model == "openrouter/openai/gpt-oss-20b"
    assert config.sub_lm is not None
    assert config.sub_lm.model == "openai-codex:gpt-6.2-sol"
    # No default address for the ChatGPT subscription route.
    assert config.sub_lm.api_base is None
    assert config.repl.backend == "local"


def test_load_bench_run_config_rejects_both_inline_and_reference(
    tmp_path: Path,
) -> None:
    profile_path = tmp_path / "main.toml"
    profile_path.write_text(
        '[lm]\napi_base = "x"\nmodel = "y"\n',
        encoding="utf-8",
    )
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            'lm_profile = "./main.toml"\n'
            "\n"
            "[lm]\n"
            'api_base = "x"\n'
            'model = "y"\n'
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Cannot specify both"):
        load_bench_run_config(config_path)


def test_load_bench_run_config_with_inline_main_and_inline_sub(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            "\n"
            "[lm]\n"
            'api_base = "https://openrouter.ai/api/v1"\n'
            'model = "openrouter/openai/gpt-oss-20b"\n'
            "\n"
            "[sub_lm]\n"
            'model = "openai-codex:gpt-6.2-sol"\n'
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert config.lm.model == "openrouter/openai/gpt-oss-20b"
    assert config.sub_lm is not None
    assert config.sub_lm.model == "openai-codex:gpt-6.2-sol"
    # No default address for the ChatGPT subscription route.
    assert config.sub_lm.api_base is None


def test_load_bench_run_config_with_inline_main_and_reference_sub(
    tmp_path: Path,
) -> None:
    sub_profile_path = tmp_path / "sub.toml"
    sub_profile_path.write_text(
        ('[lm]\nmodel = "openai-codex:gpt-6.2-sol"\n'),
        encoding="utf-8",
    )
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            'sub_lm_profile = "./sub.toml"\n'
            "\n"
            "[lm]\n"
            'api_base = "https://openrouter.ai/api/v1"\n'
            'model = "openrouter/openai/gpt-oss-20b"\n'
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert config.lm.model == "openrouter/openai/gpt-oss-20b"
    assert config.sub_lm is not None
    assert config.sub_lm.model == "openai-codex:gpt-6.2-sol"
    # No default address for the ChatGPT subscription route.
    assert config.sub_lm.api_base is None


def test_load_bench_run_config_with_reference_main_and_inline_sub(
    tmp_path: Path,
) -> None:
    main_profile_path = tmp_path / "main.toml"
    main_profile_path.write_text(
        (
            "[lm]\n"
            'api_base = "https://openrouter.ai/api/v1"\n'
            'model = "openrouter/openai/gpt-oss-20b"\n'
        ),
        encoding="utf-8",
    )
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            'lm_profile = "./main.toml"\n'
            "\n"
            "[sub_lm]\n"
            'model = "openai-codex:gpt-6.2-sol"\n'
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert config.lm.model == "openrouter/openai/gpt-oss-20b"
    assert config.sub_lm is not None
    assert config.sub_lm.model == "openai-codex:gpt-6.2-sol"
    # No default address for the ChatGPT subscription route.
    assert config.sub_lm.api_base is None


def test_load_bench_run_config_rejects_both_inline_and_reference_for_sub_lm(
    tmp_path: Path,
) -> None:
    sub_profile_path = tmp_path / "sub.toml"
    sub_profile_path.write_text(
        '[lm]\napi_base = "x"\nmodel = "y"\n',
        encoding="utf-8",
    )
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            'sub_lm_profile = "./sub.toml"\n'
            "\n"
            "[lm]\n"
            'api_base = "main_base"\n'
            'model = "main_model"\n'
            "\n"
            "[sub_lm]\n"
            'api_base = "x"\n'
            'model = "y"\n'
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Cannot specify both"):
        load_bench_run_config(config_path)


def test_load_bench_run_config_requires_lm(tmp_path: Path) -> None:
    config_path = tmp_path / "run.toml"
    config_path.write_text('workload = "tasks_v0"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Main LM must be specified"):
        load_bench_run_config(config_path)


def test_bench_run_config_has_sensible_defaults(tmp_path: Path) -> None:
    lm = LMProfile(
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/openai/gpt-oss-20b",
        request_kwargs={"temperature": 0.0},
    )
    config = BenchRunConfig(
        log_dir=tmp_path / "logs",
        workload=WorkloadSpec(name="tasks_v0", options={}, task_limit=1),
        lm=lm,
    )

    assert config.sub_lm is None
    assert config.adapter_mode == "auto"
    assert config.seed == 1
    assert config.max_iterations == 100
    assert config.max_llm_calls == 200
    assert config.repl == ReplSpec()
    assert config.repl.backend == "docker"
    assert config.repl.docker_image == "python:3.14-slim"


def test_load_bench_run_config_expands_env_vars_in_log_dir(
    monkeypatch, tmp_path: Path
) -> None:
    log_root = tmp_path / "env-logs"
    monkeypatch.setenv("RLM_TEST_LOG_ROOT", str(log_root))
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            'lm_profile = "model-chatgpt-gpt-6.2-sol_low"\n'
            'log_dir = "${RLM_TEST_LOG_ROOT}/run-logs"\n'
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert config.log_dir == (log_root / "run-logs").resolve()


def test_load_bench_run_config_expands_short_env_var_in_log_dir(
    monkeypatch, tmp_path: Path
) -> None:
    log_root = tmp_path / "short-env-logs"
    monkeypatch.setenv("RLM_TEST_LOG_ROOT_SHORT", str(log_root))
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            'lm_profile = "model-chatgpt-gpt-6.2-sol_low"\n'
            'log_dir = "$RLM_TEST_LOG_ROOT_SHORT/run-logs"\n'
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert config.log_dir == (log_root / "run-logs").resolve()


def test_load_bench_run_config_expands_tilde_in_log_dir(
    monkeypatch, tmp_path: Path
) -> None:
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            'lm_profile = "model-chatgpt-gpt-6.2-sol_low"\n'
            'log_dir = "~/rlm-logs"\n'
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert config.log_dir == (home_dir / "rlm-logs").resolve()


def test_load_bench_run_config_resolves_relative_log_dir_from_config_dir(
    tmp_path: Path,
) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            'lm_profile = "model-chatgpt-gpt-6.2-sol_low"\n'
            'log_dir = "./logs"\n'
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert config.log_dir == (config_dir / "logs").resolve()


def test_load_bench_run_config_accepts_absolute_log_dir(tmp_path: Path) -> None:
    absolute = tmp_path / "absolute-logs"
    config_path = tmp_path / "run.toml"
    config_path.write_text(
        (
            'workload = "tasks_v0"\n'
            'lm_profile = "model-chatgpt-gpt-6.2-sol_low"\n'
            f'log_dir = "{absolute}"\n'
        ),
        encoding="utf-8",
    )

    config = load_bench_run_config(config_path)

    assert config.log_dir == absolute.resolve()


def test_resolve_lm_profile_path_accepts_names_with_dots() -> None:
    resolved = resolve_lm_profile_path("model-chatgpt-gpt-6.2-sol_low")

    assert (
        resolved
        == (BUNDLED_LM_PROFILES_DIR / "model-chatgpt-gpt-6.2-sol_low.toml").resolve()
    )


def test_load_runtime_toml_user_file_fully_replaces_bundled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The user override must replace the bundled profile entirely —
    # bundled keys not present in the user file must NOT carry over.
    from rlmbenchy import runtime_config

    bundled_root = tmp_path / "bundled" / "lm_profiles"
    user_root = tmp_path / "user" / "lm_profiles"
    bundled_root.mkdir(parents=True)
    user_root.mkdir(parents=True)

    bundled_path = bundled_root / "example.toml"
    bundled_path.write_text(
        (
            "[lm]\n"
            'api_base = "https://bundled.example/api"\n'
            'model = "bundled/model"\n'
            "\n"
            "[lm.request]\n"
            "temperature = 0.1\n"
        ),
        encoding="utf-8",
    )
    user_path = user_root / "example.toml"
    user_path.write_text(
        ('[lm]\napi_base = "https://user.example/api"\nmodel = "user/model"\n'),
        encoding="utf-8",
    )

    monkeypatch.setattr(runtime_config, "BUNDLED_LM_PROFILES_DIR", bundled_root)
    monkeypatch.setattr(runtime_config, "user_lm_profiles_dir", lambda: user_root)

    raw = load_runtime_toml(bundled_path)

    assert raw["lm"]["api_base"] == "https://user.example/api"
    assert raw["lm"]["model"] == "user/model"
    # Bundled-only keys do NOT leak through.
    assert "request" not in raw["lm"]


def test_load_runtime_toml_uses_bundled_when_no_user_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rlmbenchy import runtime_config

    bundled_root = tmp_path / "bundled" / "lm_profiles"
    user_root = tmp_path / "user" / "lm_profiles"
    bundled_root.mkdir(parents=True)
    user_root.mkdir(parents=True)

    bundled_path = bundled_root / "example.toml"
    bundled_path.write_text(
        ('[lm]\napi_base = "https://bundled.example/api"\nmodel = "bundled/model"\n'),
        encoding="utf-8",
    )

    monkeypatch.setattr(runtime_config, "BUNDLED_LM_PROFILES_DIR", bundled_root)
    monkeypatch.setattr(runtime_config, "user_lm_profiles_dir", lambda: user_root)

    raw = load_runtime_toml(bundled_path)

    assert raw["lm"]["api_base"] == "https://bundled.example/api"
    assert raw["lm"]["model"] == "bundled/model"

"""The accuracy of a run, from the CLI to the page the web viewer loads."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import pytest

import rlmbenchy.workbench.runner as runner_module
from rlmbenchy.cli import main
from rlmbenchy.logger.batch_summary import (
    build_batch_summary,
    load_batch_summary,
    write_batch_summary,
)
from rlmbenchy.visualizers.web.server import DEFAULT_STATIC_DIR, _build_handler
from rlmbenchy.workbench.config import ReplSpec
from tests.browsecomp_encoding import encode_row
from tests.lm_wire import NativeWire


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, check=False, text=True, timeout=300
    )


@pytest.fixture(scope="module")
def docker_image() -> str:
    """The image of the default REPL, pulled before a run has to wait for it."""
    if shutil.which("docker") is None or _docker("info").returncode != 0:
        # A silent skip in CI would look like a pass.
        if os.getenv("CI"):
            pytest.fail("The Docker REPL tests need Docker")
        pytest.skip("The Docker REPL tests need Docker")
    image = ReplSpec().docker_image
    if _docker("image", "inspect", image).returncode != 0:
        pulled = _docker("pull", image)
        assert pulled.returncode == 0, pulled.stderr
    return image


@pytest.fixture(params=["local", "docker"])
def repl(request: pytest.FixtureRequest) -> str:
    """Both REPL backends, as `docker` is the default one of a run."""
    if request.param == "docker":
        request.getfixturevalue("docker_image")
    return request.param


def _write_config(
    tmp_path: Path, workload: str, task_limit: int, repl: str = "local"
) -> Path:
    path = tmp_path / "run.toml"
    path.write_text(
        f"""
workload = "{workload}"
task_limit = {task_limit}
log_dir = "{tmp_path / "logs"}"
max_iterations = 2
adapter_mode = "chat"

[lm]
api_base = "http://127.0.0.1:9/v1"
model = "openai/made-up"
api_key = "test-key"

[repl]
backend = "{repl}"
""",
        encoding="utf-8",
    )
    return path


def _serve_rows(monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]]) -> None:
    monkeypatch.setattr("datasets.load_dataset", lambda *_args, **_kwargs: rows)


def _answer_by_question(
    wire: NativeWire, answers: dict[str, str], repl: str = "local"
) -> None:
    """Let the model's code look up the question it was given.

    A question that is not listed fails in the REPL until the budget runs out.
    So does every question when the code does not run where it should.
    """
    place = "import os\n" + (
        "assert os.path.exists('/.dockerenv')"
        if repl == "docker"
        else f"assert os.getppid() == {os.getpid()}"
    )
    wire.answer = lambda _body: (
        "[[ ## reasoning ## ]]\nKnown.\n\n"
        f"[[ ## code ## ]]\n```python\n{place}\n"
        f"SUBMIT(answer={answers!r}[question])\n```\n\n"
        "[[ ## completed ## ]]"
    )


def _viewer_payload(log_dir: Path, log_name: str) -> dict[str, Any]:
    handler = _build_handler(static_dir=DEFAULT_STATIC_DIR, log_dir=log_dir)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/api/run?log={log_name}"
        with urlopen(url, timeout=10) as response:
            return json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _only_summary(log_dir: Path) -> dict[str, Any]:
    (path,) = log_dir.glob("batch_*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_browsecomp_run_reports_its_accuracy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native_wire: NativeWire,
    capsys: pytest.CaptureFixture[str],
    repl: str,
) -> None:
    golds = {
        "Which university?": "Made-Up University",
        "Which year?": "1988",
        "Which town?": "Nowhere",
        "Which river?": None,
    }
    _serve_rows(
        monkeypatch,
        [
            encode_row({"query_id": str(index), "query": query, "answer": gold})
            for index, (query, gold) in enumerate(golds.items())
        ],
    )
    _answer_by_question(
        native_wire,
        {
            "Which university?": "The answer is made-up university.",
            "Which year?": "1989",
            "Which river?": "Unknown",
        },
        repl,
    )

    main(["run", "--config", str(_write_config(tmp_path, "browsecomp_plus", 4, repl))])

    log_dir = tmp_path / "logs"
    written = _only_summary(log_dir)
    summary = written["summary"]
    assert [task["correctness"] for task in written["tasks"]] == [
        True,
        False,
        False,
        None,
    ]
    assert summary["n_tasks"] == 4
    assert (summary["correct_count"], summary["scored_count"]) == (1, 3)
    assert summary["correctness_rate"] == pytest.approx(1 / 3)
    assert summary["unscored_count"] == 1
    assert summary["not_completed_count"] == 0
    assert summary["finalized_count"] == 3
    assert summary["finalization_rate"] == pytest.approx(3 / 4)
    assert summary["tasks_with_exec_error"] == 1

    printed = capsys.readouterr().out
    assert "1/3 (33.3%)" in printed
    assert "unscored" in printed

    for task in written["tasks"]:
        shown = _viewer_payload(log_dir, task["log_file"])["batch_summary"]
        assert shown["summary"] == summary


def test_oolong_run_scores_the_answer_format_the_question_asks_for(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native_wire: NativeWire,
    repl: str,
) -> None:
    rows = [
        ("Most common label?", "['incorrect']", "LABEL"),
        ("Least common label?", "['correct']", "LABEL"),
        ("How many are ham?", "[41]", "NUMERIC"),
    ]
    _serve_rows(
        monkeypatch,
        [
            {
                "id": index,
                "question": question,
                "answer": gold,
                "answer_type": f"ANSWER_TYPE.{kind}",
                "context_window_text": "made up",
            }
            for index, (question, gold, kind) in enumerate(rows)
        ],
    )
    _answer_by_question(
        native_wire,
        {
            "Most common label?": "Label: incorrect",
            "Least common label?": "Label: incorrect",
            "How many are ham?": "Answer: 41",
        },
        repl,
    )

    main(["run", "--config", str(_write_config(tmp_path, "oolong", 3, repl))])

    tasks = _only_summary(tmp_path / "logs")["tasks"]
    assert [task["correctness"] for task in tasks] == [True, False, True]


def test_a_batch_that_aborts_still_reports_what_it_finished(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native_wire: NativeWire,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _serve_rows(
        monkeypatch,
        [
            encode_row({"query_id": str(index), "query": f"Q{index}?", "answer": "yes"})
            for index in range(3)
        ],
    )
    _answer_by_question(native_wire, {"Q0?": "yes"})
    run_one_task = runner_module._run_one_task

    def _stop_at_the_second_task(*args: Any, **kwargs: Any) -> Any:
        if args[3] == 2:
            raise KeyboardInterrupt
        return run_one_task(*args, **kwargs)

    monkeypatch.setattr(runner_module, "_run_one_task", _stop_at_the_second_task)

    with pytest.raises(KeyboardInterrupt):
        main(["run", "--config", str(_write_config(tmp_path, "browsecomp_plus", 3))])

    summary = _only_summary(tmp_path / "logs")["summary"]
    assert summary["n_tasks"] == 3
    assert summary["not_completed_count"] == 2
    assert (summary["correct_count"], summary["scored_count"]) == (1, 1)
    assert re.search(r"not_completed\W+2\b", capsys.readouterr().out)


def test_a_batch_without_gold_answers_has_no_rate(tmp_path: Path) -> None:
    row = {
        "task_id": "t",
        "log_file": "rlm_t.jsonl",
        "status": "success",
        "stop_reason": "success",
        "finalized": True,
        "exec_error": None,
        "is_correct": None,
    }
    payload = build_batch_summary(
        batch_id="b1", workload="demo", task_total=1, rows=[row], elapsed_s=1.0
    )
    assert payload["summary"]["correctness_rate"] is None
    assert payload["summary"]["unscored_count"] == 1

    path = write_batch_summary(tmp_path, payload)
    assert load_batch_summary(tmp_path, "b1") == {**payload, "report_file": path.name}


def test_load_batch_summary_ignores_what_it_cannot_use(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (tmp_path / "secret.json").write_text('{"summary": {}}', encoding="utf-8")
    (log_dir / "batch_x").mkdir()
    (log_dir / "batch_half.json").write_text('{"summary": ', encoding="utf-8")
    (log_dir / "batch_list.json").write_text("[]", encoding="utf-8")

    for batch_id in (None, 7, "", "missing", "half", "list", "x/../../secret"):
        assert load_batch_summary(log_dir, batch_id) is None

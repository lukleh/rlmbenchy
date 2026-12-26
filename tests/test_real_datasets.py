"""The benchmark loaders and the scorer against the published datasets.

Made-up rows only show that the code handles what its author expected. These
tests read what the dataset publishers really store. They call no model.

The datasets are gigabytes in size, so the tests stream them and, where they go
through every row, read only the columns they need.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import datasets
import pytest

from rlmbenchy.datahub.registry import load_workload
from rlmbenchy.datahub.scoring import score_answer

pytestmark = pytest.mark.live_data

StreamColumns = Callable[..., None]


@pytest.fixture(autouse=True)
def stream(monkeypatch: pytest.MonkeyPatch) -> StreamColumns:
    """Make the loaders stream, without the login of whoever runs the tests."""
    load_dataset = datasets.load_dataset

    def _stream(*columns: str) -> None:
        only = {"columns": list(columns)} if columns else {}

        def _load(*args: Any, **kwargs: Any) -> Any:
            return load_dataset(
                *args, **(kwargs | {"streaming": True, "token": False} | only)
            )

        monkeypatch.setattr(datasets, "load_dataset", _load)

    _stream()
    return _stream


def _is_correct(answer: str, expected: dict[str, Any] | None) -> bool:
    return score_answer(answer, expected)[1]


# Every OOLONG question ends by naming the form of its answer, for example
# "in the form 'Answer: ham is [X] spam', where [X] is ...".
_ANSWER_FORM = re.compile(r"in the form '(.+?)'(?=,? where|\.)")
_PLACEHOLDER = re.compile(
    r"\[month\] \[year\]|\[X\]|(?<=^Label: )answer$|(?<=^Answer: )number$"
)


def _in_the_form_asked_for(question: str, value: str) -> str:
    form = _ANSWER_FORM.search(question)
    assert form is not None, question
    answer, filled = _PLACEHOLDER.subn(lambda _match: value, form[1])
    assert filled == 1, question
    return answer


def _right_and_wrong(kind: str, value: str, question: str) -> tuple[str, str | None]:
    """Write a gold value as the question asks for it, and one that is wrong.

    There is no wrong label when the gold answer is a tie of all of them.
    """
    if kind == "COMPARISON":
        swapped = {"more": "less", "less": "more", "same": "more"}
        relation = re.search("more|less|same", value)
        assert relation is not None, value
        wrong = (
            "more common than"
            if relation[0] == "same"
            else value.replace(relation[0], swapped[relation[0]])
        )
        return value, wrong
    if kind in ("NUMERIC", "USER"):
        return value, str(int(value) + 1)
    if kind == "DATE":
        day = datetime.fromisoformat(value)
        return f"{day:%m/%d/%Y}", f"{day + timedelta(days=1):%m/%d/%Y}"
    if kind == "MONTH_YEAR":
        month, year = value.split()
        return value, f"{month} {int(year) + 1}"
    assert kind == "LABEL", kind
    labels = question.rpartition("one of the labels: ")[2].rstrip(".").split(", ")
    assert value in labels, question
    return value, next((label for label in labels if label != value), None)


def test_every_oolong_gold_answer_can_be_scored(stream: StreamColumns) -> None:
    """The dataset's own answers are right, and other answers are not."""
    stream("id", "question", "answer", "answer_type")
    tasks = load_workload("oolong", options={"max_rows": None}).tasks

    checked: Counter[str] = Counter()
    failures: list[str] = []
    for task in tasks:
        question = task.inputs["question"]
        expected = task.answer
        assert expected is not None, task.id
        kind = str(expected.get("answer_type")).upper()
        values = expected["values"]
        for value in values:
            right, wrong = _right_and_wrong(kind, value, question)
            if not _is_correct(_in_the_form_asked_for(question, right), expected):
                failures.append(f"{task.id}: {right!r} is right for {question!r}")
            if wrong is None or wrong in values:
                continue
            if _is_correct(_in_the_form_asked_for(question, wrong), expected):
                failures.append(f"{task.id}: {wrong!r} is wrong for {question!r}")
            checked[kind] += 1

    assert not failures, f"{len(failures)} of {len(tasks)}: {failures[:5]}"
    # A kind that went missing would otherwise pass unnoticed.
    assert set(checked) == {
        "COMPARISON",
        "DATE",
        "LABEL",
        "MONTH_YEAR",
        "NUMERIC",
        "USER",
    }
    assert len(tasks) >= 5000


def test_every_browsecomp_question_is_decoded(stream: StreamColumns) -> None:
    """Failures name only the task: the logs of CI are public, and the dataset
    is encoded so that its text never appears there."""
    stream("query_id", "query", "answer")
    tasks = load_workload("browsecomp_plus").tasks

    encoded: list[str] = []
    right_refused: list[str] = []
    wrong_accepted: list[str] = []
    golds = [str((task.answer or {}).get("value")) for task in tasks]
    for task, gold, other in zip(tasks, golds, golds[1:] + golds[:1], strict=True):
        # Encoded text is one long word.
        if len(task.inputs["question"].split()) <= 5:
            encoded.append(task.id)
        if not _is_correct(f"Exact Answer: {gold}", task.answer):
            right_refused.append(task.id)
        if other.casefold() != gold.casefold() and _is_correct(
            f"Exact Answer: {other}", task.answer
        ):
            wrong_accepted.append(task.id)

    assert (encoded, right_refused, wrong_accepted) == ([], [], [])
    assert len(golds) >= 800


@pytest.mark.parametrize(
    ("workload", "question_field", "id_field"),
    [
        ("browsecomp_plus", "question", "query_id"),
        ("longbench_codeqa", "question", "task_id"),
        ("longcot", "prompt", None),
        ("oolong", "question", "task_id"),
        ("oolong_pairs", "question", "task_id"),
    ],
)
def test_a_task_comes_with_its_question_and_text(
    workload: str, question_field: str, id_field: str | None
) -> None:
    options = {} if workload == "browsecomp_plus" else {"max_rows": 1}
    bundle = load_workload(workload, task_limit=1, options=options)

    (task,) = bundle.tasks
    # Counted first, so that a failure does not print the text.
    question_words = len(task.inputs[question_field].split())
    assert question_words > 5
    if id_field is None:
        return
    # The text is only reachable through the tool the model gets.
    (tool,) = bundle.tools
    text_words = len(str(tool(**{id_field: task.inputs[id_field]})).split())
    assert text_words > 100


def test_subtitles_are_paired_with_their_translation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # An archive that is cached already would hide that the address is gone.
    monkeypatch.setenv("RLMBENCHY_CACHE_DIR", str(tmp_path))
    bundle = load_workload("open_subtitles", options={"max_rows": 20})

    (tool,) = bundle.tools
    sources = "".join(str(tool(task_id=task.id)) for task in bundle.tasks)
    golds = "".join(str((task.answer or {}).get("value")) for task in bundle.tasks)
    assert len(bundle.tasks) == 20
    assert re.search("[a-z]", sources)
    assert not re.search("[\u0900-\u097f]", sources)
    assert re.search("[\u0900-\u097f]", golds)

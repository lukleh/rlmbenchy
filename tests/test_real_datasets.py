"""The benchmark loaders and the scorer against the published datasets.

Made-up rows only show that the code handles what its author expected. These
tests read what the dataset publishers really store, and take the right answers
from there, not from what the loaders made of it. They call no model.

The datasets are gigabytes in size, so the tests stream them and, where they go
through every row, read only the columns they need.
"""

from __future__ import annotations

import ast
import contextlib
import re
import traceback
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import datasets
import pytest

from rlmbenchy.datahub.registry import load_workload
from rlmbenchy.datahub.scoring import score_answer
from tests.browsecomp_encoding import decode

pytestmark = pytest.mark.live_data

Rows = list[dict[str, Any]]


def _stream(*args: Any, **kwargs: Any) -> Any:
    """Load a dataset without downloading it, and without anyone's login."""
    return _load_dataset(*args, **(kwargs | {"streaming": True, "token": False}))


_load_dataset = datasets.load_dataset


@pytest.fixture(autouse=True)
def _loaders_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets, "load_dataset", _stream)
    # Otherwise every load also reports to a download counter on another host.
    monkeypatch.setattr(datasets.config, "HF_UPDATE_DOWNLOAD_COUNTS", False)


@pytest.fixture
def published_rows(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Rows]:
    """Read some columns of every row, and give the loaders the same rows."""

    def _read(dataset_id: str, *columns: str) -> Rows:
        rows = [
            dict(row)
            for row in _stream(
                dataset_id, "default", split="test", columns=list(columns)
            )
        ]

        def _load(*args: Any, split: str, **_kwargs: Any) -> Rows:
            assert (*args, split) == (dataset_id, "default", "test")
            return rows

        monkeypatch.setattr(datasets, "load_dataset", _load)
        return rows

    return _read


@contextlib.contextmanager
def _no_dataset_text_in_errors() -> Iterator[None]:
    """Report an error by its type and place only.

    The logs of CI are public, and BrowseComp-Plus is encoded so that its text
    never appears in plain text online. A traceback of pytest shows arguments.
    """
    try:
        yield
    except Exception as exc:  # any error at all could carry the text
        place = traceback.extract_tb(exc.__traceback__)[-1]
        message = f"{type(exc).__name__} in {place.filename}:{place.lineno}"
        # Without `from None`, pytest would print the original error as well.
        raise pytest.fail.Exception(message, pytrace=False) from None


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


def _published_golds(answer: str) -> list[Any]:
    """Read a published answer: "['ham']", "[7]" or "[datetime.date(2023, 1, 2)]"."""
    date = re.fullmatch(r"\[datetime\.date(\(\d+, \d+, \d+\))\]", answer)
    if date is not None:
        return [datetime(*ast.literal_eval(date[1]))]  # noqa: DTZ001
    return ast.literal_eval(answer)


def _right_and_wrong(kind: str, golds: list[Any], question: str) -> tuple[Any, str]:
    """Write the gold answers as the question asks for them, and a wrong one."""
    if kind == "LABEL":
        labels = question.rpartition("one of the labels: ")[2].rstrip(".").split(", ")
        assert set(golds) <= set(labels), question
        # When every label is right, only something else is wrong.
        others = [label for label in labels if label not in golds]
        return golds, (others or ["no such label"])[0]
    (gold,) = golds
    if kind == "COMPARISON":
        opposite = {"more": "less", "less": "more"}
        relation = gold.split()[0]
        if relation in opposite:
            return golds, gold.replace(relation, opposite[relation])
        assert "same frequency" in gold, gold
        return golds, "more common than"
    if kind in ("NUMERIC", "USER"):
        return [str(gold)], str(gold + 1)
    if kind == "DATE":
        return [f"{gold:%m/%d/%Y}"], f"{gold + timedelta(days=1):%m/%d/%Y}"
    assert kind == "MONTH_YEAR", kind
    month, year = gold.split()
    return golds, f"{month} {int(year) + 1}"


def test_every_oolong_gold_answer_can_be_scored(
    published_rows: Callable[..., Rows],
) -> None:
    """The dataset's own answers are right, and other answers are not."""
    rows = published_rows(
        "oolongbench/oolong-synth", "id", "question", "answer", "answer_type"
    )
    tasks = load_workload("oolong", options={"max_rows": None}).tasks

    assert [task.metadata["source_id"] for task in tasks] == [
        str(row["id"]) for row in rows
    ]
    checked: Counter[str] = Counter()
    failures: list[str] = []
    for row, task in zip(rows, tasks, strict=True):
        question = row["question"]
        assert task.inputs["question"] == question.strip()
        kind = row["answer_type"].removeprefix("ANSWER_TYPE.")
        rights, wrong = _right_and_wrong(
            kind, _published_golds(row["answer"]), question
        )
        failures += [
            f"{task.id}: {right!r} is right for {question!r}"
            for right in rights
            if not _is_correct(_in_the_form_asked_for(question, right), task.answer)
        ]
        if _is_correct(_in_the_form_asked_for(question, wrong), task.answer):
            failures.append(f"{task.id}: {wrong!r} is wrong for {question!r}")
        checked[kind] += 1

    assert not failures, f"{len(failures)} for {len(tasks)} tasks: {failures[:5]}"
    # A kind that went missing would otherwise pass unnoticed.
    kinds = {"COMPARISON", "DATE", "LABEL", "MONTH_YEAR", "NUMERIC", "USER"}
    assert set(checked) == kinds
    assert len(rows) >= 5000


def test_every_browsecomp_question_and_answer_is_decoded(
    published_rows: Callable[..., Rows],
) -> None:
    misread: list[str] = []
    right_refused: list[str] = []
    wrong_accepted: list[str] = []
    with _no_dataset_text_in_errors():
        rows = published_rows("Tevatron/browsecomp-plus", "query_id", "query", "answer")
        tasks = load_workload("browsecomp_plus").tasks
        source_ids = [task.metadata["source_query_id"] for task in tasks]
        golds = [decode(row["answer"]).strip() for row in rows]
        others = golds[1:] + golds[:1]
        for row, task, gold, other in zip(rows, tasks, golds, others, strict=False):
            if task.inputs["question"] != decode(row["query"]).strip():
                misread.append(task.id)
            if not _is_correct(f"Exact Answer: {gold}", task.answer):
                right_refused.append(task.id)
            if other.casefold() != gold.casefold() and _is_correct(
                f"Exact Answer: {other}", task.answer
            ):
                wrong_accepted.append(task.id)

    assert source_ids == [row["query_id"] for row in rows]
    assert (misread, right_refused, wrong_accepted) == ([], [], [])
    assert len(source_ids) >= 800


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
    with _no_dataset_text_in_errors():
        bundle = load_workload(workload, task_limit=1, options=options)
        (task,) = bundle.tasks
        question_words = len(task.inputs[question_field].split())
        text_words = None
        if id_field is not None:
            # The text is only reachable through the tool the model gets.
            (tool,) = bundle.tools
            text = str(tool(**{id_field: task.inputs[id_field]}))
            text_words = len(text.split())

    # Encoded text has hardly any words.
    assert question_words > 5
    assert text_words is None or text_words > 100


def test_subtitles_are_paired_with_their_translation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # An archive that is cached already would hide that the address is gone.
    monkeypatch.setenv("RLMBENCHY_CACHE_DIR", str(tmp_path))
    bundle = load_workload("open_subtitles", options={"max_rows": 20})

    (archive,) = tmp_path.rglob("*.zip")
    with zipfile.ZipFile(archive) as published:
        english, hindi = (
            published.read(f"OpenSubtitles.en-hi.{language}").decode().split("\n")
            for language in ("en", "hi")
        )
    (tool,) = bundle.tools
    pairs = [
        (str(tool(task_id=task.id)).strip(), (task.answer or {}).get("value"))
        for task in bundle.tasks
    ]
    # The same lines side by side, without those that are empty on one side.
    lines = [(left.strip(), right.strip()) for left, right in zip(english, hindi)]
    assert pairs == [pair for pair in lines if all(pair)][:20]
    assert re.search("[a-z]", "".join(source for source, _ in pairs))
    assert re.search("[\u0900-\u097f]", "".join(gold for _, gold in pairs))

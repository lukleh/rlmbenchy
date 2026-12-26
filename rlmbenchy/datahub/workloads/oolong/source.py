"""OOLONG source helpers shared by the workload and local entrypoints."""

import ast
import re
from collections.abc import Iterator
from typing import Any

from rlmbenchy.datahub.workloads.support.hf import coerce_expected, iter_rows
from rlmbenchy.datahub.workloads.support.task_selection import (
    assert_unique_task_payload_ids,
    canonical_task_id,
    normalize_task_id_filter,
    task_id_matches,
)

DEFAULT_DATASET_ID = "oolongbench/oolong-synth"
DEFAULT_WORKLOAD_CONFIG = "default"
DEFAULT_EXAMPLE_CONFIG = "default"
DEFAULT_SPLIT = "test"


_DATE_GOLD = re.compile(r"\[datetime\.date\((\d+), (\d+), (\d+)\)\]")
_COMPARISON_FORM = re.compile(r"'Answer: (.+?) is \[X\] (.+?)', where")


def extract_question(row: dict[str, Any]) -> str:
    return str(row.get("question") or "").strip()


def extract_answer(row: dict[str, Any]) -> str:
    return str(row.get("answer") or "").strip()


def parse_gold_values(answer: str) -> list[str] | None:
    """Unwrap a gold answer such as ``['incorrect']``, ``[41]`` or a date.

    Returns None for a gold answer that is not a list literal.
    """
    if not answer.startswith("["):
        return None
    date = _DATE_GOLD.fullmatch(answer)
    if date is not None:
        year, month, day = (int(part) for part in date.groups())
        return [f"{year:04d}-{month:02d}-{day:02d}"]
    try:
        values = ast.literal_eval(answer)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Unreadable OOLONG gold answer: {answer!r}") from exc
    if not isinstance(values, list) or not values:
        raise ValueError(f"Unreadable OOLONG gold answer: {answer!r}")
    return [str(value) for value in values]


def expected_for_row(row: dict[str, Any], score_kind: str) -> dict[str, Any]:
    answer = extract_answer(row)
    values = parse_gold_values(answer)
    if values is None:
        return coerce_expected(answer, score_kind)
    answer_type = str(row.get("answer_type") or "").rpartition(".")[2].lower()
    expected: dict[str, Any] = {
        "kind": "oolong",
        "answer_type": answer_type or "label",
        "values": values,
    }
    if answer_type == "comparison":
        # The answer names both sides, and "B is less common than A" is the
        # same finding as "A is more common than B".
        form = _COMPARISON_FORM.search(extract_question(row))
        if form is not None:
            expected["subject"], expected["reference"] = form.groups()
    return expected


def extract_context(row: dict[str, Any]) -> str:
    return str(row.get("context_window_text") or "").strip()


def task_id_for_row(row: dict[str, Any], *, index: int, config: str, split: str) -> str:
    source_id = str(row.get("id") or "").strip()
    if source_id:
        return canonical_task_id("oolong", config, split, f"row_{index:05d}", source_id)
    return canonical_task_id("oolong", config, split, f"row_{index:05d}")


def oolong_row_to_task(
    row: dict[str, Any],
    *,
    index: int,
    config: str,
    split: str,
    score_kind: str = "exact",
) -> dict[str, Any] | None:
    question = extract_question(row)
    answer = extract_answer(row)
    context = extract_context(row)
    if not question or not answer:
        return None

    task_id = task_id_for_row(row, index=index, config=config, split=split)
    source_id = str(row.get("id") or "").strip() or None
    return {
        "task_id": task_id,
        "category": "oolong",
        "query": question,
        "context": context,
        "expected": expected_for_row(row, score_kind),
        "dataset_meta": {
            "source": "oolong",
            "config": config,
            "split": split,
            "row_index": index,
            "source_id": source_id,
        },
    }


def iter_oolong_tasks(
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    config: str = DEFAULT_WORKLOAD_CONFIG,
    split: str = DEFAULT_SPLIT,
    score_kind: str = "exact",
    max_rows: int | None = 50,
    token: str | None = None,
    task_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    task_id_filter = normalize_task_id_filter(task_id)
    rows = iter_rows(
        dataset_id=dataset_id,
        config=config,
        split=split,
        max_rows=None if task_id_filter else max_rows,
        token=token,
    )
    for index, row in enumerate(rows):
        raw_task_id = task_id_for_row(row, index=index, config=config, split=split)
        if not task_id_matches(raw_task_id, task_id_filter):
            continue
        task = oolong_row_to_task(
            row,
            index=index,
            config=config,
            split=split,
            score_kind=score_kind,
        )
        if task is not None:
            yield task
            if task_id_filter:
                break


def load_oolong_tasks(
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    config: str = DEFAULT_WORKLOAD_CONFIG,
    split: str = DEFAULT_SPLIT,
    score_kind: str = "exact",
    max_rows: int | None = 50,
    token: str | None = None,
) -> list[dict[str, Any]]:
    tasks = list(
        iter_oolong_tasks(
            dataset_id=dataset_id,
            config=config,
            split=split,
            score_kind=score_kind,
            max_rows=max_rows,
            token=token,
        )
    )
    if not tasks:
        raise RuntimeError("No OOLONG tasks were loaded.")
    assert_unique_task_payload_ids(tasks, scope="oolong")
    return tasks


__all__ = [
    "DEFAULT_DATASET_ID",
    "DEFAULT_EXAMPLE_CONFIG",
    "DEFAULT_SPLIT",
    "DEFAULT_WORKLOAD_CONFIG",
    "expected_for_row",
    "extract_answer",
    "extract_context",
    "extract_question",
    "iter_oolong_tasks",
    "load_oolong_tasks",
    "oolong_row_to_task",
    "parse_gold_values",
    "task_id_for_row",
]

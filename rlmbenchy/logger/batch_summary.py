"""Batch summary file: the accuracy of one multi-task run.

The runner writes it next to the per-task logs, and the web viewer shows it
for every log of that batch. See ``docs/LOGS.md`` for what the counts cover.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _batch_summary_path(log_dir: Path, batch_id: str) -> Path:
    return log_dir / f"batch_{batch_id}.json"


def build_batch_summary(
    *,
    batch_id: str,
    workload: str,
    task_total: int,
    rows: Sequence[dict[str, Any]],
    elapsed_s: float,
) -> dict[str, Any]:
    """Summarize the evaluated ``rows`` of a batch of ``task_total`` tasks.

    The rate covers the tasks that have a gold answer. A task that failed or
    gave no answer counts there as wrong. Tasks without a gold answer, and
    tasks the batch never completed, are counted apart from the rate.
    """
    scored = [row for row in rows if row["is_correct"] is not None]
    correct_count = sum(1 for row in scored if row["is_correct"])
    finalized_count = sum(1 for row in rows if row["finalized"])
    return {
        "batch_id": batch_id,
        "workload": workload,
        "summary": {
            "n_tasks": task_total,
            "not_completed_count": task_total - len(rows),
            "finalized_count": finalized_count,
            "finalization_rate": finalized_count / task_total if task_total else 0.0,
            "tasks_with_exec_error": sum(1 for row in rows if row["exec_error"]),
            "scored_count": len(scored),
            "unscored_count": len(rows) - len(scored),
            "correct_count": correct_count,
            "correctness_rate": correct_count / len(scored) if scored else None,
            "elapsed_s": round(elapsed_s, 3),
        },
        "tasks": [
            {
                "task_id": row["task_id"],
                "log_file": row["log_file"],
                "status": row["status"],
                "stop_reason": row["stop_reason"],
                "finalized": row["finalized"],
                "correctness": row["is_correct"],
            }
            for row in rows
        ],
    }


def write_batch_summary(log_dir: Path, payload: dict[str, Any]) -> Path:
    path = _batch_summary_path(log_dir, payload["batch_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def load_batch_summary(log_dir: Path, batch_id: Any) -> dict[str, Any] | None:
    """Load the summary of a batch, or None when there is no usable one."""
    # The id comes from a log file, so it must not be able to name a path.
    if not isinstance(batch_id, str) or not re.fullmatch(r"[\w-]+", batch_id):
        return None
    path = _batch_summary_path(log_dir, batch_id)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("summary"), dict):
        return None
    return {**payload, "report_file": path.name}


__all__ = ["build_batch_summary", "load_batch_summary", "write_batch_summary"]

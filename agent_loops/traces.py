"""Traces: one JSON line per run, written by the verification loop's caller
and read by the learning loop."""
from __future__ import annotations

import json
import time
from pathlib import Path


def record(path: str | Path, task_id: str, result: dict,
           lessons: list[str] | None = None) -> None:
    """Append one run to the trace file.

    `lessons` are the standing lessons the agent had for this run. Recording
    them lets the learning loop compare runs before and after a lesson.
    Each attempt keeps its "run" summary (steps, tool calls, tokens) when the
    worker provided one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"time": time.time(), "task_id": task_id, "passed": result["passed"],
             "stop_reason": result.get("stop_reason"), "lessons": list(lessons or []),
             "attempts": result["attempts"]}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def load(path: str | Path, since: float | None = None) -> list[dict]:
    """Every run in the trace file, or only those recorded at or after `since`
    (a Unix time), so old behaviour stops counting once the agent has changed."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        runs = [json.loads(line) for line in handle if line.strip()]
    return runs if since is None else [r for r in runs if r.get("time", 0) >= since]

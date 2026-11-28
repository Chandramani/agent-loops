"""Traces: one JSON line per run, written by the verification loop's caller
and read by the learning loop."""
from __future__ import annotations

import json
import time
from pathlib import Path


def record(path: str | Path, task_id: str, result: dict) -> None:
    """Append one run to the trace file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"time": time.time(), "task_id": task_id, "passed": result["passed"],
             "attempts": result["attempts"]}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def load(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

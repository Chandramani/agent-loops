"""Loop 4: the learning loop.

The first three loops improve one run. This one improves the agent between
runs. It reads the traces, finds the checks that keep failing on the first
attempt, and turns each into a standing instruction in a lessons file. The
agent reads that file at the start of every run.

Lessons come from the `lesson` text on each check, so a person decides in
advance what the agent may be told. Nothing a model wrote is added unreviewed.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .verify import Check


def summarize(traces: list[dict]) -> dict:
    """Pass rates and how often each check failed on the first attempt."""
    runs = len(traces)
    first_try = sum(1 for t in traces if t["attempts"] and not t["attempts"][0]["failures"])
    first_attempt_failures = Counter(
        failure["check"] for t in traces if t["attempts"]
        for failure in t["attempts"][0]["failures"])
    return {"runs": runs,
            "passed": sum(1 for t in traces if t["passed"]),
            "passed_first_try": first_try,
            "average_attempts": sum(len(t["attempts"]) for t in traces) / runs if runs else 0.0,
            "first_attempt_failures": dict(first_attempt_failures.most_common())}


def propose_lessons(summary: dict, checks: list[Check], min_share: float = 0.3) -> list[str]:
    """Lessons for checks that failed first time in at least `min_share` of runs."""
    if not summary["runs"]:
        return []
    by_name = {check.name: check for check in checks}
    lessons = []
    for name, count in summary["first_attempt_failures"].items():
        check = by_name.get(name)
        if check and check.lesson and count / summary["runs"] >= min_share:
            lessons.append(check.lesson)
    return lessons


def read_lessons(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        return []
    return [line[2:].strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("- ")]


def apply_lessons(path: str | Path, lessons: list[str]) -> list[str]:
    """Append lessons that aren't already in the file. Returns the ones added."""
    path = Path(path)
    existing = read_lessons(path)
    added = [lesson for lesson in dict.fromkeys(lessons) if lesson not in existing]
    if added:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for lesson in added:
                handle.write(f"- {lesson}\n")
    return added


def instructions_with_lessons(base: str, path: str | Path) -> str:
    """The agent's instructions, plus whatever it has learned so far."""
    lessons = read_lessons(path)
    if not lessons:
        return base
    return base + "\n\nLessons from earlier runs:\n" + "\n".join(f"- {l}" for l in lessons)

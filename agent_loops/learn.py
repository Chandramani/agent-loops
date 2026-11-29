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
    """Pass rates and how often each check failed on the first attempt.

    `checked` counts the runs where each check applied. Traces written before
    attempts recorded "checked" count every run for every check that failed.
    """
    runs = len(traces)
    first_try = sum(1 for t in traces if t["attempts"] and not t["attempts"][0]["failures"])
    first_attempt_failures = Counter(
        failure["check"] for t in traces if t["attempts"]
        for failure in t["attempts"][0]["failures"])
    checked = Counter(name for t in traces if t["attempts"]
                      for name in t["attempts"][0].get("checked", []))
    for name in first_attempt_failures:
        if name not in checked:  # older traces: assume it applied to every run
            checked[name] = runs
    return {"runs": runs,
            "passed": sum(1 for t in traces if t["passed"]),
            "passed_first_try": first_try,
            "average_attempts": sum(len(t["attempts"]) for t in traces) / runs if runs else 0.0,
            "first_attempt_failures": dict(first_attempt_failures.most_common()),
            "checked": dict(checked)}


def first_try_failure_rates(traces: list[dict]) -> dict[str, float]:
    """For each check, the share of runs it applied to where it failed first time."""
    summary = summarize(traces)
    rates = {name: 0.0 for name in summary["checked"]}
    for name, count in summary["first_attempt_failures"].items():
        rates[name] = count / max(summary["checked"].get(name, summary["runs"]), 1)
    return rates


def compare(before: list[dict], after: list[dict]) -> dict[str, dict]:
    """First-try failure rate per check, before and after: {check: {"before", "after"}}."""
    old, new = first_try_failure_rates(before), first_try_failure_rates(after)
    return {name: {"before": old.get(name, 0.0), "after": new.get(name, 0.0)}
            for name in sorted(set(old) | set(new))}


def regressions(before: list[dict], after: list[dict], min_share: float = 0.3) -> list[str]:
    """Checks that rarely failed first time before, and often do after.

    A rise from below `min_share` to at least `min_share` usually means a
    change to the agent's instructions, such as new lessons, broke something
    that used to work. This only reports; it changes nothing.
    """
    if not before or not after:
        return []
    return [name for name, rate in compare(before, after).items()
            if rate["before"] < min_share <= rate["after"]]


def tokens(traces: list[dict]) -> dict[str, int]:
    """Total tokens across every attempt that recorded a worker run."""
    total = {"input_tokens": 0, "output_tokens": 0}
    for trace in traces:
        for attempt in trace["attempts"]:
            for key in total:
                total[key] += ((attempt.get("run") or {}).get("usage") or {}).get(key, 0)
    return total


def propose_lessons(summary: dict, checks: list[Check], min_share: float = 0.3,
                    min_runs: int = 10) -> list[str]:
    """Lessons for checks that failed first time in at least `min_share` of the runs
    they applied to, once they've applied to at least `min_runs` runs.

    `min_runs` is the evidence needed before acting: with 3 runs, a single
    failure is 33%, which is noise. The examples lower it because each round
    has only a few requests.
    """
    if not summary["runs"]:
        return []
    by_name = {check.name: check for check in checks}
    lessons = []
    for name, count in summary["first_attempt_failures"].items():
        check = by_name.get(name)
        applied = summary.get("checked", {}).get(name, summary["runs"]) or summary["runs"]
        if check and check.lesson and applied >= min_runs and count / applied >= min_share:
            lessons.append(check.lesson)
    return lessons


def retirement_candidates(traces: list[dict], checks: list[Check], lessons: list[str],
                          quiet_runs: int = 10) -> list[str]:
    """Lessons whose check hasn't failed first time in the last `quiet_runs` runs it applied to.

    A quiet check may mean the lesson works, or that the agent no longer needs
    it. Only removing it and measuring can tell, so these are candidates for a
    removal test, not lessons to drop.
    """
    by_lesson = {c.lesson: c.name for c in checks if c.lesson}
    candidates = []
    for lesson in lessons:
        name = by_lesson.get(lesson)
        if name is None:
            continue
        applied = [t for t in traces if t["attempts"]
                   and name in t["attempts"][0].get("checked", [name])][-quiet_runs:]
        if len(applied) >= quiet_runs and not any(
                f["check"] == name for t in applied for f in t["attempts"][0]["failures"]):
            candidates.append(lesson)
    return candidates


def remove_lesson(path: str | Path, lesson: str) -> bool:
    """Remove one lesson from the lessons file. Returns whether it was there."""
    path = Path(path)
    if not path.exists():
        return False
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if not (line.startswith("- ") and line[2:].strip() == lesson)]
    path.write_text("".join(kept), encoding="utf-8")
    return len(kept) != len(lines)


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

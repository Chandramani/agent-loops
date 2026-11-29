"""Loop 2: the verification loop.

A worker produces output. Checks score it against explicit criteria. If any
check fails, the failures are sent back as feedback and the worker tries again,
up to a fixed number of attempts.

A worker is any function that takes a prompt and returns text, so a hand-written
agent loop, a deep agent or a plain model call all fit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

Worker = Callable[[str], str]


@dataclass(frozen=True)
class Check:
    """One criterion. `test` returns "" on a pass, or a message describing the failure.

    `applies(task)` limits the check to some tasks. Where it doesn't apply, the
    check isn't run, and the learning loop doesn't count it, so a check about
    briefs is judged only on brief requests.
    """
    name: str
    test: Callable[[dict, str], str]
    lesson: str = ""  # standing instruction to add if this check keeps failing
    applies: Callable[[dict], bool] | None = None  # None: every task


def evaluate(checks: list[Check], task: dict, output: str) -> list[dict]:
    """Run every check and return the failures as [{"check": name, "message": text}].

    A check that raises counts as a failure of that check, so one broken check
    can't sink the whole run.
    """
    failures = []
    for check in checks:
        if not _applies(check, task):
            continue
        try:
            message = check.test(task, output)
        except Exception as error:
            message = f"Check crashed: {type(error).__name__}: {error}"
        if message:
            failures.append({"check": check.name, "message": message})
    return failures


def run_with_verification(worker: Worker, checks: list[Check], task: dict,
                          max_attempts: int = 3,
                          retry_prompt: Callable[[str, str, list[dict]], str] | None = None) -> dict:
    """Return {"passed", "output", "best_attempt", "stop_reason", "attempts"}.

    `output` is the best attempt: fewest failures, the later one on a tie.
    `stop_reason` is "passed", "no_progress" (the same checks failed twice in a
    row, so another retry is unlikely to help) or "max_attempts".
    Each attempt is {"output", "failures", "checked"} ("checked" names the
    checks that applied to this task), plus "run" when the worker exposes
    a `last_run` summary (steps, stop reason, tool calls, tokens).

    `retry_prompt(original, output, failures)` builds the prompt for the next
    attempt. The default shows the previous attempt and asks for a corrected
    version; an agent that writes files can be told to revise them in place.

    `task` needs a "prompt" key. Checks can read any other keys they need.
    """
    attempts: list[dict] = []
    prompt = task["prompt"]
    stop_reason = "max_attempts"
    for _ in range(max_attempts):
        output = worker(prompt)
        attempt = {"output": output, "failures": evaluate(checks, task, output),
                   "checked": [c.name for c in checks if _applies(c, task)]}
        run = getattr(worker, "last_run", None)
        if run is not None:
            attempt["run"] = run
        attempts.append(attempt)
        if not attempt["failures"]:
            stop_reason = "passed"
            break
        if len(attempts) > 1 and _failed(attempts[-1]) == _failed(attempts[-2]):
            stop_reason = "no_progress"
            break
        prompt = (retry_prompt or _retry_prompt)(task["prompt"], output, attempt["failures"])
    best = min(range(len(attempts)), key=lambda i: (len(attempts[i]["failures"]), -i))
    return {"passed": not attempts[best]["failures"], "output": attempts[best]["output"],
            "best_attempt": best, "stop_reason": stop_reason, "attempts": attempts}


def _applies(check: Check, task: dict) -> bool:
    return check.applies is None or bool(check.applies(task))


def _failed(attempt: dict) -> set[str]:
    return {failure["check"] for failure in attempt["failures"]}


def _retry_prompt(original: str, output: str, failures: list[dict]) -> str:
    problems = "\n".join(f"- {f['message']}" for f in failures)
    return (f"{original}\n\nYour previous attempt:\n{output}\n\n"
            f"It was rejected for these reasons:\n{problems}\n\n"
            "Write a corrected version. Return only the corrected version.")

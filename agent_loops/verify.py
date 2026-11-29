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

    A non-blocking check is a warning: it's reported, fed back and learned
    from, but an output that fails only warnings still passes.
    """
    name: str
    test: Callable[[dict, str], str]
    lesson: str = ""  # standing instruction to add if this check keeps failing
    applies: Callable[[dict], bool] | None = None  # None: every task
    blocking: bool = True  # False: a warning, reported but not a reason to reject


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
            failure = {"check": check.name, "message": message}
            if not check.blocking:
                failure["blocking"] = False
            failures.append(failure)
    return failures


def run_with_verification(worker: Worker, checks: list[Check], task: dict,
                          max_attempts: int = 3,
                          retry_prompt: Callable[[str, str, list[dict]], str] | None = None,
                          escalate: Worker | None = None) -> dict:
    """Return {"passed", "output", "best_attempt", "stop_reason", "warnings",
    "escalated", "attempts"}.

    An output passes when no blocking check fails; failed warnings are listed
    in "warnings". `output` is the best attempt: fewest blocking failures, then
    fewest failures, the later one on a tie. `stop_reason` is "passed",
    "no_progress" (the same checks failed twice in a row, so another retry is
    unlikely to help) or "max_attempts".

    `escalate` is a stronger worker for the last try. When every earlier
    attempt failed, it makes one more attempt, so a cheap model does most of
    the work and a costly one only what the cheap one couldn't. "escalated"
    says whether it ran.

    Each attempt is {"output", "failures", "checked"} ("checked" names the
    checks that applied to this task), plus "run" when the worker exposes
    a `last_run` summary (steps, stop reason, tool calls, tokens), and
    "escalated": True on the escalated attempt.

    `retry_prompt(original, output, failures)` builds the prompt for the next
    attempt. The default shows the previous attempt and asks for a corrected
    version; an agent that writes files can be told to revise them in place.

    `task` needs a "prompt" key. Checks can read any other keys they need.
    """
    attempts: list[dict] = []
    prompt = task["prompt"]
    stop_reason = "max_attempts"

    def attempt_with(current: Worker, prompt: str, escalated: bool = False) -> dict:
        output = current(prompt)
        attempt = {"output": output, "failures": evaluate(checks, task, output),
                   "checked": [c.name for c in checks if _applies(c, task)]}
        run = getattr(current, "last_run", None)
        if run is not None:
            attempt["run"] = run
        if escalated:
            attempt["escalated"] = True
        attempts.append(attempt)
        return attempt

    for _ in range(max_attempts):
        attempt = attempt_with(worker, prompt)
        if not _blocking(attempt):
            stop_reason = "passed"
            break
        if len(attempts) > 1 and _failed(attempts[-1]) == _failed(attempts[-2]):
            stop_reason = "no_progress"
            break
        prompt = (retry_prompt or _retry_prompt)(task["prompt"], attempt["output"],
                                                 attempt["failures"])
    escalated = False
    if escalate is not None and stop_reason != "passed":
        last = attempts[-1]
        prompt = (retry_prompt or _retry_prompt)(task["prompt"], last["output"], last["failures"])
        escalated = True
        if not _blocking(attempt_with(escalate, prompt, escalated=True)):
            stop_reason = "passed"
    best = min(range(len(attempts)),
               key=lambda i: (len(_blocking(attempts[i])), len(attempts[i]["failures"]), -i))
    chosen = attempts[best]
    return {"passed": not _blocking(chosen), "output": chosen["output"],
            "best_attempt": best, "stop_reason": stop_reason,
            "warnings": [f for f in chosen["failures"] if f.get("blocking") is False],
            "escalated": escalated, "attempts": attempts}


def _blocking(attempt: dict) -> list[dict]:
    return [f for f in attempt["failures"] if f.get("blocking", True)]


def _applies(check: Check, task: dict) -> bool:
    return check.applies is None or bool(check.applies(task))


def _failed(attempt: dict) -> set[str]:
    return {failure["check"] for failure in attempt["failures"]}


def _retry_prompt(original: str, output: str, failures: list[dict]) -> str:
    problems = "\n".join(f"- {f['message']}" for f in failures)
    return (f"{original}\n\nYour previous attempt:\n{output}\n\n"
            f"It was rejected for these reasons:\n{problems}\n\n"
            "Write a corrected version. Return only the corrected version.")

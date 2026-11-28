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
    """One criterion. `test` returns "" on a pass, or a message describing the failure."""
    name: str
    test: Callable[[dict, str], str]
    lesson: str = ""  # standing instruction to add if this check keeps failing


def evaluate(checks: list[Check], task: dict, output: str) -> list[dict]:
    """Run every check and return the failures as [{"check": name, "message": text}]."""
    failures = []
    for check in checks:
        message = check.test(task, output)
        if message:
            failures.append({"check": check.name, "message": message})
    return failures


def run_with_verification(worker: Worker, checks: list[Check], task: dict,
                          max_attempts: int = 3) -> dict:
    """Return {"passed", "output", "attempts": [{"output", "failures"}, ...]}.

    `task` needs a "prompt" key. Checks can read any other keys they need.
    """
    attempts: list[dict] = []
    prompt = task["prompt"]
    for _ in range(max_attempts):
        output = worker(prompt)
        failures = evaluate(checks, task, output)
        attempts.append({"output": output, "failures": failures})
        if not failures:
            return {"passed": True, "output": output, "attempts": attempts}
        prompt = _retry_prompt(task["prompt"], output, failures)
    return {"passed": False, "output": attempts[-1]["output"], "attempts": attempts}


def _retry_prompt(original: str, output: str, failures: list[dict]) -> str:
    problems = "\n".join(f"- {f['message']}" for f in failures)
    return (f"{original}\n\nYour previous attempt:\n{output}\n\n"
            f"It was rejected for these reasons:\n{problems}\n\n"
            "Write a corrected version. Return only the corrected version.")

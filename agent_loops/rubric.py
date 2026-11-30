"""A model grader inside the verification loop.

Rule checks catch what has a right answer: a subject line, a date format, a
fact missing from the notes. They can't judge what a person would, such as
whether the next step is obvious or the tone is right. A rubric is a short
list of pass/fail questions for a grader model to answer about the output.

`rubric_checks` turns a rubric into ordinary `Check` objects, one per
criterion. The verification loop, traces, lessons and regression alerts then
handle each criterion exactly like a rule check, and nothing else changes.

A grader is any function `grade(task, output, criteria)` that returns
{criterion_name: {"pass": bool, "gap": str}}. `claude.claude_grader` is the
hand-written one; `langchain_grader.langchain_grader` uses a framework judge.
The grader is called once per output and the verdicts are shared by all the
criterion checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .verify import Check

Grade = Callable[[dict, str, list["Criterion"]], dict]


@dataclass(frozen=True)
class Criterion:
    """One pass/fail question for the grader.

    `question` should be answerable from the output and the task alone, and
    specific enough that two people would agree. `lesson` is the standing
    instruction the learning loop adds if this criterion keeps failing.
    `applies(task)` limits the criterion to some tasks, as on `Check`; the
    grader is asked only about criteria that apply.
    """
    name: str
    question: str
    lesson: str = ""
    applies: Callable[[dict], bool] | None = None  # None: every task


def rubric_checks(criteria: list[Criterion], grade: Grade,
                  view: Callable[[dict, str], str] | None = None) -> list[Check]:
    """One Check per criterion, all sharing a single grader call per output.

    `view(task, output)` chooses what the grader sees. By default it's the
    output; an agent that writes files can show the grader those files.
    """
    cache: dict = {"key": None, "verdicts": None, "error": None}

    def verdicts(task: dict, output: str) -> dict:
        work = view(task, output) if view else output
        key = (id(task), output, work)  # files can change while the reply stays the same
        if cache["key"] != key:
            cache.update(key=key, verdicts=None, error=None)
            relevant = [c for c in criteria if c.applies is None or c.applies(task)]
            try:
                cache["verdicts"] = grade(task, work, relevant) if relevant else {}
            except Exception as error:  # one failed grader call, not one per criterion
                cache["error"] = error
        if cache["error"] is not None:
            raise cache["error"]
        return cache["verdicts"]

    def make_test(criterion: Criterion):
        def test(task: dict, output: str) -> str:
            verdict = verdicts(task, output).get(criterion.name)
            if not isinstance(verdict, dict) or "pass" not in verdict:
                return f"The grader gave no verdict on {criterion.name}."
            if verdict["pass"]:
                return ""
            gap = (verdict.get("gap") or "").strip()
            return gap or f"Fails: {criterion.question}"
        return test

    return [Check(c.name, make_test(c), c.lesson, c.applies) for c in criteria]


GRADER_INSTRUCTIONS = """You grade an AI agent's work against a rubric.

For each criterion, first write your reasoning: check the work against each part of the criterion, including what it says does and doesn't count. Then decide pass or fail from that reasoning:
- Pass only if the work fully meets the criterion. If you have to stretch to say yes, it fails.
- Judge only what the criterion asks. Other problems don't affect it.
- For a fail, the gap says exactly what is missing or wrong, in one or two sentences the agent \
can act on, quoting the work where it helps. For a pass, the gap is an empty string."""


def grader_prompt(task: dict, output: str, criteria: list[Criterion]) -> str:
    """The user message for a grader: the task, the work and the rubric."""
    rubric = "\n".join(f"- {c.name}: {c.question}" for c in criteria)
    return (f"<task>\n{task['prompt']}\n</task>\n\n<work>\n{output}\n</work>\n\n"
            f"<rubric>\n{rubric}\n</rubric>\n\nGrade the work on every criterion.")


def verdict_schema(criteria: list[Criterion]) -> dict:
    """JSON schema for the grader's reply: {criterion: {"reasoning", "pass", "gap"}}.

    "reasoning" comes first on purpose: a model writes fields in order, and one
    that states its verdict before reasoning tends to argue for a verdict it has
    already committed to, even when its own reasoning then contradicts it.
    """
    verdict = {"type": "object",
               "properties": {"reasoning": {"type": "string"}, "pass": {"type": "boolean"},
                              "gap": {"type": "string"}},
               "required": ["reasoning", "pass", "gap"], "additionalProperties": False}
    return {"type": "object",
            "properties": {c.name: verdict for c in criteria},
            "required": [c.name for c in criteria],
            "additionalProperties": False}

"""The same rubric grader, built on a framework judge for comparison.

`openevals.create_llm_as_judge` handles the prompt template, the model call and
parsing for you. It judges one criterion per call, so a rubric of three
criteria costs three calls per output where `claude.claude_grader` makes one,
and its built-in prompt sits between you and the model. Run
`python -m examples.grader_eval --grader both` to compare the two on the same
labelled examples.

Needs `pip install -r requirements.txt` (openevals, langchain-anthropic).
"""
from __future__ import annotations

from typing import Any

from .rubric import GRADER_INSTRUCTIONS

DEFAULT_MODEL = "anthropic:claude-haiku-5-5"

JUDGE_PROMPT = """Here is a task given to an AI agent, and the agent's work.

<task>
{inputs}
</task>

<work>
{outputs}
</work>

Criterion: {criterion}

Score true only if the work fully meets the criterion. In your reasoning, if it fails, say \
exactly what is missing or wrong, in terms the agent can act on."""


def langchain_grader(model: Any = DEFAULT_MODEL):
    """A rubric grader with one openevals judge call per criterion.

    `grade.calls` and `grade.usage` count what the grader has spent.
    """
    from langchain_core.callbacks import get_usage_metadata_callback
    from openevals.llm import create_llm_as_judge

    judge = create_llm_as_judge(prompt=JUDGE_PROMPT, model=model if isinstance(model, str) else None,
                                judge=None if isinstance(model, str) else model,
                                system=GRADER_INSTRUCTIONS, feedback_key="pass")

    def grade(task: dict, output: str, criteria: list) -> dict:
        verdicts = {}
        with get_usage_metadata_callback() as usage:
            for criterion in criteria:
                result = judge(inputs=task["prompt"], outputs=output, criterion=criterion.question)
                grade.calls += 1
                verdicts[criterion.name] = to_verdict(result)
        for per_model in usage.usage_metadata.values():
            for key in grade.usage:
                grade.usage[key] += per_model.get(key, 0)
        return verdicts

    grade.calls, grade.usage = 0, {"input_tokens": 0, "output_tokens": 0}
    return grade


def to_verdict(result: dict) -> dict:
    """An openevals result {"key", "score", "comment"} as {"pass", "gap"}."""
    passed = bool(result.get("score"))
    return {"pass": passed, "gap": "" if passed else (result.get("comment") or "").strip()}

"""Check a rubric grader against hand-labelled examples before trusting it.

    python -m examples.grader_eval                      # the hand-written grader
    python -m examples.grader_eval --grader both        # compare it with the LangChain judge

A grader's mistakes become feedback the agent obeys and lessons it keeps, so it
needs its own evaluation. Each line of examples/rubrics/*.jsonl is an output a
person has labelled pass or fail per criterion: clear passes, clear fails and
cases that are easy to get wrong. This prints how often the grader agrees, each
disagreement, and what the grader spent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from examples.common import make_grader
from examples.followup_email import RUBRIC as FOLLOWUP_RUBRIC
from examples.personal_assistant.assistant import RUBRIC as ASSISTANT_RUBRIC

RUBRICS = {"followup_email": FOLLOWUP_RUBRIC, "personal_assistant": ASSISTANT_RUBRIC}
TRUST_AT = 5 / 6  # use a model-graded criterion in the learning loop only above this


def evaluate_grader(grade, examples: dict[str, list[dict]]) -> dict:
    """Run `grade` on every labelled example. Returns agreement per criterion and disagreements."""
    agree: dict[str, list[bool]] = {}
    disagreements = []
    for rubric_name, rows in examples.items():
        by_name = {c.name: c for c in RUBRICS[rubric_name]}
        for row in rows:
            criteria = [by_name[name] for name in row["expected"]]
            verdicts = grade({"prompt": row["prompt"]}, row["work"], criteria)
            for name, expected in row["expected"].items():
                got = bool((verdicts.get(name) or {}).get("pass"))
                agree.setdefault(name, []).append(got == expected)
                if got != expected:
                    disagreements.append({"example": row["id"], "criterion": name,
                                          "expected": expected, "got": got,
                                          "gap": (verdicts.get(name) or {}).get("gap", "")})
    return {"agreement": {name: (sum(v), len(v)) for name, v in agree.items()},
            "disagreements": disagreements}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grader", choices=["custom", "langchain", "both"], default="custom")
    parser.add_argument("--grader-model", default="claude-haiku-5-5")
    args = parser.parse_args()

    folder = Path(__file__).parent / "rubrics"
    examples = {name: [json.loads(line) for line in (folder / f"{name}.jsonl").read_text().splitlines()
                       if line.strip()] for name in RUBRICS}
    total = sum(len(rows) for rows in examples.values())
    kinds = ["custom", "langchain"] if args.grader == "both" else [args.grader]
    for kind in kinds:
        grade = make_grader(kind, args.grader_model)
        result = evaluate_grader(grade, examples)
        print(f"\n{kind} grader on {args.grader_model}: {total} labelled examples, "
              f"{grade.calls} calls, {grade.usage['input_tokens']:,} tokens in, "
              f"{grade.usage['output_tokens']:,} out")
        for name, (hits, n) in result["agreement"].items():
            verdict = "ok to learn from" if hits / n >= TRUST_AT else "don't trust its lessons yet"
            print(f"  {name:18} {hits}/{n} agree   {verdict}")
        for d in result["disagreements"]:
            print(f"  ✗ {d['example']} / {d['criterion']}: expected "
                  f"{'pass' if d['expected'] else 'fail'}, got {'pass' if d['got'] else 'fail'}"
                  + (f"  ({d['gap'][:140]})" if d["gap"] else ""))


if __name__ == "__main__":
    main()

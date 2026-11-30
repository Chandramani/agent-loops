"""Check a rubric grader against hand-labelled examples before trusting it.

    python -m examples.grader_eval                      # the hand-written grader
    python -m examples.grader_eval --grader both        # compare it with the LangChain judge
    python -m examples.grader_eval --repeat 3           # is it stable, not just right once?

A grader's mistakes become feedback the agent obeys and lessons it keeps, so it
needs its own evaluation. Each line of examples/rubrics/*.jsonl is an output a
person has labelled pass or fail per criterion: clear passes, clear fails and
cases that are easy to get wrong. This prints how often the grader agrees, each
disagreement, and what the grader spent.

A grader model can give different verdicts on the same output from one run to
the next. With --repeat N the check runs N times: a criterion is trusted only if
it meets the bar in every run, and examples whose verdict changed between runs
are listed as unstable.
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


def repeated(results: list[dict]) -> dict:
    """Combine several evaluate_grader results.

    Returns {"runs": {criterion: [(hits, n), ...]}, "trusted": {criterion: bool},
    "unstable": [(example, criterion)]}: trusted means every run met TRUST_AT;
    unstable pairs got different verdicts in different runs.
    """
    runs: dict[str, list] = {}
    for result in results:
        for name, score in result["agreement"].items():
            runs.setdefault(name, []).append(score)
    trusted = {name: all(hits / n >= TRUST_AT for hits, n in scores) for name, scores in runs.items()}
    wrong = [{(d["example"], d["criterion"]) for d in r["disagreements"]} for r in results]
    every = set().union(*wrong) if wrong else set()
    unstable = sorted(pair for pair in every if not all(pair in w for w in wrong))
    return {"runs": runs, "trusted": trusted, "unstable": unstable}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grader", choices=["custom", "langchain", "both"], default="custom")
    parser.add_argument("--grader-model", default="claude-haiku-5-5")
    parser.add_argument("--repeat", type=int, default=1, help="run the check this many times")
    args = parser.parse_args()

    folder = Path(__file__).parent / "rubrics"
    examples = {name: [json.loads(line) for line in (folder / f"{name}.jsonl").read_text().splitlines()
                       if line.strip()] for name in RUBRICS}
    total = sum(len(rows) for rows in examples.values())
    kinds = ["custom", "langchain"] if args.grader == "both" else [args.grader]
    for kind in kinds:
        grade = make_grader(kind, args.grader_model)
        results = [evaluate_grader(grade, examples) for _ in range(args.repeat)]
        print(f"\n{kind} grader on {args.grader_model}: {total} labelled examples x {args.repeat} "
              f"run(s), {grade.calls} calls, {grade.usage['input_tokens']:,} tokens in, "
              f"{grade.usage['output_tokens']:,} out")
        combined = repeated(results)
        for name, scores in combined["runs"].items():
            shown = ", ".join(f"{hits}/{n}" for hits, n in scores)
            verdict = "ok to learn from" if combined["trusted"][name] else "don't trust its lessons yet"
            print(f"  {name:18} {shown:24} {verdict}")
        for i, result in enumerate(results, 1):
            for d in result["disagreements"]:
                print(f"  ✗ run {i}: {d['example']} / {d['criterion']}: expected "
                      f"{'pass' if d['expected'] else 'fail'}, got {'pass' if d['got'] else 'fail'}"
                      + (f"  ({d['gap'][:140]})" if d["gap"] else ""))
        if args.repeat > 1:
            unstable = combined["unstable"]
            print(f"  unstable (verdict changed between runs): "
                  + (", ".join(f"{e} / {c}" for e, c in unstable) if unstable else "none"))

if __name__ == "__main__":
    main()

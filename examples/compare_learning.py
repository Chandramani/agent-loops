"""Compare the two ways the learning loop can learn, on the same requests.

    python -m examples.compare_learning                         # follow-up emails
    python -m examples.compare_learning --example assistant     # the personal assistant

Runs the example twice: once with pre-written lessons chosen by data
(`--learn lessons`), once with an analyst model proposing edits to the
instructions (`--learn analyst`, proposals auto-approved so it runs unattended).
Both are scored each round on the training requests they learn from and on
held-out requests they never see in learning. Results vary between runs, as
with any live model.
"""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--example", choices=["followup", "assistant"], default="followup")
    parser.add_argument("--rounds", type=int, default=3)
    args, extra = parser.parse_known_args()

    if args.example == "followup":
        from examples.followup_email import run
        base = ["--rounds", str(args.rounds)] + extra
    else:
        from examples.personal_assistant.assistant import run
        base = ["--rounds", str(args.rounds), "--approve", "yes"] + extra

    reports = {}
    for mode in ("lessons", "analyst"):
        print(f"\n===== learning with {mode} =====")
        reports[mode] = run(base + ["--learn", mode, "--proposals", "yes"])

    print("\n===== comparison: passed first try (training | held-out), input tokens =====")
    for mode, report in reports.items():
        cells = []
        for r in report["rounds"]:
            held = f"{r['heldout'][0]}/{r['heldout'][1]}" if r["heldout"] else "-"
            cells.append(f"R{r['round']}: {r['train'][0]}/{r['train'][1]} | {held}, "
                         f"{r['tokens']['input_tokens']:,}")
        extra_cost = report.get("analyst_usage")
        print(f"  {mode:8} " + "   ".join(cells)
              + (f"   analyst: {extra_cost['input_tokens']:,} in, {extra_cost['output_tokens']:,} out"
                 if extra_cost else ""))
        for change in report["changes"]:
            if change.get("lessons"):
                print(f"           after R{change['round']}: {len(change['lessons'])} lessons added")
            elif change.get("text"):
                state = "applied" if change["approved"] else "rejected"
                print(f"           after R{change['round']}: edit {state} for "
                      f"{', '.join(change['issues'])}: {change['text'][:110]}...")


if __name__ == "__main__":
    main()

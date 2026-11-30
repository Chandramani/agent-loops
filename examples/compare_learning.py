"""Compare the two ways the learning loop can learn, on the same requests.

    python -m examples.compare_learning                         # one run of each mode
    python -m examples.compare_learning --repeats 5 --output runs/comparison.json
    python -m examples.compare_learning --example assistant     # the personal assistant

Runs the example with pre-written lessons chosen by data (`--learn lessons`)
and with an analyst model proposing edits to the instructions (`--learn
analyst`, proposals auto-approved so it runs unattended). Both are scored each
round on the training requests they learn from and on held-out requests they
never see in learning.

One run of each says little: a live model varies, and a single held-out email
flipping moves a small rate a lot. With --repeats N each mode runs N times. The
learning effect of a run is its last round's held-out first-try pass rate
minus its first round's (round 1 runs before any learning, so it's the run's
own control). Intervals come from a bootstrap over held-out calls and runs.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# USD per million tokens (input, output), checked 2026-11-30. Used only for estimates.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}


def outcomes(report: dict) -> dict:
    """{call: (first round passed, last round passed)} for the held-out calls of one run."""
    rounds = [r for r in report["rounds"] if r.get("heldout_calls")]
    if not rounds:
        return {}
    first, last = rounds[0]["heldout_calls"], rounds[-1]["heldout_calls"]
    return {call: (first[call]["passed_first_try"], last[call]["passed_first_try"])
            for call in first if call in last}


def rate(pairs: list[tuple[bool, bool]], which: int) -> float:
    return sum(p[which] for p in pairs) / len(pairs) if pairs else 0.0


def bootstrap(runs_by_mode: dict[str, list[dict]], samples: int = 2000, seed: int = 42) -> dict:
    """Learning effect per mode, and analyst minus lessons, with 95% intervals.

    Each resample draws held-out calls with replacement, and for each mode draws
    runs with replacement, so both sources of variation are in the interval.
    """
    rng = random.Random(seed)
    calls = sorted(set.intersection(*(set(run) for runs in runs_by_mode.values() for run in runs)))

    def effect(runs, chosen_calls):
        pairs = [run[c] for run in runs for c in chosen_calls]
        return rate(pairs, 1) - rate(pairs, 0)

    point = {mode: effect(runs, calls) for mode, runs in runs_by_mode.items()}
    draws = {mode: [] for mode in runs_by_mode}
    diffs = []
    for _ in range(samples):
        chosen = [rng.choice(calls) for _ in calls]
        values = {}
        for mode, runs in runs_by_mode.items():
            picked = [rng.choice(runs) for _ in runs]
            values[mode] = effect(picked, chosen)
            draws[mode].append(values[mode])
        if {"lessons", "analyst"} <= set(values):
            diffs.append(values["analyst"] - values["lessons"])

    def interval(values):
        values = sorted(values)
        return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]

    result = {"calls": len(calls), "samples": samples, "seed": seed,
              "effect": {mode: {"point": point[mode], "ci95": interval(draws[mode])}
                         for mode in runs_by_mode}}
    if diffs:
        result["analyst_minus_lessons"] = {"point": point["analyst"] - point["lessons"],
                                           "ci95": interval(diffs)}
    return result


def cost(report: dict, agent_model: str, grader_model: str, analyst_model: str) -> dict:
    """Tokens and estimated dollars for one run, split by who spent them."""
    def usd(usage, model):
        price = PRICES.get(model)
        if not usage or not price:
            return 0.0
        return (usage.get("input_tokens", 0) * price[0] + usage.get("output_tokens", 0) * price[1]) / 1e6

    agent = {"input_tokens": 0, "output_tokens": 0}
    for r in report["rounds"]:
        for usage in (r["tokens"], r.get("heldout_tokens") or {}):
            for k in agent:
                agent[k] += usage.get(k, 0)
    grader = report.get("grader_usage") or {}
    analyst = report.get("analyst_usage") or {}
    parts = {"agent": usd(agent, agent_model), "grader": usd(grader, grader_model),
             "analyst": usd(analyst, analyst_model)}
    return {"tokens": {"agent": agent, "grader": grader, "analyst": analyst},
            "usd": {**parts, "total": sum(parts.values())}}


def summarise(results: dict) -> str:
    """A markdown summary of a --repeats comparison."""
    lines = ["| Mode | Runs | Held-out first try, round 1 | Last round | Learning effect (95% interval) | Cost per run |",
             "|---|---:|---:|---:|---:|---:|"]
    for mode, runs in results["runs"].items():
        pairs = [p for run in runs for p in run["outcomes"].values()]
        e = results["bootstrap"]["effect"][mode]
        per_run = sum(run["cost"]["usd"]["total"] for run in runs) / len(runs)
        lines.append(f"| {mode} | {len(runs)} | {rate(pairs, 0):.0%} | {rate(pairs, 1):.0%} | "
                     f"{e['point']:+.0%} [{e['ci95'][0]:+.0%}, {e['ci95'][1]:+.0%}] | ${per_run:.3f} |")
    diff = results["bootstrap"].get("analyst_minus_lessons")
    if diff:
        lines += ["", f"Analyst minus lessons: {diff['point']:+.0%} "
                      f"[{diff['ci95'][0]:+.0%}, {diff['ci95'][1]:+.0%}] over "
                      f"{results['bootstrap']['calls']} held-out calls."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--example", choices=["followup", "assistant"], default="followup")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1, help="runs of each mode")
    parser.add_argument("--output", type=Path, help="write all results as JSON (and a .md summary)")
    parser.add_argument("--resume", action="store_true",
                        help="keep the runs already in --output and add new ones")
    args, extra = parser.parse_known_args()

    if args.example == "followup":
        from examples.followup_email import run
        base = ["--rounds", str(args.rounds)] + extra
    else:
        from examples.personal_assistant.assistant import run
        base = ["--rounds", str(args.rounds), "--approve", "yes"] + extra

    def option(name, default):
        return extra[extra.index(name) + 1] if name in extra else default

    models = (option("--model", "claude-haiku-5-5"), option("--grader-model", "claude-haiku-5-5"),
              option("--analyst-model", "claude-sonnet-5-5"))
    results = {"rounds": args.rounds, "runs": {"lessons": [], "analyst": []}}
    if args.resume and args.output and args.output.exists():
        results = json.loads(args.output.read_text())
    for repeat in range(args.repeats):
        for mode in ("lessons", "analyst"):
            print(f"\n===== learning with {mode} (run {len(results['runs'][mode]) + 1}) =====")
            report = run(base + ["--learn", mode, "--proposals", "yes"])
            results["runs"][mode].append({"report": report, "outcomes": outcomes(report),
                                          "cost": cost(report, *models)})
            if args.output:  # save after every run, so a long comparison can resume
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(_jsonable(results), indent=1))

    runs_by_mode = {mode: [run["outcomes"] for run in runs]
                    for mode, runs in results["runs"].items() if runs}
    if all(any(run) for run in runs_by_mode.values()):
        results["bootstrap"] = bootstrap(runs_by_mode)
        summary = summarise(results)
        print("\n===== comparison =====\n" + summary)
        if args.output:
            args.output.write_text(json.dumps(_jsonable(results), indent=1))
            args.output.with_suffix(".md").write_text(summary + "\n")
    _print_rounds(results)


def _jsonable(results: dict) -> dict:
    """Outcome keys are tuples of bools; JSON wants lists."""
    copy = json.loads(json.dumps(results, default=list))
    return copy


def _print_rounds(results: dict) -> None:
    print("\n===== per run: passed first try (training | held-out) =====")
    for mode, runs in results["runs"].items():
        for i, run in enumerate(runs, 1):
            report = run["report"]
            cells = [f"R{r['round']}: {r['train'][0]}/{r['train'][1]} | "
                     + (f"{r['heldout'][0]}/{r['heldout'][1]}" if r["heldout"] else "-")
                     for r in report["rounds"]]
            print(f"  {mode:8} run {i}: " + "   ".join(cells)
                  + f"   ${run['cost']['usd']['total']:.3f}")


if __name__ == "__main__":
    main()

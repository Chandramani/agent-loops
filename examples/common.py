"""Pieces shared by the examples."""
from __future__ import annotations


def make_grader(kind: str, model: str):
    """A rubric grader by name: "custom" (hand-written), "langchain" (openevals) or "none"."""
    if kind == "none":
        return None
    if kind == "custom":
        from agent_loops.claude import claude_grader
        return claude_grader(model=model.split(":", 1)[-1])
    from agent_loops.langchain_grader import langchain_grader
    return langchain_grader(model=model if ":" in model else f"anthropic:{model}")


def usage_since(grade, before: dict) -> str:
    """The grader's tokens since `before`, for a per-round line."""
    if grade is None:
        return ""
    spent = {k: grade.usage[k] - before.get(k, 0) for k in grade.usage}
    return f"  grader: {spent['input_tokens']:,} in, {spent['output_tokens']:,} out"


# ---- the round runner shared by both examples ---------------------------------

import json
from pathlib import Path
from typing import Callable

from agent_loops import analyst, events, learn, traces


def describe(result: dict) -> str:
    """One line about a verified run: attempts, first failures, tools, skills, approvals."""
    runs = [a.get("run") or {} for a in result["attempts"]]
    first = [f["check"] for f in result["attempts"][0]["failures"]]
    tools = sorted({t for r in runs for t in r.get("tool_calls", [])} - {"read_file", "ls", "glob", "grep"})
    skills = sorted({s for r in runs for s in r.get("skills_read", [])})
    asked = [f"{a['tool']}:{'yes' if a['approved'] else 'no'}" for a in runs[-1].get("approvals", [])]
    return (f"passed={result['passed']} attempts={len(result['attempts'])}"
            + (" (escalated)" if result.get("escalated") else "")
            + (f" ({result['stop_reason']})" if not result["passed"] else "")
            + (f"  first attempt failed: {', '.join(first)}" if first else "")
            + (f"  tools: {', '.join(tools)}" if tools else "")
            + (f"  skills: {', '.join(skills)}" if skills else "")
            + (f"  approvals: {', '.join(asked)}" if asked else ""))


def run_rounds(*, work: Path, train: list[dict], holdout: list[dict],
               start: Callable[[int, str], Callable[[dict], dict]], checks: list,
               learn_mode: str, lessons_file: Path, instructions_file: Path,
               analyze=None, approve_proposal=None, grade=None, rounds: int = 3,
               min_runs: int = 2, patience: int = 1, draft=None) -> dict:
    """Rounds of: handle the training requests as events, score the held-out ones, learn.

    `start(round_number, "train" | "heldout")` sets up a worker for that set and
    returns a handler that verifies one request and returns the result.
    Learning reads only the training traces. Held-out requests are never
    learned from, so their first-try rate shows whether learning generalises.
    `learn_mode` is "lessons" (pre-written lessons chosen by data) or
    "analyst" (a model proposes an edit to the instructions; a person approves).

    It stops when every training request passes first time, after `rounds`,
    or after `patience` rounds that don't beat the best training score so far.
    In lessons mode, a lesson whose check has gone quiet is tested by running
    the held-out requests without it, and removed only if they do no worse.
    Requests that still fail after every attempt are written to review/.
    With `draft` (a check drafter), a model reads the outputs that passed and
    proposes new rubric criteria for problems no check caught, into
    proposed_checks.md, for a person to review.
    """
    inbox, report = work / "inbox", {"learn": learn_mode, "rounds": [], "changes": []}
    previous: list[dict] = []
    all_train: list[dict] = []
    best, stale = -1.0, 0
    for number in range(1, rounds + 1):
        print(f"Round {number}: " + ("requests arrive as events (loop 3), each verified (loop 2)"
                                     if number == 1 else "the same requests, after learning"))
        grader_before = dict(grade.usage) if grade else {}
        in_force = learn.read_lessons(lessons_file) + [
            c["text"] for c in report["changes"] if c.get("approved")]
        this_round = _run_set(work / f"train-{number}.jsonl", inbox, f"r{number}", train,
                              start(number, "train"), in_force)
        summary, used = learn.summarize(this_round), learn.tokens(this_round)
        print(f"  passed first try: {summary['passed_first_try']}/{summary['runs']}"
              f"  tokens: {used['input_tokens']:,} in, {used['output_tokens']:,} out"
              + usage_since(grade, grader_before))
        held = []
        if holdout:
            held = _run_set(work / f"heldout-{number}.jsonl", inbox, f"r{number}h", holdout,
                            start(number, "heldout"), in_force, indent="    ")
            held_summary = learn.summarize(held)
            print(f"  held-out (never learned from): passed first try "
                  f"{held_summary['passed_first_try']}/{held_summary['runs']}")
        rates = learn.compare(previous, this_round)
        for name in learn.regressions(previous, this_round):
            print(f"  ! regression: {name} failed first time in {rates[name]['before']:.0%} of "
                  f"runs before the last change, {rates[name]['after']:.0%} after")
        report["rounds"].append({
            "round": number, "train": [summary["passed_first_try"], summary["runs"]],
            "heldout": [learn.summarize(held)["passed_first_try"], len(held)] if held else None,
            # Per held-out call, so comparisons can resample calls rather than rounds.
            "heldout_calls": {t["task_id"]: {
                "passed_first_try": bool(t["attempts"]) and not t["attempts"][0]["failures"],
                "failed": [f["check"] for f in t["attempts"][0]["failures"]] if t["attempts"] else []}
                for t in held},
            "tokens": used, "heldout_tokens": learn.tokens(held) if held else None,
            "failure_rates": learn.first_try_failure_rates(this_round)})
        previous = this_round
        all_train += this_round
        if not summary["runs"]:
            print("No request was handled. Stopping.")
            break
        rate = summary["passed_first_try"] / summary["runs"]
        stale = 0 if rate > best else stale + 1
        best = max(best, rate)
        if summary["passed_first_try"] == summary["runs"]:
            print("Every training request passed on the first attempt. Nothing left to learn.")
            break
        if number == rounds:
            print(f"Stopped after {rounds} rounds.")
            break
        if number > 1 and stale >= patience:
            print(f"No round beat the best training score ({best:.0%}) for {stale} round(s). "
                  f"Stopping: more of the same learning isn't helping.")
            break
        if learn_mode == "lessons":
            print("Learning (loop 4): pre-written lessons for checks that keep failing")
            added = learn.apply_lessons(
                lessons_file, learn.propose_lessons(summary, checks, min_runs=min_runs))
            print("".join(f"  + {lesson}\n" for lesson in added).rstrip("\n")
                  or "  (no new lessons: the failures are already covered, too rare, "
                     f"or seen in fewer than {min_runs} runs)")
            retired = _retirement_test(number, all_train, checks, lessons_file, holdout,
                                       start, inbox, work, held, 2 * min_runs)
            report["changes"].append({"round": number, "lessons": added, "retired": retired})
        else:
            _analyst_step(number, this_round, instructions_file, analyze, approve_proposal,
                          work, report)
    if draft is not None and all_train:
        _draft_checks(all_train, checks, draft, work, report)
    if analyze is not None:
        report["analyst_usage"] = dict(analyze.usage)
    if grade is not None:
        report["grader_usage"] = dict(grade.usage)
    return report


def _retirement_test(number, all_train, checks, lessons_file, holdout, start, inbox, work,
                     held, quiet_runs) -> list[str]:
    """Test one quiet lesson: rerun the held-out requests without it, keep it out only
    if they do no worse. Returns the lessons removed."""
    current = learn.read_lessons(lessons_file)
    candidates = learn.retirement_candidates(all_train, checks, current, quiet_runs=quiet_runs)
    if not candidates or not holdout or not held:
        return []
    lesson = candidates[0]
    print(f"Retirement test: '{lesson}' has gone quiet; held-out requests without it:")
    saved = lessons_file.read_text(encoding="utf-8")
    learn.remove_lesson(lessons_file, lesson)
    without = _run_set(work / f"retire-{number}.jsonl", inbox, f"r{number}x", holdout,
                       start(number, "retire"), learn.read_lessons(lessons_file), indent="    ")
    with_rate = learn.summarize(held)["passed_first_try"]
    without_rate = learn.summarize(without)["passed_first_try"]
    if without_rate >= with_rate:
        print(f"  removed: {without_rate}/{len(without)} first try without it, "
              f"{with_rate}/{len(held)} with it")
        return [lesson]
    lessons_file.write_text(saved, encoding="utf-8")
    print(f"  kept: {without_rate}/{len(without)} first try without it, "
          f"{with_rate}/{len(held)} with it")
    return []


def _run_set(trace_file: Path, inbox: Path, tag: str, requests: list[dict],
             handle: Callable[[dict], dict], in_force: list[str], indent: str = "  ") -> list[dict]:
    """Drop each request into the inbox as an event, handle them, return their traces."""
    inbox.mkdir(exist_ok=True)
    for n, request in enumerate(requests, start=1):
        event = {"type": "request", "payload": request}
        (inbox / f"{tag}-{n:02d}-{request['id']}.json").write_text(json.dumps(event))

    def on_request(payload: dict) -> None:
        result = handle(payload)
        traces.record(trace_file, payload["id"], result, lessons=in_force)
        print(f"{indent}{payload['id']}: {describe(result)}")
        for failure in result.get("warnings", []):
            print(f"{indent}    ~ warning, {failure['check']}: {failure['message']}")
        if not result["passed"]:
            for failure in result["attempts"][result["best_attempt"]]["failures"]:
                print(f"{indent}    - {failure['check']}: {failure['message']}")
            _to_review(trace_file.parent / "review", f"{tag}-{payload['id']}", payload, result)

    events.run_once(inbox, {"request": on_request})
    for error_file in sorted((inbox / "failed").glob("*.error.txt")):
        print(f"{indent}FAILED {error_file.name}: {error_file.read_text().strip()}")
        error_file.rename(error_file.with_suffix(".seen"))
    return traces.load(trace_file)


def _draft_checks(all_train, checks, draft, work, report) -> None:
    print("Drafting checks: a model looks for problems no check caught in outputs that passed")
    drafted = analyst.draft_checks(all_train, checks, draft)
    if drafted is None:
        print("  (too few passing outputs to read)")
        return
    path = analyst.write_proposed_checks(drafted, work / "proposed_checks.md")
    for p in drafted["proposals"]:
        print(f"  ? {p['name']}: {p['question']}")
    if not drafted["proposals"]:
        print("  (nothing with verbatim evidence from two or more requests)")
    print(f"  for review: {path}")
    report["proposed_checks"] = [p["name"] for p in drafted["proposals"]]
    report["drafter_usage"] = dict(draft.usage)


def _to_review(folder: Path, name: str, payload: dict, result: dict) -> None:
    """A request that failed every attempt goes to a person, with what was tried."""
    folder.mkdir(exist_ok=True)
    best = result["attempts"][result["best_attempt"]]
    lines = [f"# Needs review: {payload['id']}", "", "## Request", "",
             payload.get("text") or payload.get("notes", ""), "",
             f"## Best attempt ({result['best_attempt'] + 1} of {len(result['attempts'])}"
             + (", escalated" if best.get("escalated") else "") + ")", "", "```", best["output"],
             "```", "", "## Still failing", ""]
    lines += [f"- {f['check']}: {f['message']}" for f in best["failures"]]
    (folder / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _analyst_step(number, this_round, instructions_file, analyze, approve_proposal, work, report):
    print("Learning (loop 4): the analyst reads the traces and proposes an edit")
    instructions = instructions_file.read_text(encoding="utf-8")
    change = analyst.propose_change(this_round, instructions, analyze)
    if change is None:
        print("  (no proposal: no check failed often enough to look into)")
        report["changes"].append({"round": number, "proposal": None})
        return
    proposal = analyst.write_proposal(change, instructions, work / f"proposal-round{number}.md")
    if not change["issues"]:
        print(f"  (no proposal applied: no issue was backed by two or more different requests;"
              f" see {proposal})")
        for r in change["rejected"]:
            print(f"    - {r.get('observation', '')[:100]}: {r.get('reason', '')}")
        report["changes"].append({"round": number, "proposal": str(proposal), "approved": False,
                                  "issues": [], "text": ""})
        return
    issues = ", ".join(f"{i['check']} ({i.get('recurrence', '?')})" for i in change["issues"])
    print(f"  proposal: {proposal}\n  issues: {issues}\n  section: {change['target_section']}")
    approved = approve_proposal(proposal)
    if approved:
        analyst.apply_change(instructions_file, change)
        print("  approved and applied:\n    " + change["proposed_text"])
    else:
        print("  rejected: the instructions are unchanged")
    report["changes"].append({"round": number, "proposal": str(proposal), "approved": approved,
                              "issues": [i["check"] for i in change["issues"]],
                              "text": change["proposed_text"]})


def proposal_policy(choice: str):
    """--proposals ask|yes|no as an approval function."""
    return {"ask": analyst.ask_on_terminal, "yes": lambda path: True,
            "no": lambda path: False}[choice]

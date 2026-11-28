"""Example: turn sales call notes into a follow-up email, using all four loops.

    python -m examples.followup_email                      # offline, scripted worker
    python -m examples.followup_email --model anthropic:claude-sonnet-4-6   # live deep agent

Offline mode uses a scripted worker that gets the email wrong first and right
second, so the loops can be seen working without an API key. It is a stand-in,
not a model.
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

from agent_loops import events, learn, traces
from agent_loops.verify import Check, run_with_verification

INSTRUCTIONS = ("You write follow-up emails after sales calls. Use only facts from the "
                "call notes. Return the email and nothing else.")


def _has_subject(task: dict, output: str) -> str:
    return "" if re.match(r"\s*subject:\s*\S", output, re.I) else \
        "The email must start with a line beginning 'Subject:'."


def _within_length(task: dict, output: str) -> str:
    words, limit = len(output.split()), task.get("max_words", 150)
    return "" if words <= limit else f"The email is {words} words. Keep it to {limit} or fewer."


def _mentions_commitments(task: dict, output: str) -> str:
    missing = [item for item in task.get("must_mention", []) if item.lower() not in output.lower()]
    return "" if not missing else "The email leaves out: " + "; ".join(missing) + "."


def _no_placeholders(task: dict, output: str) -> str:
    found = re.findall(r"\[[^\]]+\]", output)
    return "" if not found else "Replace the placeholders: " + ", ".join(found) + "."


CHECKS = [
    Check("has_subject", _has_subject, "Start every email with a 'Subject:' line."),
    Check("within_length", _within_length, "Keep emails short: 150 words at most."),
    Check("mentions_commitments", _mentions_commitments,
          "Restate every commitment and date from the call notes."),
    Check("no_placeholders", _no_placeholders,
          "Never leave bracketed placeholders. Use the names in the notes."),
]


def build_task(payload: dict) -> dict:
    return {"prompt": "Write a follow-up email for this call.\n\nCall notes:\n" + payload["notes"],
            "must_mention": payload.get("must_mention", []),
            "max_words": payload.get("max_words", 150)}


def scripted_worker(prompt: str) -> str:
    """Stand-in for a model: forgets the subject and a commitment until told."""
    if "It was rejected" in prompt or "Lessons from earlier runs" in prompt:
        return ("Subject: Next steps after today's call\n\nHi Priya,\n\nThanks for your time today. "
                "As agreed, I'll send the security questionnaire by Friday, and we'll hold the "
                "pilot kickoff on 12 March.\n\nBest,\nSam")
    return "Hi [Name],\n\nThanks for the call. We'll hold the pilot kickoff on 12 March.\n\nBest,\nSam"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help='"provider:model" for a live deep agent')
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="agent-loops-"))
    inbox, trace_file, lessons_file = work / "inbox", work / "traces.jsonl", work / "lessons.md"
    inbox.mkdir()

    def make_worker():
        instructions = learn.instructions_with_lessons(INSTRUCTIONS, lessons_file)
        if args.model:
            from agent_loops.deep_agent import deep_agent_worker
            return deep_agent_worker(args.model, instructions)
        return lambda prompt: scripted_worker(instructions + "\n\n" + prompt)

    def on_call_notes(payload: dict) -> None:
        # Loop 1 (inside the worker) and loop 2 (verification) run here.
        result = run_with_verification(make_worker(), CHECKS, build_task(payload))
        traces.record(trace_file, payload["id"], result)
        print(f"  {payload['id']}: passed={result['passed']} attempts={len(result['attempts'])}")

    def drop_events(round_name: str) -> None:
        for n in range(1, 4):
            event = {"type": "call_notes", "payload": {
                "id": f"{round_name}-call-{n}",
                "notes": ("Call with Priya (Acme). Sam to send the security questionnaire by "
                          "Friday. Pilot kickoff agreed for 12 March."),
                "must_mention": ["security questionnaire", "Friday", "12 March"]}}
            (inbox / f"{round_name}-{n}.json").write_text(json.dumps(event), encoding="utf-8")

    print("Round 1: events arrive (loop 3), each handled with verification (loops 1 and 2)")
    drop_events("round1")
    events.run_once(inbox, {"call_notes": on_call_notes})
    before = learn.summarize(traces.load(trace_file))
    print(f"  passed first try: {before['passed_first_try']}/{before['runs']}")

    print("Learning (loop 4): recurring first-attempt failures become standing lessons")
    for lesson in learn.apply_lessons(lessons_file, learn.propose_lessons(before, CHECKS)):
        print(f"  + {lesson}")

    print("Round 2: same kind of events, agent now starts with the lessons")
    trace_file.unlink()
    drop_events("round2")
    events.run_once(inbox, {"call_notes": on_call_notes})
    after = learn.summarize(traces.load(trace_file))
    print(f"  passed first try: {after['passed_first_try']}/{after['runs']}")


if __name__ == "__main__":
    main()

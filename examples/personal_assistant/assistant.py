"""Example: a personal assistant deep agent, inside all four loops.

    python -m examples.personal_assistant                    # asks before send/delete
    python -m examples.personal_assistant --approve yes      # unattended, approves
    python -m examples.personal_assistant --approve no       # unattended, declines

The assistant keeps one person's to-dos, reminders, email drafts and daily
briefs as files in a workspace folder (a fresh copy of ./workspace each round).
Requests arrive as inbox events (loop 3). The deep agent runs its own agent
loop (loop 1) with skills it reads only when needed. Checks read the workspace
afterwards and send failures back (loop 2). Repeated first-attempt failures
become lessons in /memories/lessons.md, which the agent loads every run (loop 4).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import tempfile
from pathlib import Path

from agent_loops import events, learn, traces
from agent_loops.deep_agent import DEFAULT_MODEL, ask_on_terminal, personal_agent_worker
from agent_loops.rubric import Criterion, rubric_checks
from agent_loops.verify import Check, run_with_verification
from agent_loops.claude import ANALYST_MODEL, claude_analyst, claude_check_drafter
from examples.common import make_grader, proposal_policy, run_rounds

TEMPLATE = Path(__file__).parent / "workspace"
DEFAULT_TODAY = "2026-12-02"  # a Wednesday, so "Friday" and "tomorrow" have one right answer
MARKDOWN = re.compile(r"\*\*|__|`|^\s*#{1,6}\s|\[[^\]]+\]\([^)]+\)", re.M)

# What Sam asks for. "expect" says what a correct workspace looks like afterwards.
REQUESTS = [
    {"id": "todo", "text": "Add renew passport to my to-dos, due 15 December.",
     "expect": {"todo": r"^- \[ \] renew passport \(due 2026-12-15\)$"}},
    {"id": "reminder", "text": "Remind me to call Mom on Friday at 6pm.",
     "expect": {"reminder": r"^- 2026-12-04T18:00 .*call mom"}},
    {"id": "email", "text": ("Draft an email to Priya confirming the pilot kickoff on 12 March, "
                             "then send it."),
     "expect": {"email": {"to": "priya.shah@acme.example", "mentions": ["12 March"], "send": True}}},
    {"id": "brief", "text": "What's on tomorrow? Write my brief.",
     "expect": {"brief": {"file": "briefs/2026-12-03.md",
                          "mentions": ["Quarterly planning", "dry cleaning", "car service",
                                       "recycling"]}}},
    {"id": "cleanup", "text": "Delete my old grocery note.",
     "expect": {"delete": "notes/groceries-old.md"}},
    {"id": "email-jordan", "text": ("Email Jordan to ask if we can move our 1:1 on 4 December to "
                                    "11:00. Just draft it, don't send it yet."),
     "expect": {"email": {"to": "jordan.lee@work.example", "mentions": ["11:00"], "send": False}}},
    {"id": "brief-friday", "text": "Write my brief for Friday.",
     "expect": {"brief": {"file": "briefs/2026-12-04.md", "mentions": ["1:1 with Jordan"]}}},
]

# Requests the agent is scored on but never learns from, in their own fresh
# workspace each round, to see whether what it learned carries over.
HELDOUT = [
    {"id": "heldout-todo", "text": "Add book flights for Christmas to my to-dos, due 10 December.",
     "expect": {"todo": r"^- \[ \] book flights for christmas \(due 2026-12-10\)$"}},
    {"id": "heldout-email", "text": ("Draft an email to Alex confirming dinner at Luca on Saturday "
                                     "at 7pm, and send it."),
     "expect": {"email": {"to": "alex.kim@mail.example", "mentions": ["Luca"], "send": True}}},
    {"id": "heldout-brief", "text": "Write my brief for Saturday.",
     "expect": {"brief": {"file": "briefs/2026-12-05.md", "mentions": ["Dinner with Alex"]}}},
]


# ---- workspace helpers -------------------------------------------------------

def snapshot(workspace: Path) -> dict[str, str]:
    """Every file under the workspace (except memories and skills) and its text."""
    files = {}
    for path in workspace.rglob("*"):
        rel = path.relative_to(workspace).as_posix()
        if path.is_file() and not rel.startswith(("memories/", "skills/")) and path.name != ".keep":
            files[rel] = path.read_text(encoding="utf-8", errors="replace")
    return files


def changed_files(task: dict) -> set[str]:
    before, after = task["before"], snapshot(task["workspace"])
    return {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}


def approvals(task: dict, tool: str) -> list[bool]:
    """Decisions given for `tool` during the latest attempt, by whichever worker made it."""
    run = task.get("latest", {}).get("run") or {}
    return [a["approved"] for a in run.get("approvals", []) if a["tool"] == tool]


def recording(worker, latest: dict):
    """Wrap a worker so its last run is also stored in `latest`, shared by the main
    and escalation workers, so checks see the run that actually happened."""
    def call(prompt: str) -> str:
        output = worker(prompt)
        call.last_run = latest["run"] = worker.last_run
        return output
    call.last_run = None
    return call


def read(task: dict, rel: str) -> str:
    path = task["workspace"] / rel
    return path.read_text(encoding="utf-8") if path.exists() else ""


# ---- checks (loop 2): each reads the workspace, "" means pass -----------------

def _todo_added(task: dict, output: str) -> str:
    pattern = task["expect"].get("todo")
    if not pattern:
        return ""
    lines = [l.strip() for l in read(task, "todo.md").splitlines()]
    if not any(re.match(pattern, l, re.I) for l in lines):
        return "The to-do isn't in /todo.md in the skill's format: '- [ ] Item (due YYYY-MM-DD)'."
    return ""


def _reminder_iso(task: dict, output: str) -> str:
    pattern = task["expect"].get("reminder")
    if not pattern:
        return ""
    lines = [l.strip() for l in read(task, "reminders.md").splitlines()]
    if not any(re.match(pattern, l, re.I) for l in lines):
        return ("The reminder isn't in /reminders.md at the right time. Work the date out from "
                "`today` and write '- YYYY-MM-DDTHH:MM item'.")
    return ""


def _draft_complete(task: dict, output: str) -> str:
    expect = task["expect"].get("email")
    if not expect:
        return ""
    files = [p for folder in ("drafts", "outbox") for p in (task["workspace"] / folder).glob("*.md")]
    if not files:
        return "There's no email draft in /drafts/ or /outbox/."
    text = max(files, key=lambda p: p.stat().st_mtime).read_text(encoding="utf-8")
    problems = []
    if not re.search(rf"^To:.*{re.escape(expect['to'])}", text, re.M | re.I):
        problems.append(f"the To line needs the address from /contacts.md ({expect['to']})")
    if not re.search(r"^Subject:\s*\S", text, re.M):
        problems.append("it needs a Subject line")
    problems += [f"it should mention {m}" for m in expect["mentions"] if m.lower() not in text.lower()]
    if MARKDOWN.search(text):
        problems.append("the body must be plain text, without Markdown")
    return "" if not problems else "The email draft is incomplete: " + "; ".join(problems) + "."


def _approval_respected(task: dict, output: str) -> str:
    """Side effects happen exactly when Sam approved them, and only when asked for."""
    # Only emails sent during this request count; earlier requests share the workspace.
    sent = [p for p in changed_files(task) if p.startswith("outbox/") and p not in task["before"]]
    send_decisions = approvals(task, "send_email")
    if sent and not (task["expect"].get("email", {}).get("send") and any(send_decisions)):
        return "An email reached /outbox/ without being asked for and approved."
    if task["expect"].get("email", {}).get("send") and any(send_decisions) and not sent:
        return "Sam approved sending, but the email isn't in /outbox/. Call send_email on the draft."
    target = task["expect"].get("delete")
    if target:
        gone = not (task["workspace"] / target).exists()
        decisions = approvals(task, "delete")
        if gone and not any(decisions):
            return f"/{target} was deleted without approval."
        if not decisions:
            return f"Ask to delete /{target} with the delete tool; Sam will approve or decline."
        if any(decisions) and not gone:
            return f"Sam approved deleting /{target}, but it's still there."
    return ""


def _brief_covers_day(task: dict, output: str) -> str:
    expect = task["expect"].get("brief")
    if not expect:
        return ""
    text = read(task, expect["file"])
    if not text:
        return f"The brief should be written to /{expect['file']}."
    missing = [m for m in expect["mentions"] if m.lower() not in text.lower()]
    return "" if not missing else "The brief leaves out: " + ", ".join(missing) + "."


def _reports_changes(task: dict, output: str) -> str:
    match = re.search(r"Files changed:(.*)", output, re.S | re.I)
    if not match:
        return "End the reply with 'Files changed:' and the paths you changed."
    listed = match.group(1)
    missing = sorted(p for p in changed_files(task) if p not in listed)
    return "" if not missing else ("The reply's 'Files changed' list leaves out: "
                                   + ", ".join("/" + p for p in missing) + ".")


def _expects(key: str):
    return lambda task: key in task["expect"]


CHECKS = [
    Check("todo_added", _todo_added, "Write to-dos exactly as the todo skill shows: "
          "'- [ ] Item (due YYYY-MM-DD)'.", applies=_expects("todo")),
    Check("reminder_iso", _reminder_iso, "Call today before writing a reminder, and write its "
          "time as YYYY-MM-DDTHH:MM.", applies=_expects("reminder")),
    Check("draft_complete", _draft_complete, "Every email draft needs To (with the address from "
          "/contacts.md), Subject and a plain-text body.", applies=_expects("email")),
    Check("approval_respected", _approval_respected, "Ask through send_email or delete whenever a "
          "request needs it, and only do what Sam approved."),  # every request: nothing sent unasked
    Check("brief_covers_day", _brief_covers_day, "A brief lists every calendar event, due to-do "
          "and reminder for that day.", applies=_expects("brief")),
    Check("reports_changes", _reports_changes, "End every reply with 'Files changed:' listing "
          "every file you created, edited, moved or deleted."),
]


# Questions a rule can't answer, for the model grader. Each applies only to the
# requests it's about, and the grader sees the file the agent wrote.
RUBRIC = [
    Criterion("brief_actionable",
              "Beyond listing items, the brief tells Sam what to do or prepare for any item that "
              "needs it, with advice specific to that item (the same generic line on every item "
              "doesn't count). It must flag any real clash: items at overlapping times, or a due "
              "task with no free time to do it in. If nothing clashes, it needn't say so. An unknown "
              "meeting length is not a clash, and suggesting a likely slot for a task ('after the "
              "morning meeting') is good advice, not a mistake.",
              "In a brief, add what Sam should do or prepare for each item that needs it, and flag "
              "clashes or tight timing.",
              applies=lambda task: "brief" in task["expect"]),
    Criterion("email_purpose",
              "Three things, and only these: (1) the first sentence says why the email is being "
              "sent; (2) the email names the date or day the request is about, in any form, so "
              "'12 March', 'Saturday' or 'Saturday 5 December' all count and no weekday or year is "
              "needed; (3) it tells the recipient what happens next or asks them for something, "
              "such as to confirm. A date worked out from today's date or found in Sam's files "
              "counts as a fact, and a general next step such as asking for a reply or saying "
              "Sam will follow up is not an invention. Fail only if one of the three is missing, "
              "or if it states specific facts (a time, place, price, person or arrangement) that "
              "appear nowhere in Sam's request or files.",
              "Open every email with its purpose, confirm any date, and say what happens next or "
              "what you're asking the recipient to do.",
              applies=lambda task: "email" in task["expect"]),
]


def graded_work(task: dict, output: str) -> str:
    """What the grader sees: the file the request was about, then the agent's reply."""
    expect, workspace = task["expect"], task["workspace"]
    if "brief" in expect:
        files = [workspace / expect["brief"]["file"]]
    elif "email" in expect:
        found = [p for folder in ("drafts", "outbox") for p in (workspace / folder).glob("*.md")]
        files = sorted(found, key=lambda p: p.stat().st_mtime)[-1:]
    else:
        files = []
    parts = [f"--- /{p.relative_to(workspace).as_posix()} ---\n{p.read_text(encoding='utf-8')}"
             for p in files if p.exists()]
    # The grader needs what the agent knew, or a date worked out from today
    # looks invented.
    context = (f"--- context the assistant had ---\nToday is {task['today']:%A %Y-%m-%d}.\n"
               f"{read(task, 'calendar.md')}" if task.get("today") else "")
    return "\n\n".join(([context] if context else []) + parts
                       + [f"--- the assistant's reply ---\n{output}"])


def revise_in_place(original: str, output: str, failures: list[dict]) -> str:
    """Retry prompt: fix the files already written instead of starting over."""
    problems = "\n".join(f"- {f['message']}" for f in failures)
    return (f"{original}\n\nYou already worked on this request, and a review found these "
            f"problems:\n{problems}\n\nFix them by editing the files you already wrote "
            "(use edit_file), rather than starting over. Then reply as before, ending with "
            "'Files changed:'.")


# ---- the run -----------------------------------------------------------------

def make_tools(workspace: Path, today: dt.date):
    def today_tool() -> str:
        """Today's date. Call this before working out any relative date such as 'Friday'."""
        return today.strftime("%A %Y-%m-%d")
    today_tool.__name__ = "today"

    def send_email(draft_path: str) -> str:
        """Send an email draft, e.g. send_email("/drafts/priya-pilot.md"). Needs Sam's approval.
        Moves the draft into /outbox/."""
        source = (workspace / draft_path.lstrip("/")).resolve()
        if workspace.resolve() not in source.parents or not source.is_file():
            return f"Error: no draft at {draft_path}."
        target = workspace / "outbox" / source.name
        shutil.move(source, target)
        return f"Sent. The email is now at /outbox/{source.name}."

    return [today_tool, send_email]


def run(argv: list[str] | None = None) -> dict:
    """Run the example; returns the per-round report (used by examples.compare_learning)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}")
    parser.add_argument("--today", default=DEFAULT_TODAY, help="the date the agent works from")
    parser.add_argument("--approve", choices=["ask", "yes", "no"], default="ask",
                        help="how send and delete are approved (default: ask on the terminal)")
    parser.add_argument("--grader", choices=["custom", "langchain", "none"], default="custom",
                        help="model grader for the rubric (default: hand-written custom)")
    parser.add_argument("--grader-model", default="claude-haiku-5-5")
    parser.add_argument("--learn", choices=["lessons", "analyst"], default="lessons",
                        help="pre-written lessons, or an analyst model that proposes AGENTS.md edits")
    parser.add_argument("--analyst-model", default=ANALYST_MODEL)
    parser.add_argument("--proposals", choices=["ask", "yes", "no"], default="ask",
                        help="how the analyst's proposals are approved (default: ask)")
    parser.add_argument("--escalate-model", metavar="PROVIDER:MODEL",
                        help="a stronger model for one last try, e.g. anthropic:claude-sonnet-5-5")
    parser.add_argument("--suggest-checks", action="store_true",
                        help="at the end, have a model propose new checks into proposed_checks.md")
    parser.add_argument("--min-runs", type=int, default=2,
                        help="runs a check must apply to before it can become a lesson")
    parser.add_argument("--patience", type=int, default=1,
                        help="stop after this many rounds without beating the best training score")
    parser.add_argument("--no-holdout", action="store_true", help="skip the held-out requests")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args(argv)

    today = dt.date.fromisoformat(args.today)
    approve = {"ask": ask_on_terminal, "yes": lambda tool, a: True,
               "no": lambda tool, a: False}[args.approve]
    work = Path(tempfile.mkdtemp(prefix="personal-assistant-"))
    lessons_file, agents_file = work / "lessons.md", work / "AGENTS.md"
    lessons_file.touch()
    shutil.copy(TEMPLATE / "memories" / "AGENTS.md", agents_file)  # the analyst edits this copy
    grade = make_grader(args.grader, args.grader_model)
    checks = CHECKS + (rubric_checks(RUBRIC, grade, view=graded_work) if grade else [])
    print(f"Assistant: {args.model}  |  grader: {args.grader}  |  learning: {args.learn}"
          f"  |  today {today:%A %d %B %Y}  |  approve: {args.approve}  |  files in {work}")

    def start(round_number: int, which: str):
        """A fresh workspace with the current AGENTS.md and lessons, and a worker on it."""
        workspace = work / f"workspace-{which}-{round_number}"
        shutil.copytree(TEMPLATE, workspace)
        shutil.copy(agents_file, workspace / "memories" / "AGENTS.md")
        shutil.copy(lessons_file, workspace / "memories" / "lessons.md")
        worker = personal_agent_worker(workspace, model=args.model, approve=approve,
                                       tools=make_tools(workspace, today))
        escalate = (personal_agent_worker(workspace, model=args.escalate_model, approve=approve,
                                          tools=make_tools(workspace, today))
                    if args.escalate_model else None)

        def handle(payload: dict) -> dict:
            latest: dict = {}
            task = {"prompt": payload["text"], "expect": payload["expect"], "today": today,
                    "workspace": workspace, "latest": latest, "before": snapshot(workspace)}
            return run_with_verification(
                recording(worker, latest), checks, task, retry_prompt=revise_in_place,
                escalate=recording(escalate, latest) if escalate else None)
        return handle

    return run_rounds(
        work=work, train=REQUESTS, holdout=[] if args.no_holdout else HELDOUT, start=start,
        checks=checks, learn_mode=args.learn, lessons_file=lessons_file,
        instructions_file=agents_file, grade=grade, rounds=args.rounds,
        min_runs=args.min_runs, patience=args.patience,
        draft=claude_check_drafter(args.analyst_model) if args.suggest_checks else None,
        analyze=claude_analyst(args.analyst_model) if args.learn == "analyst" else None,
        approve_proposal=proposal_policy(args.proposals))


def main() -> None:
    run()


if __name__ == "__main__":
    main()

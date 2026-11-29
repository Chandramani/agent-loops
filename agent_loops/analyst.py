"""An analyst for the learning loop: propose an edit to the agent's instructions.

Pre-written lessons (learn.py) can only say what someone thought of in advance.
The analyst reads what actually kept failing across many runs, with the
grader's own words for each failure, and proposes an edit to the instructions:
which issues recur, the evidence, the cause, the section to change and the
text to add. A person reviews `proposal.md` and approves or rejects it.

The model proposes; this code checks. An issue must be backed by failures in
at least two different tasks, evidence must match real trace entries (and is
replaced by the trace's own text, so nothing is misquoted), and the proposed
text is capped in length. Nothing is applied without approval.

An analyst model is any function `analyze(gaps, instructions) -> dict`;
`claude.claude_analyst` is the hand-written one.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Callable

from .learn import summarize

Analyze = Callable[[list[dict], str], dict]
MAX_WORDS = 120


def recurring_gaps(traces: list[dict], min_share: float = 0.3) -> list[dict]:
    """First-attempt failures that recur, grouped by check, with evidence.

    Returns [{"check", "recurrence": "4/5", "evidence": [{"task_id", "gap"}]}],
    where the share is over the runs the check applied to.
    """
    summary = summarize(traces)
    gaps = []
    for name, count in summary["first_attempt_failures"].items():
        applied = summary["checked"].get(name, summary["runs"]) or 1
        if count / applied < min_share:
            continue
        evidence = [{"task_id": t["task_id"], "gap": f["message"]}
                    for t in traces if t["attempts"]
                    for f in t["attempts"][0]["failures"] if f["check"] == name]
        gaps.append({"check": name, "recurrence": f"{count}/{applied}", "evidence": evidence})
    return gaps


def propose_change(traces: list[dict], instructions: str, analyze: Analyze,
                   min_share: float = 0.3, min_tasks: int = 2) -> dict | None:
    """Ask the analyst for one change, then keep only what the traces support.

    An issue names one or more checks that share a cause. Its evidence is kept
    only for tasks whose first attempt really failed one of those checks, and
    the gap text is replaced by the trace's own. Issues backed by fewer than
    `min_tasks` different tasks move to "rejected".

    Returns None when nothing recurs. Otherwise returns the change; if no issue
    survived, "issues" is empty and "rejected" says why, and it must not be applied.
    """
    gaps = recurring_gaps(traces, min_share)
    if not gaps:
        return None
    change = analyze(gaps, instructions)
    failed = {}  # (check, task_id) -> message, for every first-attempt failure
    for t in traces:
        for f in (t["attempts"][0]["failures"] if t["attempts"] else []):
            failed.setdefault((f["check"], t["task_id"]), f["message"])
    issues, rejected = [], list(change.get("rejected", []))
    for issue in change.get("issues", []):
        names = _check_names(issue)
        evidence = []
        for task_id in dict.fromkeys(e.get("task_id") for e in issue.get("evidence", [])):
            messages = [failed[(name, task_id)] for name in names if (name, task_id) in failed]
            if messages:
                evidence.append({"task_id": task_id, "gap": " | ".join(messages)})
        if len(evidence) < min_tasks:
            rejected.append({"observation": f"{', '.join(names)}: {issue.get('cause', '')}",
                             "reason": f"Backed by {len(evidence)} task(s) in the traces; "
                                       f"needs {min_tasks} different ones."})
            continue
        issues.append({**issue, "checks": names, "check": ", ".join(names), "evidence": evidence})
    words = change.get("proposed_text", "").split()
    return {"issues": issues, "target_section": change.get("target_section", "").strip() or "Lessons",
            "proposed_text": " ".join(words[:MAX_WORDS]), "trimmed": len(words) > MAX_WORDS,
            "rejected": rejected}


def _check_names(issue: dict) -> list[str]:
    """The checks an issue covers: a "checks" list, or a "check" string like "a / b"."""
    if issue.get("checks"):
        return [str(name).strip() for name in issue["checks"]]
    return [part.strip() for part in re.split(r"[/,+&]| and ", issue.get("check", "")) if part.strip()]


def section_text(instructions: str, heading: str) -> str:
    """The body of the section with this heading, or "" if there's none."""
    match = _find_section(instructions, heading)
    return instructions[match[1]:match[2]].strip() if match else ""


def write_proposal(change: dict, instructions: str, path: str | Path) -> Path:
    """A proposal.md for a person to review."""
    lines = ["# Proposed change to the agent's instructions", "", "## Findings", ""]
    if not change["issues"]:
        lines += ["No issue was backed by failures in two or more different tasks, so there is "
                  "nothing to apply. The analyst's observations are listed at the end.", ""]
    for issue in change["issues"]:
        lines += [f"### {issue['check']} (failed first time in {issue.get('recurrence', '?')} runs)",
                  "", f"Cause: {issue.get('cause', '')}", "", "Evidence:"]
        lines += [f"- {e['task_id']}: {e['gap']}" for e in issue["evidence"]]
        lines.append("")
    current = section_text(instructions, change["target_section"])
    lines += [f"## Target section: {change['target_section']}", "",
              "Currently:" if current else "This section doesn't exist yet and will be added.", ""]
    if current:
        lines += ["```", current, "```", ""]
    lines += ["## Proposed insertion", "", "```", change["proposed_text"], "```", ""]
    if change.get("trimmed"):
        lines += [f"(Trimmed to {MAX_WORDS} words.)", ""]
    lines += ["## Observations not acted on", ""]
    lines += [f"- {r.get('observation', '')}: {r.get('reason', '')}" for r in change["rejected"]] or ["- None"]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def apply_change(instructions_path: str | Path, change: dict) -> Path:
    """Insert the proposed text at the end of the target section, keeping the old version.

    The previous file is saved alongside as `<stem>.v<n><suffix>`. Returns its path.
    """
    path = Path(instructions_path)
    n = 1
    while (backup := path.with_name(f"{path.stem}.v{n}{path.suffix}")).exists():
        n += 1
    shutil.copy(path, backup)
    text = path.read_text(encoding="utf-8")
    addition = change["proposed_text"].strip()
    match = _find_section(text, change["target_section"])
    if match:
        end = match[2]
        text = text[:end].rstrip("\n") + "\n\n" + addition + "\n" + ("\n" + text[end:].lstrip("\n") if text[end:].strip() else "")
    else:
        text = text.rstrip("\n") + f"\n\n## {change['target_section']}\n\n{addition}\n"
    path.write_text(text, encoding="utf-8")
    return backup


def ask_on_terminal(proposal: Path) -> bool:
    """Default approval: show the proposal and ask yes/no."""
    print("\n" + proposal.read_text(encoding="utf-8"))
    return input(f"Apply this change? [y/N] ").strip().lower() in ("y", "yes")


def _find_section(text: str, heading: str) -> tuple[int, int, int] | None:
    """(heading start, body start, body end) for a Markdown heading, matched by its words."""
    wanted = heading.strip().lstrip("#").strip().lower()
    headings = list(re.finditer(r"^(#{1,6})\s+(.+?)\s*$", text, re.M))
    for i, h in enumerate(headings):
        if h.group(2).strip().lower() == wanted:
            level = len(h.group(1))
            end = next((later.start() for later in headings[i + 1:] if len(later.group(1)) <= level),
                       len(text))
            return h.start(), h.end(), end
    return None


# ---- drafting new checks ------------------------------------------------------
#
# Lessons and edits can only fix what some check already catches. A drafter
# reads outputs that passed every check and looks for recurring problems no
# check covers, then proposes new rubric criteria. Nothing is added
# automatically: a person reads proposed_checks.md and copies what's worth
# keeping into the rubric, which then needs its own labelled examples.

Draft = Callable[[list[dict], list[dict]], dict]


def passed_outputs(traces: list[dict]) -> list[dict]:
    """The final output of each run that passed: [{"task_id", "output"}]."""
    found = []
    for t in traces:
        passing = [a for a in t["attempts"]
                   if not [f for f in a["failures"] if f.get("blocking", True)]]
        if t.get("passed") and passing:
            found.append({"task_id": t["task_id"], "output": passing[-1]["output"]})
    return found


def draft_checks(traces: list[dict], checks: list, draft: Draft, min_tasks: int = 2,
                 sample: int = 8) -> dict | None:
    """Ask the drafter for new criteria, keeping only those with real, quoted evidence.

    Evidence counts only if its quote appears word for word in that task's
    output, and a proposal needs evidence from `min_tasks` different tasks.
    Returns {"proposals", "rejected"}, or None when there's nothing to read.
    """
    outputs = passed_outputs(traces)[-sample:]
    if len(outputs) < min_tasks:
        return None
    existing = [{"name": c.name, "lesson": c.lesson} for c in checks]
    result = draft(outputs, existing)
    by_task = {o["task_id"]: o["output"] for o in outputs}
    names = {c.name for c in checks}
    proposals, rejected = [], list(result.get("rejected", []))
    for proposal in result.get("proposals", []):
        evidence = [e for e in proposal.get("evidence", [])
                    if e.get("quote") and e["quote"] in by_task.get(e.get("task_id"), "")]
        tasks = {e["task_id"] for e in evidence}
        if proposal.get("name") in names:
            rejected.append({"observation": proposal.get("name", ""),
                             "reason": "A check with this name already exists."})
        elif len(tasks) < min_tasks:
            rejected.append({"observation": f"{proposal.get('name', '')}: {proposal.get('question', '')}",
                             "reason": f"{len(tasks)} task(s) with a verbatim quote; needs {min_tasks}."})
        else:
            proposals.append({**proposal, "evidence": evidence})
    return {"proposals": proposals, "rejected": rejected}


def write_proposed_checks(drafted: dict, path: str | Path) -> Path:
    """proposed_checks.md: each criterion with its evidence and code to paste into the rubric."""
    lines = ["# Proposed new checks", "",
             "Problems a model found in outputs that passed every existing check. Review each one: "
             "if it's real and worth checking, copy the criterion into the example's RUBRIC and add "
             "labelled examples for it to examples/rubrics/ before trusting it.", ""]
    for p in drafted["proposals"]:
        lines += [f"## {p['name']}", "", f"Question: {p['question']}", "", "Evidence:"]
        lines += [f"- {e['task_id']}: \"{e['quote']}\"" for e in p["evidence"]]
        lines += ["", "```python",
                  f"Criterion({p['name']!r},\n          {p['question']!r},\n          {p.get('lesson', '')!r}),",
                  "```", ""]
    if not drafted["proposals"]:
        lines += ["No proposal had verbatim evidence from enough different requests.", ""]
    lines += ["## Not proposed", ""]
    lines += [f"- {r.get('observation', '')}: {r.get('reason', '')}" for r in drafted["rejected"]] or ["- None"]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

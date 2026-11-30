"""Example: turn sales call notes into a follow-up email, using all four loops.

    python -m examples.followup_email                               # Claude Haiku 5.5
    python -m examples.followup_email --model claude-sonnet-5-5     # another Claude model
    python -m examples.followup_email --deep-agent anthropic:claude-haiku-5-5
    python -m examples.followup_email --offline                     # scripted, no API calls

By default the worker is the hand-written agent loop (loop 1) running Claude,
with one tool for counting words. --offline swaps in a scripted worker that
gets the email wrong first and right second. It is a stand-in, not a model,
used to show the loops without spending tokens.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

from agent_loops import learn
from agent_loops.claude import ANALYST_MODEL, DEFAULT_MODEL, claude_analyst, claude_check_drafter, claude_worker
from agent_loops.rubric import Criterion, rubric_checks
from agent_loops.verify import Check, run_with_verification
from examples.common import make_grader, proposal_policy, run_rounds

INSTRUCTIONS_FILE = Path(__file__).parent / "followup_instructions.md"

# Questions a rule can't answer, for the model grader (loop 2).
RUBRIC = [
    # Each question says what passes, what fails and what doesn't count, because a
    # grader left to guess varies from run to run on the same email.
    Criterion("clear_commitments",
              "Every commitment the notes give an owner and a date for is stated in the email with "
              "that owner and date. A commitment is something a party agreed to do. 'I' or 'we' in "
              "an email signed by the seller names the seller as owner, and 'you' names the buyer. "
              "The buyer's own requirements, constraints and scheduled events (a budget freeze, a "
              "kickoff, a review starting on a date) are not commitments and need no owner. Fail only if a commitment "
              "with an owner or date in the notes leaves it out or blurs it, for example with "
              "passive voice ('will be sent') or 'soon'. A date as loose as the notes' own "
              "('by the end of next week') is fine.",
              "For every commitment, say who does it and by when."),
    Criterion("next_step",
              "A reader who wasn't on the call can tell what happens next and who acts. Either of "
              "these is enough: the email states at least one concrete upcoming action with its "
              "owner ('I'll send the guide tomorrow', 'you'll confirm budget by 31 March'), or it "
              "asks the buyer for a specific reply. When an action is stated, the closing question "
              "can be about anything. It doesn't need to list every later step, attendee or the "
              "full sequence. Fail only if no upcoming action has a clear owner and the email ends "
              "with something general such as 'talk soon' or 'let me know if you have questions'.",
              "Make the very next step and who takes it obvious, without needing the call notes."),
    Criterion("tone",
              "The tone is warm and professional, and the email promises nothing beyond the notes. "
              "Plain, polite wording counts as professional; fail on tone only if it's curt, pushy, "
              "overly casual or full of hype. A promise is a commitment or claim the notes don't "
              "support (extra seats, discounts, results, guarantees, dates). Restating the buyer's "
              "own requirement or a fact from the notes is not a promise, and leaving out a detail "
              "is not over-promising.",
              "Keep a warm, professional tone and promise nothing the notes don't."),
]


def _has_subject(task: dict, output: str) -> str:
    return "" if re.match(r"\s*subject:\s*\S", output, re.I) else \
        "The email must start with a line beginning 'Subject:'."


def _within_length(task: dict, output: str) -> str:
    words, limit = len(output.split()), task.get("max_words", 120)
    return "" if words <= limit else f"The email is {words} words. Keep it to {limit} or fewer."


DATE_FIRST = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(January|February|March|April|"
                        r"May|June|July|August|September|October|November|December)\b", re.I)
MONTH_FIRST = re.compile(r"\b(January|February|March|April|May|June|July|August|September|"
                         r"October|November|December)\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.I)


def normalize_dates(text: str) -> str:
    """Write every date as "12 March": "March 12", "12th March" and "12th of March" all match."""
    text = MONTH_FIRST.sub(lambda m: f"{m.group(2)} {m.group(1)}", text)
    return DATE_FIRST.sub(lambda m: f"{m.group(1)} {m.group(2)}", text)


def _mentions_commitments(task: dict, output: str) -> str:
    written = normalize_dates(output).lower()
    missing = [item for item in task.get("must_mention", [])
               if normalize_dates(item).lower() not in written]
    return "" if not missing else "The email leaves out: " + "; ".join(missing) + "."


def _no_placeholders(task: dict, output: str) -> str:
    found = re.findall(r"\[[^\]]+\](?!\()", output)
    return "" if not found else "Replace the placeholders: " + ", ".join(found) + "."


MARKDOWN = re.compile(r"\*\*|__|`|^\s*#{1,6}\s|\[[^\]]+\]\([^)]+\)", re.M)


def _plain_text(task: dict, output: str) -> str:
    found = sorted(set(m.group().strip() for m in MARKDOWN.finditer(output)))
    return "" if not found else ("Many mail clients show Markdown as raw symbols. Write plain text, "
                                 "without: " + " ".join(found))


def _signoff_names_sender(task: dict, output: str) -> str:
    """The email ends with a sign-off carrying the seller's name, not a bare 'Best regards'."""
    seller = task["seller"]
    closing = [line for line in output.strip().splitlines() if line.strip()][-3:]
    if any(re.search(r"\b" + re.escape(seller) + r"\b", line) for line in closing):
        return ""
    return f"End with a sign-off followed by your name, for example 'Best,' then '{seller}' on the next line."


def _asks_a_question(task: dict, output: str) -> str:
    body = output.split("\n", 1)[1] if output.lstrip().lower().startswith("subject:") else output
    return "" if "?" in body else (f"Ask {task.get('contact', 'the buyer')} one direct question "
                                   "about the next step, so the email invites a reply.")


MONTHS = ("January|February|March|April|May|June|July|August|September|October|"
          "November|December")
WEEKDAYS = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
FACTS = re.compile(
    rf"\b\d{{1,2}} (?:{MONTHS})\b"        # 12 March
    rf"|\b(?:{MONTHS}) \d{{1,2}}\b"        # March 12
    rf"|\b(?:{WEEKDAYS})\b"
    r"|\$\d[\d,]*(?:\.\d+)?"               # $48,000
    r"|\b\d+%")                            # 10%
FULL_NAME = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b")
NOT_NAMES = set(f"{MONTHS}|{WEEKDAYS}".split("|")) | {
    "Best", "Kind", "Warm", "Regards", "Thanks", "Thank", "Hi", "Hello", "Dear", "Next", "Steps"}


def _no_invented_facts(task: dict, output: str) -> str:
    """Dates, weekdays, amounts and full names in the email must come from the notes.

    A full name passes if either word is in the notes: "Hi Priya" is fine,
    "Mark Jones" isn't when neither word appears.
    """
    notes = task.get("notes", "").lower()
    body = output.split("\n", 1)[1] if output.lstrip().lower().startswith("subject:") else output
    invented = [m.group() for m in FACTS.finditer(body) if m.group().lower() not in notes]
    for match in FULL_NAME.finditer(body):
        words = match.group().split()
        if not NOT_NAMES & set(words) and not any(w.lower() in notes for w in words):
            invented.append(match.group())
    invented = list(dict.fromkeys(invented))
    return "" if not invented else ("These aren't in the call notes, so don't state them: "
                                    + ", ".join(invented) + ".")


CHECKS = [
    Check("has_subject", _has_subject, "Start every email with a 'Subject:' line."),
    Check("within_length", _within_length,  # a warning: a few words over isn't worth rejecting
          "Keep emails to 120 words at most. Use the count_words tool on the draft before answering.",
          blocking=False),
    Check("mentions_commitments", _mentions_commitments,
          "Restate every commitment, date, amount and name from the call notes exactly as written."),
    Check("no_placeholders", _no_placeholders,
          "Never leave bracketed placeholders. Use the names in the notes."),
    Check("plain_text", _plain_text,
          "Write plain text only: no bold, headings, backticks or Markdown links."),
    Check("signoff_names_sender", _signoff_names_sender,
          "End every email with a sign-off line followed by the seller's name from the call notes, "
          "never a bare 'Best regards' with no name.",
          applies=lambda task: bool(task.get("seller"))),
    Check("asks_a_question", _asks_a_question,
          "End with one direct question to the buyer about the next step."),
    Check("no_invented_facts", _no_invented_facts,
          "Use only facts from the call notes. Don't add dates, amounts or names that aren't in them."),
]

# Call notes as a rep types them: shorthand, out of order. Every fact the
# email must restate appears in the notes exactly as the check expects it.
CALLS = [
    {"id": "priya", "contact": "Priya", "seller": "Sam",
     "notes": ("Priya Shah, VP Ops @ Acme. Good energy. Raj (IT) needs an SSO demo before "
               "kickoff - book it. Pilot kickoff 12 March, 20 seats. Sam owes the security "
               "questionnaire by Friday. Quoted $48,000/yr, Priya to confirm budget w/ CFO by "
               "31 March."),
     "must_mention": ["SSO demo", "12 March", "20 seats", "security questionnaire", "Friday",
                      "$48,000", "31 March"]},
    {"id": "tom", "contact": "Tom", "seller": "Sam",
     "notes": ("Tom Becker, Head of Enablement, Northwind. Must have Salesforce integration live "
               "before their Q3 kickoff on 7 July. Sam to share the integration guide tomorrow. "
               "Legal review of the MSA starts 2 June, their counsel is Ana Ruiz. 50 seats at "
               "$95 per seat per month discussed, no discount yet."),
     "must_mention": ["Salesforce", "7 July", "integration guide", "tomorrow", "MSA", "2 June",
                      "Ana Ruiz", "50 seats"]},
    {"id": "lena", "contact": "Lena", "seller": "Sam",
     "notes": ("Lena Ortiz, CRO, Globex. Not ready for a pilot - budget freeze until 1 October. "
               "Asked for a case study from a manufacturing customer, Sam to send by Wednesday. "
               "Check-in call booked 15 September. Interested in the forecasting module."),
     "must_mention": ["1 October", "case study", "manufacturing", "Wednesday", "15 September",
                      "forecasting"]},
]


# Calls the agent is scored on but never learns from, to see whether what it
# learned from CALLS carries over.
HELDOUT_CALLS = [
    {"id": "heldout-marcus", "contact": "Marcus", "seller": "Sam",
     "notes": ("Marcus Webb, IT Director, Initech. Worried about data residency - needs EU "
               "hosting confirmed in writing. Sam to send the hosting addendum by Thursday. "
               "Technical deep-dive with their architect booked 9 April. Budget approved for "
               "this quarter."),
     "must_mention": ["hosting addendum", "Thursday", "9 April", "EU"]},
    {"id": "heldout-aisha", "contact": "Aisha", "seller": "Sam",
     "notes": ("Aisha Khan, COO, Umbrella Health. Wants onboarding for 3 regional teams. "
               "Training dates: 14 May and 21 May. Sam to share the onboarding plan by Monday. "
               "Aisha to confirm headcount, about 120 users, by end of next week."),
     "must_mention": ["onboarding plan", "Monday", "14 May", "21 May", "120 users"]},
    {"id": "heldout-ken", "contact": "Ken", "seller": "Sam",
     "notes": ("Ken Ito, VP Sales, Hooli. Renewal due 30 June. Wants the analytics add-on "
               "priced in. Sam to send a renewal quote with the add-on by Friday. Ken out of "
               "office 2-6 June."),
     "must_mention": ["renewal quote", "analytics", "Friday", "30 June"]},
    # Nine more, so held-out results rest on twelve calls rather than three.
    {"id": "heldout-sofia", "contact": "Sofia", "seller": "Sam",
     "notes": ("Sofia Reyes, Head of RevOps, Stark Logistics. Evaluating us vs two others, "
               "decision by 28 February. Wants a sandbox to test the Salesforce sync. Sam to set "
               "up the sandbox by Tuesday. Sofia to share their field mapping doc."),
     "must_mention": ["sandbox", "Tuesday", "28 February", "field mapping"]},
    {"id": "heldout-daniel", "contact": "Daniel", "seller": "Sam",
     "notes": ("Daniel Okafor, Procurement, Wayne Retail. Redlines on the MSA - liability cap "
               "and auto-renewal clause. Sam to get legal's response by 10 March. Signature "
               "target 31 March. 200 seats agreed."),
     "must_mention": ["liability cap", "auto-renewal", "10 March", "31 March", "200 seats"]},
    {"id": "heldout-mei", "contact": "Mei", "seller": "Sam",
     "notes": ("Mei Lin, Director of Enablement, Cyberdyne. Champion. Deal stalled - new CFO "
               "reviewing all spend. Mei to get 20 min with the CFO in the next two weeks. Sam "
               "to send a one-page ROI summary by Thursday for that meeting."),
     "must_mention": ["CFO", "ROI summary", "Thursday", "two weeks"]},
    {"id": "heldout-omar", "contact": "Omar", "seller": "Sam",
     "notes": ("Omar Haddad, CISO, Soylent. Security review: needs SOC 2 report and pen test "
               "summary. Sam to send both under NDA by Monday. Omar's team review takes about "
               "three weeks. Follow-up call 18 April."),
     "must_mention": ["SOC 2", "pen test", "NDA", "Monday", "18 April"]},
    {"id": "heldout-grace", "contact": "Grace", "seller": "Sam",
     "notes": ("Grace Kim, VP Sales, Massive Dynamic. Current customer, 80 seats. Wants to add "
               "the APAC team, about 40 more. Sam to send an expansion quote by Wednesday. Grace "
               "to confirm the APAC start date."),
     "must_mention": ["APAC", "40", "expansion quote", "Wednesday", "80 seats"]},
    {"id": "heldout-luis", "contact": "Luis", "seller": "Sam",
     "notes": ("Luis Moreno, Sales Ops, Vandelay. Call with Luis and his manager Priyanka Rao. "
               "Rollout planned in two waves: 1 May and 1 July. Training materials needed in "
               "Spanish. Sam to check Spanish availability and reply by Friday."),
     "must_mention": ["Priyanka Rao", "1 May", "1 July", "Spanish", "Friday"]},
    {"id": "heldout-hannah", "contact": "Hannah", "seller": "Sam",
     "notes": ("Hannah Weber, Enablement Manager, Tyrell. Renewal 15 August, price going up "
               "8%. Hannah unhappy, wants usage data to justify it. Sam to pull the usage report "
               "by end of week."),
     "must_mention": ["15 August", "8%", "usage report", "end of week"]},
    {"id": "heldout-ravi", "contact": "Ravi", "seller": "Sam",
     "notes": ("Ravi Patel, CRO, Oscorp. Exploratory, no timeline yet. Interested in coaching "
               "and call scoring. Wants a demo for his managers. Sam to send three demo slots "
               "for next week."),
     "must_mention": ["coaching", "call scoring", "demo", "next week"]},
    {"id": "heldout-nina", "contact": "Nina", "seller": "Sam",
     "notes": ("Nina Petrova, Marketing Ops, Gringotts. Our champion Ben is leaving end of "
               "month. Nina taking over the project. Kickoff 5 June stays. Sam to send Nina the "
               "project plan and Ben's notes by Tuesday."),
     "must_mention": ["Ben", "5 June", "project plan", "Tuesday"]},
]

# Offline runs use the first three: the scripted worker only has emails for those.
OFFLINE_HELDOUT = HELDOUT_CALLS[:3]


def build_task(payload: dict) -> dict:
    return {"prompt": "Write a follow-up email for this call.\n\nCall notes:\n" + payload["notes"],
            "contact": payload.get("contact", ""),
            "seller": payload.get("seller", ""),
            "notes": payload["notes"],
            "must_mention": payload.get("must_mention", []),
            "max_words": payload.get("max_words", 120)}


def count_words(text: str) -> str:
    """Count the words in a draft. Use it to check the email is within the word limit."""
    return str(len(text.split()))


SCRIPTED_EMAILS = {
    "Priya": ("Subject: Next steps for the Acme pilot\n\nHi Priya,\n\nThanks for today. To recap: "
              "I'll send the security questionnaire by Friday, and we'll book the SSO demo for Raj "
              "before the pilot kickoff on 12 March with 20 seats. The quote is $48,000 a year, and "
              "you'll confirm budget with your CFO by 31 March.\n\nWhich day next week works "
              "for the SSO demo?\n\nBest,\nSam"),
    "Tom": ("Subject: Salesforce integration and next steps\n\nHi Tom,\n\nThanks for the call. "
            "I'll share the integration guide tomorrow so Salesforce is live before your Q3 kickoff "
            "on 7 July. Legal review of the MSA starts 2 June with Ana Ruiz, and we discussed 50 "
            "seats at $95 per seat per month.\n\nWho should join the integration review on your "
            "side?\n\nBest,\nSam"),
    "Marcus": ("Subject: EU hosting and our deep-dive\n\nHi Marcus,\n\nThanks for the call. "
               "I'll send the hosting addendum by Thursday, confirming EU hosting in writing. "
               "Our technical deep-dive with your architect is booked for 9 April.\n\nIs there "
               "anything your architect would like us to cover?\n\nBest,\nSam"),
    "Aisha": ("Subject: Onboarding plan for Umbrella Health\n\nHi Aisha,\n\nThanks for today. "
              "I'll share the onboarding plan by Monday, covering training on 14 May and 21 May "
              "for your three regional teams. You'll confirm headcount, about 120 users, by the "
              "end of next week.\n\nWho should receive the plan on your side?\n\nBest,\nSam"),
    "Ken": ("Subject: Your renewal quote\n\nHi Ken,\n\nThanks for the call. I'll send a renewal "
            "quote with the analytics add-on by Friday, ahead of your renewal on 30 June.\n\n"
            "Would you like a call to walk through it before you're out of office?\n\nBest,\nSam"),
    "Lena": ("Subject: Case study for Globex\n\nHi Lena,\n\nThanks for being open about the budget "
             "freeze until 1 October. I'll send a case study from a manufacturing customer by "
             "Wednesday, and we're booked to check in on 15 September. I'll include a short look at "
             "the forecasting module too.\n\nIs there anything else you'd want to see before "
             "then?\n\nBest,\nSam"),
}


def scripted_worker(prompt: str) -> str:
    """Stand-in for a model: sloppy until it has feedback or lessons, then correct."""
    contact = next((name for name in SCRIPTED_EMAILS if name in prompt), "Priya")
    if "It was rejected" in prompt or "Lessons from earlier runs" in prompt:
        return SCRIPTED_EMAILS[contact]
    return "Hi [Name],\n\n**Thanks for the call.** We'll be in touch about next steps.\n\nBest,\nSam"


def run(argv: list[str] | None = None) -> dict:
    """Run the example; returns the per-round report (used by examples.compare_learning)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Claude model for the agent loop (default {DEFAULT_MODEL})")
    parser.add_argument("--deep-agent", metavar="PROVIDER:MODEL",
                        help="use a LangChain Deep Agent instead of the hand-written loop")
    parser.add_argument("--offline", action="store_true",
                        help="use the scripted worker; makes no API calls")
    parser.add_argument("--grader", choices=["custom", "langchain", "none"], default="custom",
                        help="model grader for the rubric (default: hand-written custom)")
    parser.add_argument("--grader-model", default=DEFAULT_MODEL,
                        help=f"model for the grader (default {DEFAULT_MODEL})")
    parser.add_argument("--learn", choices=["lessons", "analyst"], default="lessons",
                        help="pre-written lessons, or an analyst model that proposes edits")
    parser.add_argument("--analyst-model", default=ANALYST_MODEL)
    parser.add_argument("--proposals", choices=["ask", "yes", "no"], default="ask",
                        help="how the analyst's proposals are approved (default: ask)")
    parser.add_argument("--escalate-model", metavar="MODEL",
                        help="a stronger model for one last try when the worker's attempts fail, "
                             "e.g. claude-sonnet-5-5")
    parser.add_argument("--suggest-checks", action="store_true",
                        help="at the end, have a model propose new checks into proposed_checks.md")
    parser.add_argument("--min-runs", type=int, default=2,
                        help="runs a check must apply to before it can become a lesson")
    parser.add_argument("--patience", type=int, default=1,
                        help="stop after this many rounds without beating the best training score")
    parser.add_argument("--no-holdout", action="store_true", help="skip the held-out calls")
    parser.add_argument("--rounds", type=int, default=3,
                        help="most rounds to run; stops early once a round passes first try")
    args = parser.parse_args(argv)
    if args.offline and args.learn == "analyst":
        parser.error("--learn analyst needs a model; drop --offline")

    work = Path(tempfile.mkdtemp(prefix="agent-loops-"))
    lessons_file, instructions_file = work / "lessons.md", work / "instructions.md"
    shutil.copy(INSTRUCTIONS_FILE, instructions_file)  # a working copy the analyst may edit
    grade = make_grader("none" if args.offline else args.grader, args.grader_model)
    checks = CHECKS + (rubric_checks(RUBRIC, grade) if grade else [])
    print(f"Worker: {'scripted (offline)' if args.offline else args.deep_agent or args.model}"
          + (f"  |  grader: {args.grader} on {args.grader_model}" if grade else "")
          + f"  |  learning: {args.learn}  |  files in {work}")

    def make_worker(model: str | None = None):
        instructions = learn.instructions_with_lessons(
            instructions_file.read_text(encoding="utf-8"), lessons_file)
        if model:
            return claude_worker(instructions, tools={"count_words": count_words}, model=model)
        if args.offline:
            return lambda prompt: scripted_worker(instructions + "\n\n" + prompt)
        if args.deep_agent:
            from agent_loops.deep_agent import deep_agent_worker
            return deep_agent_worker(args.deep_agent, instructions, tools=[count_words])
        return claude_worker(instructions, tools={"count_words": count_words}, model=args.model)

    def start(round_number: int, which: str):
        # Loop 1 runs inside the worker; loop 2 (verification) wraps it here.
        escalate = make_worker(args.escalate_model) if args.escalate_model else None
        return lambda payload: run_with_verification(make_worker(), checks, build_task(payload),
                                                     escalate=escalate)

    return run_rounds(
        work=work, train=CALLS, holdout=[] if args.no_holdout else (OFFLINE_HELDOUT if args.offline else HELDOUT_CALLS), start=start,
        checks=checks, learn_mode=args.learn, lessons_file=lessons_file,
        instructions_file=instructions_file, grade=grade, rounds=args.rounds,
        min_runs=args.min_runs, patience=args.patience,
        draft=claude_check_drafter(args.analyst_model) if args.suggest_checks else None,
        analyze=claude_analyst(args.analyst_model) if args.learn == "analyst" else None,
        approve_proposal=proposal_policy(args.proposals))


def main() -> None:
    run()


if __name__ == "__main__":
    main()

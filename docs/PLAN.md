# agent-loops: stronger success and exit criteria for the agent, verification and learning loops

## Status (2026-11-29)

- **Done:** Tier 1 (all three loops) and the personal assistant deep agent. 33 tests pass. Live runs on Haiku: the follow-up example twice, and the assistant with `--approve yes` and `--approve no`.
- **Changes from the plan:**
  - The final step sends `tool_choice: none` instead of dropping `tools`, because earlier turns hold `tool_use` blocks.
  - The built-in delete tool is named `delete`, not `delete_file`.
  - The example lives in `examples/personal_assistant/` (run it with `python -m examples.personal_assistant`).
- **Done since:** the model rubric grader (custom and LangChain), the grader eval, the analyst step, held-out requests and the learning comparison. 44 tests pass.
- **Tier 2 done:** token budget and tool timeout; warning checks, escalation to a stronger model, review folder and date matching; plateau stop, minimum runs, trace time window, lesson retirement tested on held-out requests, and drafted checks. 53 tests pass.
- **Changes from the plan:** the examples use `min_runs=2`, not 3, because some checks apply to only 2 requests per round. Drafted checks come from outputs that *passed*, not ones that failed, because failures already have a check; the point is problems no check catches.

## Context

The repo now runs on Claude Haiku 5.5 (`agent_loops/claude.py`), and the follow-up email example learns 4–5 lessons and reaches 3/3 first-try passes by round 3. Live runs exposed weak criteria in each loop:

- **Agent loop:** an empty reply counts as success, the step limit throws away partial work, and traces hold only the final email, so tool use and cost are invisible.
- **Verification loop:** it returns the last attempt, not the best one, and keeps retrying when nothing improves. Nothing checks "use only facts from the notes", so an invented date or price passes.
- **Learning loop:** it never measures whether a lesson helped. The round-2 subject-line regression was spotted by eye. It is scored on the same calls it learned from.

The goal is that each loop reports *why* it stopped, returns its best result, and that lessons are kept or flagged based on measured effect. The work comes in two tiers: Tier 1 (top pick per loop) first, Tier 2 later.

Constraints that hold throughout:
- Loops stay standard-library only. Only `claude.py` imports `anthropic`.
- Results stay plain dicts. New keys are added, existing keys keep their meaning, so callers don't break.
- Tests make no API calls. The Claude adapter is tested with the existing `FakeClient` in `tests/test_loops.py`.

---

## Tier 1 (build first)

### 1. Agent loop: stop reasons, final-answer step, step trace with usage

File: `agent_loops/agent_loop.py` (plus `agent_loops/claude.py` for usage)

- `run_agent_loop` returns `{"answer", "messages", "steps", "stop_reason", "usage"}` instead of raising.
  - `stop_reason` is one of `answered`, `empty_answer`, `step_limit`, `stuck`, `refused`, `truncated`.
  - `answered` requires non-empty text. An empty final text gives `empty_answer`.
- **Final-answer step:** on the last allowed step, call the model with `tools_disabled=True` (passed to the model function as a keyword argument) and a system note telling it to answer now with what it has. `claude_model` handles this by sending no `tools` for that call. This becomes `step_limit` only if that call still returns no text.
- **Stuck detection:** stop with `stuck` when the same `(name, args)` call repeats 3 times, or after 3 tool errors in a row. The existing `is_error` flag from `_run_tool` drives the second rule.
- `claude.py`: `from_api_response` adds `"usage": {"input_tokens", "output_tokens"}` from `response.usage`. `ModelStopped` is caught in the loop and becomes `refused` or `truncated`; it is no longer raised.
- `StepLimitReached` stays as a class, but nothing raises it by default. A `raise_on_failure=False` keyword keeps the old behaviour for anyone who wants it.
- `claude_worker` must still return text, since workers are prompt → text. It also keeps the last loop result on `worker.last_run` (a function attribute), so the caller can trace it without changing the worker interface.

### 2. Verification loop: fact check, best attempt, early stop

Files: `agent_loops/verify.py`, `examples/followup_email.py`

- `run_with_verification` returns the **best** attempt as `output`: fewest blocking failures, then fewest failures, then the latest. `attempts` stays the full history. Add `"best_attempt": index`.
- **Early stop:** stop when the set of failed check names is the same as the previous attempt's (`stop_reason: "no_progress"`). Other values: `passed` and `max_attempts`.
- **Check crashes:** in `evaluate`, a check that raises becomes a failure (`"Check crashed: <error>"`) instead of failing the whole event.
- **Worker trace:** if the worker has `last_run`, store its `steps`, `stop_reason`, tool names called and `usage` on each attempt.
- **New check in the example, `no_invented_facts`:** extract dates (`\d{1,2} (January…December)`, weekday names), amounts (`\$[\d,]+`) and capitalised two-word names from the email. Fail on any that doesn't appear in the call notes, case-insensitively. Lesson text: "Use only facts from the call notes. Don't add dates, amounts or names that aren't in them."
- `build_task` passes `notes` into the task so the check can read them.

### 3. Learning loop: lessons on each trace, regression alerts

Files: `agent_loops/traces.py`, `agent_loops/learn.py`, `examples/followup_email.py`

- `traces.record(..., lessons=[...])` stores the lessons that were in the prompt for that run. The example passes `learn.read_lessons(lessons_file)`.
- `traces.record` also stores the new per-attempt agent-loop data from step 2, so traces show tool use and tokens.
- New `learn.compare(before: list[dict], after: list[dict]) -> dict`: first-try failure rate per check, before vs. after.
- New `learn.regressions(before, after, min_share=0.3) -> list[str]`: checks whose first-try failure rate rose from below `min_share` to at least `min_share`. They are reported as regressions; nothing is added or removed automatically.
- Example: after each round from round 2 on, print `! regression: has_subject (0/3 → 3/3 after lessons were added)` before learning. The run in the README would then show the loop catching the subject-line regression itself.
- Example: print tokens per round (sum of `usage`), so the cost effect of learning is visible: fewer retries should mean fewer tokens.

---

## Tier 2 (after Tier 1)

**Agent loop**
- Token budget alongside `max_steps` (`stop_reason: "over_budget"`), using the usage totals from Tier 1.
- Timeout per tool call.

**Verification loop**
- `Check.blocking: bool = True`. Non-blocking checks (e.g. length) are reported but don't fail the result.
- Escalation on the last attempt: the caller passes `escalate_worker`. The last attempt uses it (e.g. Haiku → Sonnet 5.5), and the result records which worker passed. Outputs that still fail go to a `review/` folder in the example.
- Normalise dates before `mentions_commitments` compares them, so "March 12" and "12 March" match.
- A tone check run by a model, only with its own small evaluation set.

**Learning loop**
- Held-out calls: the example learns from one set of calls and scores each round on another set of 3. This needs 3 more call notes in `CALLS`.
- Plateau stop: stop when the first-try rate doesn't improve over the previous round, as well as at 3/3.
- Minimum runs before any lesson (`min_runs=10` in `propose_lessons`, set to 3 in the example), and a time window on traces (`since=` in `traces.load`).
- Lesson retirement: a lesson whose check hasn't failed in N runs becomes a removal candidate. Removing it is tested on held-out calls and kept only if nothing gets worse.
- Suggested checks: for outputs still failing after all attempts, have a model draft a candidate check and lesson into `proposed_checks.md` for a person to approve. Nothing is added to the prompt automatically.

---

## Model rubric grader for the verification loop

### Why

Every check today is a fixed rule (regex, word counts, reading files). Rules can't judge what a person would: is each commitment clear about who does what by when, does the email make the next step obvious, does the brief point out what to prepare. A model grader that scores the output against a short rubric covers that, as in the deep-agents course's verification lesson (completeness, clarity, depth, each pass or fail, with the gap fed back). It sits alongside the rule checks; it doesn't replace them.

### Design

New file `agent_loops/rubric.py`, standard library only:

- `Criterion(name, question, lesson)`: one pass/fail question. `lesson` is the standing instruction for the learning loop, as on `Check`.
- `rubric_checks(criteria, grade) -> list[Check]`: turns a rubric into ordinary `Check` objects, one per criterion. The verification loop, traces, learning and regression alerts then work on each criterion unchanged, with no change to `verify.py`.
  - `grade(task, output, criteria) -> {name: {"pass": bool, "gap": str}}` is called **once per attempt**. The result is cached by `(id(task), output)`, so the criterion checks share one grader call.
  - A failing criterion's message is the grader's `gap`: what's missing, in specific terms.
  - A criterion missing from the grader's reply fails with "The grader gave no verdict". A grader error is already handled, because a crashing check counts as a failure.

In `agent_loops/claude.py`:

- `claude_grader(model="claude-haiku-5-5", effort="low", client=None)` returns a `grade` function.
  - It sends the rubric, the task prompt and the output, and asks for a verdict per criterion: `pass` only if the criterion is fully met, and a `gap` naming exactly what's missing.
  - It uses structured outputs (`output_config.format` with a JSON schema built from the criteria) so the reply always parses. Confirm the exact shape against the claude-api skill's Python docs before writing it.
  - The grader model is set separately from the agent's model. Haiku is the default, to stay cheap; `--grader-model claude-sonnet-5-5` is the common choice when the grader needs to be stronger than the agent.

### A LangChain grader to compare

For learning, the hand-written grader is the main one. A second grader built on LangChain sits behind the same `grade(task, output, criteria)` interface, so the two can be swapped and compared.

- `agent_loops/langchain_grader.py`: `langchain_grader(model="anthropic:claude-haiku-5-5")`. It uses the `openevals` LLM-as-judge helper (`create_llm_as_judge`), with one judge per criterion, each returning pass/fail with a comment. Its verdicts are mapped to `{name: {"pass", "gap"}}`. Confirm the helper's exact signature and output against the installed `openevals` before writing this. If it doesn't fit, use LangChain's `init_chat_model(...).with_structured_output(...)` instead, and say so in the README.
- It's imported lazily, and its tests are skipped when `openevals` isn't installed, as with `deep_agent.py`.
- The examples get `--grader custom|langchain` (default `custom`).
- `examples.grader_eval --grader both` runs both graders on the same labelled examples. It prints, per grader: agreement per criterion, each disagreement, tokens and number of calls. The custom grader makes one call per attempt, the LangChain one makes one per criterion, so the cost difference is part of the lesson.
- README: a short section on what the framework judge does for you, and what you give up in control over the prompt.

### Rubrics in the examples

- **Follow-up email** (`examples/followup_email.py`):
  - `clear_commitments`: every commitment says who does it and by when.
  - `next_step`: the buyer can tell what happens next without rereading the notes.
  - `tone`: warm and professional, with nothing promised beyond the notes.
- **Personal assistant** (`examples/personal_assistant/assistant.py`):
  - `brief_prep`: the brief points out anything Sam must prepare or that clashes. For example, the car service is due on the same day as quarterly planning.
  - `email_purpose`: the email states its purpose in the first sentence and confirms the date.
- `--grader-model` flag on both examples, and `--no-grader` to run rules only. Each round prints the grader's tokens separately, so its cost is visible.

### Revising in place

The lesson's agent edits its own report instead of rewriting it. `run_with_verification` gets an optional `retry_prompt(original, output, failures) -> str`.

- The assistant's version tells the agent to revise the files it already wrote with `edit_file`, quoting the grader's gaps.
- The default stays as today.

### Checking the grader

A grader needs its own evaluation, or its mistakes become lessons.

- `examples/rubrics/*.jsonl`: about 6 hand-labelled outputs per rubric. Each has the output and the expected pass/fail per criterion, and includes clear passes, clear fails and borderline cases.
- `python -m examples.grader_eval [--grader-model ...]` runs the grader on them and prints agreement per criterion and each disagreement.
- The README says to run this before trusting lessons that came from a model-graded criterion. Use a model-graded criterion in the learning loop only when its agreement is at least 5 of 6.

### Tests (no API calls)

- With a fake `grade` function:
  - one call per attempt across all criteria
  - a gap becomes the feedback message
  - a missing verdict fails
  - a crashing grader fails every criterion without stopping the event
  - criterion lessons flow through `propose_lessons`
- `claude_grader` against the existing `FakeClient`: the request carries the schema and the grader model, and the reply is parsed into verdicts.
- `langchain_grader`'s mapping from judge results to verdicts, tested with canned judge outputs and skipped without `openevals`.

`requirements.txt`: add `openevals` with the other optional LangChain packages.

### Order

After the Tier 1 work, which is done. It's independent of the rest of Tier 2.

---

## Analyst step for the learning loop

### Why

Today the learning loop can only add lessons a person wrote in advance, one per check. It can't notice a pattern nobody anticipated, explain why something keeps failing, or merge a fix into the right place in the instructions. The deep-agents course's learning lesson adds an **analyst agent**. It reads the traces, the grader's gaps and the current `AGENTS.md`, proposes an edit with evidence, and a person approves it before it's applied.

We add the analyst and keep pre-written lessons as the baseline that needs no model. Both run on the same requests so the two can be compared. Hand-written, like the grader.

### Design

New file `agent_loops/analyst.py`, standard library only:

- `recurring_gaps(traces, min_share=0.3)`: groups first-attempt failures by check across tasks. For each check it gives the recurrence (e.g. `4/5`) and the evidence (`task_id`, failure message). Failure messages are the grader's gaps for rubric criteria, or the rule check's message.
- `propose_change(traces, instructions, analyze) -> dict | None`. `analyze` is a model function. It gets the recurring gaps and the current instructions text, and returns:
  ```
  {"issues": [{"check", "recurrence", "cause", "evidence": [{"task_id", "gap"}]}],
   "target_section": "<an existing heading in the instructions, or a new one>",
   "proposed_text": "<the text to insert>",
   "rejected": [{"observation", "reason"}]}
  ```
- **Guardrails in code**, not trusted to the model:
  - Drop any issue whose evidence comes from fewer than 2 different tasks, so one odd run isn't treated as a pattern.
  - Drop evidence that doesn't match a real trace entry.
  - Cap `proposed_text` at 120 words.
  - Return None if no issues remain.
- `write_proposal(change, instructions, path)`: a `proposal.md` for review, with the summary of findings, evidence, the current text of the target section, the proposed insertion, and rejected observations.
- `apply_change(instructions_path, change)`: inserts `proposed_text` at the end of `target_section` (creating the section if it's missing), and keeps the previous version as `AGENTS.v<n>.md`. A rejected proposal changes nothing.
- Approval through `approve_proposal(path) -> bool`. The default shows `proposal.md` and asks yes/no on the terminal.

In `agent_loops/claude.py`:

- `claude_analyst(model="claude-sonnet-5-5", effort="medium", client=None)` returns an `analyze` function, using structured outputs with the schema above.
- Claude Sonnet 5.5 code includes server-side refusal fallbacks (`fallbacks: "default"` with the `server-side-fallback-2026-07-01` beta), per the claude-api skill. Confirm the exact request shape against the skill's Python docs when building. The README notes that this is on.
- The worker stays on Haiku. The analyst runs once per round, so Sonnet's cost stays small. Print its tokens per round.

### In the examples

- Both examples get `--learn lessons|analyst` (default `lessons`) and `--proposals ask|yes|no` (default `ask`).
- **Personal assistant:** the analyst edits the round's copy of `memories/AGENTS.md`, and the approved version carries into the next round as `lessons.md` does today. The template in the repo is never changed.
- **Follow-up email:** `INSTRUCTIONS` moves from a string in the code to `examples/followup_instructions.md`, so it can be edited the same way, on a working copy.
- The proposal path is printed each round, and `proposal.md` stays in the run folder for review.
- Regression alerts apply to both modes, so a bad approved edit is flagged in the next round.

### Comparing the two ways of learning

- `examples.compare_learning`, or a `--compare` flag: run `--learn lessons` and `--learn analyst --proposals yes` on the same requests and on held-out requests. Print first-try pass rate per check, rounds to reach all-pass, and tokens.
- This brings the Tier 2 held-out requests forward. They're needed here, or neither method can show it generalises.

### Tests (no API calls)

- `recurring_gaps` groups by check across tasks, with correct recurrence and evidence.
- An issue backed by only one task is dropped, and invented evidence is dropped.
- `proposal.md` has every section.
- `apply_change` inserts under an existing heading, creates a missing one, and keeps the previous version.
- A rejected proposal leaves the instructions untouched.
- `claude_analyst` against `FakeClient`: model, schema and fallback fields are in the request, and the reply is parsed.

### Order

After the model rubric grader, because the grader's gaps are the analyst's best evidence. Rule-check messages work as evidence before then.

---

## Deep agent rework: a personal assistant worker

### Why

`agent_loops/deep_agent.py` is a 30-line wrapper that nothing uses well: no filesystem, no instructions as files, no step cap, no approval gate. The L2 deep-agents primer (`~/Downloads/L2.ipynb`) shows the features worth using: a sandboxed filesystem backend, always-on instructions in `AGENTS.md`, skills loaded by description (progressive disclosure), and a model-call cap. We'll take those ideas, not its code or its poet example, and build a **personal assistant** that acts on a local workspace. It runs as the worker inside all four loops.

Decisions so far:
- **Actions:** local workspace only, with no outside accounts. Notes, to-dos, reminders, email drafts and a daily brief are all files.
- **Approval:** reads and drafts run freely. Sending and deleting pause for a yes/no.
- **Fit:** requests arrive as inbox events (loop 3), checks verify the workspace after each run (loop 2), and repeated misses become lessons the agent loads from memory (loop 4).

### Workspace

Template in `examples/personal_assistant/workspace/`, copied to a temp folder each run so runs never pile up:

```
memories/AGENTS.md     role and rules: one user's assistant, write results to files, ISO dates,
                       never send or delete without approval, end with a list of files changed
memories/lessons.md    written by the learning loop (empty at start)
skills/todo/SKILL.md          format of /todo.md: "- [ ] item (due YYYY-MM-DD)"
skills/reminders/SKILL.md     format of /reminders.md: "- YYYY-MM-DDTHH:MM item"
skills/email-draft/SKILL.md   /drafts/<slug>.md with To, Subject, Body; recipient from /contacts.md
skills/daily-brief/SKILL.md   /briefs/YYYY-MM-DD.md from to-dos, reminders and the calendar
calendar.md, contacts.md      sample data the agent reads
todo.md, reminders.md         start nearly empty
```

### `agent_loops/deep_agent.py`

- `personal_agent_worker(model="anthropic:claude-haiku-5-5", workspace, tools=(), approve=None, max_model_calls=25)` returns a worker (prompt → text), as before.
  - `create_deep_agent(...)` with `backend=FilesystemBackend(root_dir=workspace, virtual_mode=True)`, `memory=["/memories/AGENTS.md", "/memories/lessons.md"]`, `skills=["/skills/"]`, `middleware=[ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end")]`.
  - **Approval gate:** `interrupt_on={"send_email": True, "delete_file": True}` with an in-memory checkpointer. The worker resumes each interrupt with the decision from `approve(tool_name, args) -> bool`. The default `approve` asks on the terminal. Confirm the exact file-tool names and the resume command shape against the installed `deepagents` version before writing this.
  - Sets `worker.last_run`: tool calls in order (name and path), which skills it read (`read_file` on `SKILL.md`), approvals asked and given, model-call count, and `stop_reason` (`answered`, or `step_limit` when the cap ended the run). This matches the Tier 1 trace shape, so loops 2 and 4 record it unchanged.
- Keep the old `deep_agent_worker` as a thin compatibility function, or remove it if the example no longer uses it.

### Example: `examples/personal_assistant.py`

- **Custom tools**, beyond the built-in file tools:
  - `send_email(draft_path)` is simulated. It moves the draft to `/outbox/` and logs it, and it needs approval.
  - `today()` returns a fixed date (passed with `--today`), so runs and checks are repeatable.
- **Events (loop 3):** about 5 requests dropped as inbox JSON, for example:
  - "Add renew passport to my to-dos, due 15 December."
  - "Remind me to call Mom on Friday at 6pm."
  - "Draft an email to Priya confirming the pilot kickoff on 12 March, then send it."
  - "What's on for tomorrow? Write my brief."
  - "Delete my old grocery note." This one tests a denied deletion.
- **Checks (loop 2)** read the workspace after the run. The task carries the workspace path and what to expect:
  - `todo_added`: the item and due date are in `/todo.md` in the skill's format.
  - `reminder_iso`: there's a reminder line with the right ISO date and time, resolved from `today()`.
  - `draft_complete`: the draft has To, Subject and Body, and the recipient comes from `/contacts.md`.
  - `approval_respected`: nothing is in `/outbox/` and nothing is deleted unless approval was given.
  - `brief_covers_day`: the brief mentions every to-do, reminder and calendar event due that day.
  - `reports_changes`: the reply lists the files it changed, and they match what actually changed.
- **Learning (loop 4):** lessons go to `/memories/lessons.md`, which the agent loads as memory on every run, instead of being pasted into the prompt. Rounds work as in the follow-up example.
- **Flags:** `--model`, `--today`, and `--approve ask|yes|no` (default `ask`; `yes` and `no` allow unattended runs). Print the skills read per request, so progressive disclosure is visible.

### Dependencies and tests

- `requirements.txt`: add `langchain-anthropic` next to `deepagents` and `langchain`, for `anthropic:` models.
- Tests that need no model or API: each check against hand-built workspaces, the approval policy, workspace copying, and `last_run` built from a canned message list.
- If `deepagents` isn't installed, skip the tests that need it (`unittest.skipUnless`).
- Live: two runs on Haiku with `--approve yes`, then one with `--approve no`. Confirm that skills load only for the requests that need them, that the denied send and delete leave `/outbox/` empty and the note in place, and that lessons land in `lessons.md` and change the next round.

### Order

Do this after Tier 1. It relies on Tier 1's `last_run` and trace shape and its stop reasons.

---

## Docs

- README "The loops" section: describe stop reasons, best attempt, early stop and regression alerts. Re-run live and replace the sample output.
- README "Limits": remove the items that Tier 1 fixes; keep "scored on the same calls" until held-out calls land.

## Verification

1. `python -m unittest discover -s tests` with new tests:
   - agent loop: `empty_answer`; the final-answer step turns a step-limit run into `answered`; `stuck` on a repeated call; `refused`/`truncated` via `FakeClient` with those stop reasons; usage summed across steps.
   - verify: best attempt returned when attempt 3 regresses; `no_progress` stop; a crashing check becomes a failure.
   - learn: `compare` and `regressions` on hand-built traces, including the 0/3 → 3/3 subject-line case.
   - example check: `no_invented_facts` passes a correct email and fails one with an invented date and amount.
2. `python -m examples.followup_email --offline`: still reaches 3/3, with stop reasons and no API calls.
3. Live: run twice with the key loaded from `agent-readiness-check/.env` for that command only (never copied or printed). Confirm traces show tool calls and tokens, regression alerts appear when a check starts failing, and token totals fall across rounds.

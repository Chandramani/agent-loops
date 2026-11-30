# agent-loops

Four loops that turn a model into an agent you can rely on, each in one small file.

A single model call answers once. An agent that does useful work sits inside several loops, each fixing a different weakness:

| Loop | Question it answers | File |
|---|---|---|
| Agent loop | What should I do next? | `agent_loops/agent_loop.py` |
| Verification loop | Is this output good enough to hand over? | `agent_loops/verify.py` |
| Event loop | When should the agent run? | `agent_loops/events.py` |
| Learning loop | How does the agent get better between runs? | `agent_loops/learn.py` |

The loops themselves are plain Python. `agent_loops/claude.py` runs the agent loop on Claude through the Anthropic SDK. `agent_loops/deep_agent.py` builds a [LangChain Deep Agent](https://docs.langchain.com/oss/python/deepagents/overview) worker: a personal assistant that acts on a workspace folder, with instructions and skills as files and approval before anything it can't undo.

There are two examples:
- `examples.followup_email`: the hand-written agent loop on Claude turns sales call notes into follow-up emails.
- `examples.personal_assistant`: the deep agent handles personal requests such as to-dos, reminders, emails, a daily brief and deleting a file.

## Run it

Python 3.10 or later.

```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
python -m examples.followup_email
```

The example turns sales call notes into follow-up emails. The notes are written the way reps type them: shorthand, out of order, with four to seven commitments each. Three calls arrive as events, a Claude agent writes each email, and eight rule checks verify it:

| Check | Fails when the email |
|---|---|
| `has_subject` | doesn't start with `Subject:` |
| `within_length` | runs over 120 words |
| `mentions_commitments` | leaves out any date, amount, name or commitment from the notes |
| `no_placeholders` | contains a bracketed placeholder like `[Your name]` |
| `plain_text` | uses Markdown (bold, headings, backticks, links), which many mail clients show as raw symbols |
| `signoff_names_sender` | ends without the seller's name in the sign-off, such as a bare "Best regards" |
| `asks_a_question` | doesn't ask the buyer anything, so nothing invites a reply |
| `no_invented_facts` | states a date, weekday, amount or full name that isn't in the notes |

A model grader then scores three rubric criteria: `clear_commitments` (every commitment has an owner and a date), `next_step` (someone who wasn't on the call can tell what happens next) and `tone` (warm, and nothing promised beyond the notes). Three held-out calls are scored each round but never learned from.

After each round, checks that failed on the first attempt become lessons, and the same calls run again. This repeats for up to three rounds (`--rounds`), stopping once every email passes on the first attempt.

It uses Claude Haiku 5.5 (`claude-haiku-5-5`) at low effort, the cheapest current model. A full run is a few dozen short requests. To try another model, pass `--model`, for example `--model claude-sonnet-5-5`. To use a Deep Agent instead of the hand-written loop, pass `--deep-agent anthropic:claude-haiku-5-5`.

A typical live run on Haiku:

```
Round 1: events arrive (loop 3), each handled with verification (loops 1 and 2)
  round1-priya: passed=True attempts=2  first attempt failed: within_length, no_placeholders, asks_a_question
  round1-tom: passed=True attempts=2  first attempt failed: asks_a_question
  round1-lena: passed=True attempts=2  first attempt failed: no_placeholders, asks_a_question
  passed first try: 0/3
Learning (loop 4): recurring first-attempt failures become standing lessons
  + End with one direct question to the buyer about the next step.
  + Never leave bracketed placeholders. Use the names in the notes.
  + Keep emails to 120 words at most. Use the count_words tool on the draft before answering.
Round 2: the same calls again, with the lessons so far
  round2-priya: passed=True attempts=2  first attempt failed: has_subject
  round2-tom: passed=True attempts=2  first attempt failed: has_subject
  round2-lena: passed=True attempts=2  first attempt failed: has_subject
  passed first try: 0/3
Learning (loop 4): recurring first-attempt failures become standing lessons
  + Start every email with a 'Subject:' line.
Round 3: the same calls again, with the lessons so far
  round3-priya: passed=True attempts=1
  round3-tom: passed=True attempts=1
  round3-lena: passed=True attempts=1
  passed first try: 3/3
Every email passed on the first attempt. Nothing left to learn.
```

Round 2 is the interesting one. Haiku always wrote a subject line in round 1, so no lesson covered it. Once three new lessons were added to its instructions, it stopped writing one. Fixing one behaviour through the prompt can break another, which is why the learning loop runs more than once and measures every round.

The run above predates regression alerts. The loop now compares each round with the one before and flags exactly this case, with a line like `! regression: has_subject failed first time in 0% of runs before the last lessons, 100% after`. A test covers that case. Each request line also lists the tools the agent called, and each round prints its token use. In two later live runs, the round after learning used about 40–70% fewer tokens than round 1, because fewer retries were needed.

A real model doesn't fail the same way every time, so the details vary between runs. In the four live runs so far on Haiku, no email passed every check first time in round 1, and both runs that went to round 3 reached 3/3.

`--offline` replaces the model with a scripted worker that makes the same mistakes until corrected. It makes no API calls, and it reaches 3/3 in round 2 every time.

## The personal assistant

```
python -m examples.personal_assistant                 # asks you before sending or deleting
python -m examples.personal_assistant --approve yes   # unattended: approve everything
python -m examples.personal_assistant --approve no    # unattended: decline everything
```

The assistant works on a copy of `examples/personal_assistant/workspace/`, which holds one person's to-dos, reminders, calendar, contacts, notes, drafts and briefs as files. It shows the features a deep agent adds:

- **A sandboxed filesystem.** The agent sees the workspace as `/` and can't reach anything outside it.
- **Always-on instructions as files.** `memories/AGENTS.md` (role, rules, reply format) and `memories/lessons.md` (written by the learning loop) are loaded on every run.
- **Skills, read only when needed.** `skills/todo`, `reminders`, `email-draft` and `daily-brief` each have a `SKILL.md`. Only their one-line descriptions are in the prompt. The agent reads the full file when a request needs it, and each request line prints which skills it read.
- **Approval before anything it can't undo.** `send_email` and `delete` pause for a yes/no. Declining tells the agent, and it leaves things as they were.
- **A cap on model calls** (25 per request), so a confused run can't loop forever.

Seven requests arrive as events: add a to-do, set a reminder for "Friday at 6pm", draft and send an email, draft another without sending, write two briefs, and delete an old note. Three more are held out. The date is fixed (`--today`, default Wednesday 2 December 2026), so "Friday" and "tomorrow" have one right answer. Rule checks read the workspace after each request: the to-do and reminder formats, a complete email draft, that sends and deletes happened only with approval, that the brief covers the day, and that the reply lists every file changed. The grader sees the file the agent wrote, plus today's date and the calendar, and scores two criteria: `brief_actionable` (the brief says what to do or prepare, and flags tight timing) and `email_purpose` (the email opens with its purpose, states the date, and says what happens next). On a retry, the agent is told to edit the files it already wrote rather than start over.

Haiku passes every rule check on the first attempt, with approvals granted and declined. With approvals declined, the draft stayed in `/drafts/`, `/outbox/` stayed empty and the note stayed in place. The rubric is harder: in the live runs, 3–5 of the 7 requests passed first time. A run uses about 30,000 input tokens per request, mostly the deep agent's built-in instructions and tool definitions, against 2,000–3,000 per email for the hand-written loop.

## The loops

**Agent loop.** The model is asked what to do next. If it asks for tools, they run and the results go back to it. This repeats until it answers without a tool call. Tool errors are returned to the model as text, marked as errors, so it can try something else. Every run ends with a stop reason instead of an exception: `answered`, `empty_answer`, `step_limit`, `stuck` (the same call three times, or three tool errors in a row), `refused` or `truncated`. On the last step the model is told to answer with what it has and can't call tools, so a long run still ends with an answer. Token use is totalled across steps. A token budget (`max_tokens_total`) stops a run that gets expensive in few steps with `over_budget`, and `tool_timeout` turns a tool call that hangs into an error the model sees. `claude.py` adapts the Anthropic Messages API to this loop: it passes the model's own content blocks back on each step and sends all tool results from one step in a single message. Deep Agents runs this loop for you; it's written out here to show what the other loops wrap.

**Verification loop.** A worker produces output and a list of checks scores it. Each failed check becomes a line of feedback, and the worker tries again with its previous attempt and the feedback in front of it, or, for an agent that writes files, is told to revise those files in place. Checks come in two kinds. Rule checks are Python functions for what has a right answer. A rubric (`agent_loops/rubric.py`) holds pass/fail questions for a model grader, for what needs judgment, such as "could someone who wasn't on the call tell what happens next?". The grader answers every criterion in one call, and its gap for each failed criterion becomes the feedback. Each criterion is an ordinary check, so learning and regression alerts treat it like a rule. A check can apply to only some tasks, and it's judged only on those. It returns the best attempt, not the last one, and stops early when the same checks fail twice in a row, since another retry rarely helps then. A check can be a warning (`blocking=False`): it's reported and learned from, but an output that fails only warnings still passes. The follow-up email's word limit is one. With `escalate`, a stronger worker gets one last try when every attempt has failed (`--escalate-model claude-sonnet-5-5`), so a cheap model does most of the work and a costly one only what the cheap one couldn't. Requests that still fail go to `review/`, with the best attempt and what's still wrong, for a person. A check that crashes counts as a failure of that check. When the worker exposes a summary of its run (steps, tool calls, tokens), it's kept on each attempt.

**Event loop.** Each JSON file dropped into an inbox folder is one event, routed by its `type` to a handler. Handled events move to `done/`. Failed ones, including a model refusal or an API error, move to `failed/` with the reason, and one bad event doesn't stop the rest. An event whose name is already taken in `done/` or `failed/` gets a numbered name instead of replacing the earlier file. A webhook receiver for a chat tool or ticket system would write the same files.

**Learning loop.** Every run is written to a trace file. The learning loop reads the traces and finds the checks that keep failing on the first attempt, as a share of the runs each check applied to. It can learn in two ways:

- **Lessons** (`--learn lessons`, the default): each check carries a lesson a person wrote in advance, and the data decides which are added to a lessons file the agent reads every run. No model writes instructions.
- **Analyst** (`--learn analyst`, `agent_loops/analyst.py`): an analyst model, Claude Sonnet 5.5 by default, reads the recurring failures in the grader's own words, plus the current instructions, and proposes one edit. The edit comes with its findings, evidence, the target section and anything it chose not to act on. It's written to `proposal.md`, and a person approves it (`--proposals ask|yes|no`) before it's applied to the instructions, with the old version kept. Code checks the proposal: an issue needs evidence from two different requests, evidence must match real traces, and the edit is capped at 120 words. This can catch patterns nobody wrote a lesson for.

Each trace records the lessons and approved edits in force, so the loop can compare rounds and flag a regression: a check that rarely failed before the latest change and often fails after.

How it decides when to act and when to stop:

- **Minimum evidence.** A check must have applied to at least `--min-runs` runs before it can become a lesson. The library default is 10; the examples use 2, because each round has only a few requests. `traces.load(path, since=...)` drops old traces, so behaviour from before a change stops counting.
- **Plateau.** It stops after `--patience` rounds that don't beat the best training score, as well as when every training request passes first time.
- **Retiring lessons.** A lesson whose check hasn't failed in recent runs is tested by running the held-out requests without it. It's removed only if they do no worse. In one live run, Haiku went straight back to writing "[Your name]" once the placeholder lesson was removed, and the lesson was kept.
- **Drafting new checks.** With `--suggest-checks`, a model reads outputs that passed every check and proposes rubric criteria for problems none of them caught. They go into `proposed_checks.md` as ready-to-paste code, each backed by word-for-word quotes from at least two different outputs. In one live run it found that several emails ended on a bare "Best regards" with no name; that became the `signoff_names_sender` check, written as a rule rather than a rubric criterion because it has a right answer. A person decides what to adopt, and an adopted criterion needs labelled examples before it's trusted. Each round also runs held-out requests the loop never learns from. They're the honest test of whether learning carries over to new requests.

## Checking the grader

```
python -m examples.grader_eval                  # the hand-written grader
python -m examples.grader_eval --grader both    # compare it with the LangChain judge
python -m examples.grader_eval --repeat 3       # stable, not just right once
```

`examples/rubrics/*.jsonl` holds 19 outputs a person labelled pass or fail per criterion: clear passes, clear fails and cases that are easy to get wrong. The script prints how often the grader agrees, each disagreement with the grader's reason, and what it spent. In the first run on Haiku, with 12 examples:

| Grader | Agrees with the labels | Calls | Input tokens |
|---|---|---|---|
| Hand-written (`custom`) | 21 of 24 | 12 | 10,266 |
| LangChain `openevals` judge | 16 of 24 | 24 | 28,755 |

The LangChain judge was much stricter and failed emails a person would pass. Some of the hand-written grader's three disagreements are arguable: "so Salesforce is live before 7 July" can fairly be read as a promise. Labels are judgments too, and disagreements are where to look. Trust a model-graded criterion's lessons only when it agrees on at least 5 of 6 examples. After `email_purpose` was reworded twice, the grader was given today's date and the calendar, and a mislabelled example was fixed, the hand-written grader agreed on 25–26 of 27 judgments across 15 examples, in two runs. `next_step` is now the least reliable criterion: the grader sometimes demands that the email say who acts first, which is stricter than intended. Labels are worth the same scrutiny as grader verdicts: one of the original "good" examples asked about an "integration review" the call notes never mention, and the grader was right to fail it.

**Making it stable.** A grader can be right once and wrong the next time on the same email, so `--repeat 3` runs the check three times. A criterion is trusted only if it meets the bar in every run, and verdicts that changed between runs are listed as unstable. On the 15-example set, three runs gave `next_step` 4, 5 and 5 of 6, `tone` 5, 6 and 5, and `clear_commitments` 5 of 6 every time. Three changes fixed it:

- **Say what passes, what fails and what doesn't count.** The grader failed "I'll share the guide tomorrow" for not naming an owner, treated the buyer's own deadline as a commitment, and wanted every later step listed. Each criterion now spells those cases out ("'I' in an email signed by the seller names the seller", "the buyer's requirements and events are not commitments", "a stated action with its owner is enough").
- **Reason before deciding.** The grader's reply listed the verdict before its explanation, and it sometimes argued itself into "this passes" after already writing `pass: false`. A `reasoning` field now comes first in the reply schema ([agent_loops/rubric.py](agent_loops/rubric.py)), so it decides after thinking. That alone turned one stable wrong verdict right.
- **Four borderline examples**, each testing one of those rules. Writing them exposed two mistakes in my own labels, which the grader got right: an email that promised a note the call never mentioned, and one whose next step was clear despite a generic closing line.

Result: 171 of 171 verdicts agreed with the labels across three runs of 19 examples (57 calls, about $0.02), with none unstable. Reasoning first also made the grader stricter about the personal-assistant brief, until that criterion said what counts as a clash.

## Comparing the two ways of learning

```
python -m examples.compare_learning                        # one run of each mode
python -m examples.compare_learning --repeats 5 --patience 9 --output results/learning-comparison.json
python -m examples.compare_learning --example assistant    # the personal assistant
```

This runs the example with pre-written lessons and with the analyst (proposals auto-approved), and prints each round's first-try pass rate on the training requests and on the held-out ones, with tokens and cost. With `--repeats N` each mode runs N times; each run's learning effect is its last round's held-out first-try rate minus its first round's (round 1 runs before any learning, so it's the run's own control), and intervals come from a bootstrap over held-out calls and runs.

### Result: 5 runs of each, 12 held-out calls

Haiku 5.5 as agent and grader, Sonnet 5.5 as analyst, 3 training calls, 12 held-out calls, 3 rounds. Full results: [results/learning-comparison.md](results/learning-comparison.md).

| Learning | Runs | Held-out first try, round 1 | After one learning step | Last round | Learning effect (95% interval) | Cost per run |
|---|---:|---:|---:|---:|---:|---:|
| Pre-written lessons | 5 | 0% | 70% | 78% | +78% [+55%, +95%] | $0.064 |
| Analyst | 5 | 0% | 70% | 50% | +50% [+25%, +77%] | $0.067 |

Analyst minus lessons: **−28% [−55%, +2%]**. The whole comparison cost $0.66.

- **Both ways of learning carry over to calls they never saw.** The held-out first-try rate rose from 0% to 50–78%. Round 1 fails everywhere because the starting instructions never ask for a closing question.
- **After one learning step they're level** (70% each). The gap opens later, and at 95% it isn't clear: the interval only just reaches zero. Treat it as a lean towards lessons, not a verdict.
- **The analyst's example taught the agent to invent facts.** Four of its five first edits told the agent to propose a specific time, two with the example "Does Thursday work for a quick call?". The agent then proposed days the notes never mention, most often Thursday. Invented facts failed 15 held-out emails in the analyst's last rounds, against 1 with lessons. The guardrails check the evidence behind an edit, not what its examples will teach, so a person reviewing `proposal.md` should read examples as instructions.
- **The analyst fixes what failed, not what will.** Every lessons run added the subject-line lesson. Three of the analyst's five edits didn't mention a subject line, and `has_subject` failed 11 held-out emails in its last rounds, against 0 with lessons.
- **Rounds are noisy on their own.** Two analyst runs fell from 7/12 to 5/12 and 3/12 with no change to the instructions at all. One run of each mode, as below, can't tell the methods apart.
- **The cost is about the same.** The analyst's Sonnet calls add about $0.015 a run, and fewer retries offset them.
- One caveat on fairness: lessons mode decides whether to retire a quiet lesson by testing on the held-out calls, so held-out calls inform those decisions. Three lessons were retired across the five lessons runs. A cleaner comparison would use a separate validation set for retirement.

### Earlier single runs

First live runs on Haiku, as first-try passes per round (training | held-out):

| Example | Learning | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| Follow-up | lessons | 0/3 \| 0/3 | 2/3 \| 0/3 | 1/3 \| 0/3 |
| Follow-up | analyst (run 1) | 0/3 \| 0/3 | 0/3 \| 2/3 | 1/3 \| 2/3 |
| Follow-up | analyst (run 2) | 0/3 \| 0/3 | 2/3 \| 0/3 | 1/3 \| 0/3 |
| Assistant | lessons | 3/7 \| 1/3 | 5/7 \| 2/3 | 4/7 \| 1/3 |
| Assistant | analyst | 4/7 \| 1/3 | 3/7 \| 1/3 | 5/7 \| 1/3 |

What these runs show:

- **With 3 held-out calls, neither method reliably improved them.** The first analyst run reached 2/3 on held-out calls, which looked like better generalisation. The second run stayed at 0/3, so it was noise. The 5-run comparison above, on 12 held-out calls and a steadier grader, is the result to rely on.
- **The model-graded criteria cause most failures, and their verdicts vary.** The same kind of email passes `next_step` in one round and fails it in the next. With 3 held-out requests, one changed verdict moves the rate by a third. Telling the two methods apart would take more requests and more runs.
- **The analyst writes one edit that fits the instructions; lessons add one line per check.** The analyst's edits read better and cover causes shared by several checks. In one run, its edit also covered issues its guardrail had rejected. The code checks the evidence behind each issue but can't check what the proposed text says, so the person approving `proposal.md` is the real control.
- **Regression alerts fire on both methods,** for example `has_subject` after lessons, and `within_length` and `clear_commitments` after an analyst edit.
- **The runs found problems in the harness, not just the agent.** A criterion asked for two things that conflicted ("confirm the date" and "invent nothing"), and the grader couldn't see the date the agent had worked out from `today`. Both are fixed: the criterion is reworded, the grader now sees today's date and the calendar, and two labelled examples cover the case. The analyst's first guardrail also rejected issues that grouped several checks; that's fixed and tested. Each fix came from reading one failure closely.

The analyst cost about 4,000 input tokens per proposal on Sonnet 5.5, small next to the agent itself (about 7,000–14,000 per round for the follow-up example, and 300,000–400,000 for the assistant).

## Design choices

**A worker is a function from prompt to text.** That one interface lets the hand-written loop on Claude, a deep agent or the offline script sit inside the same verification, event and learning loops.

**The cheapest model by default.** Writing a short email from notes doesn't need a large model, and the checks catch what a small one gets wrong. That's the point of the verification loop. Move to a larger model when the checks keep failing after retries, not before.

**Rules where there's a right answer, a grader where there isn't.** A subject line, a date format or a fact missing from the notes is a rule check: free, instant and never wrong. Whether the next step is obvious is a rubric criterion for the grader. A grader's mistakes become feedback the agent follows and lessons it keeps, so it gets its own evaluation (see "Checking the grader").

**The grader is hand-written; a LangChain judge is there to compare.** `claude.claude_grader` is a prompt, a schema and one call, written out so you can see what decides quality. `langchain_grader.py` gives the same interface using `openevals`' LLM-as-judge, which makes one call per criterion. Pick one with `--grader custom|langchain|none`.

**No model-written text goes into the instructions unreviewed.** Pre-written lessons were written by a person. The analyst's edits wait for a person's approval, and the code drops claims the traces don't support.

**First-attempt failures drive learning.** Verification hides problems by fixing them. Counting what failed before the retry shows what the agent still gets wrong on its own.

## Limits

- The event loop polls a folder in one process. It has no locking, so run one watcher per inbox.
- Writers must create each event under another name and rename it to `.json` when complete. Otherwise a half-written file can be read and marked as failed.
- Only pre-written lessons can be retired. The analyst's edits are prose merged into the instructions, so removing one is a manual job.
- The retirement test and the plateau stop use the small held-out and training sets, so they act on noisy numbers. Treat their decisions as suggestions to check.
- Escalating the personal assistant to Sonnet goes through LangChain, which doesn't send the server-side refusal fallbacks the hand-written Claude adapter sends for Sonnet 5.5.
- A tool call that times out keeps running in the background, because Python can't stop a thread.
- The held-out sets are small (3 requests each), so one request changes the rate by a third. They show direction, not a measurement.
- The grader's labelled set is 19 examples. That's enough to catch a badly worded criterion and an unstable one, not to measure a grader precisely; three runs that all agree are not proof it will agree on new emails.
- Model-graded criteria vary between runs. The same email can pass in one run and fail in the next.

## Tests

```
python -m unittest discover -s tests
```

The tests make no API calls. The Claude adapter is tested against a fake client, and the personal assistant's checks against hand-built workspaces. One test needs LangChain installed and is skipped otherwise.

GitHub Actions runs them on every push to main and every pull request ([.github/workflows/tests.yml](.github/workflows/tests.yml)): once with nothing installed, to prove the loops need only the standard library, and once with `requirements.txt` on Python 3.11 and 3.13. No API key or secret is needed.

# agent-loops

Four loops that turn a model into an agent you can rely on, each in one small file.

A single model call answers once. An agent that does useful work sits inside several loops, each fixing a different weakness:

| Loop | Question it answers | File |
|---|---|---|
| Agent loop | What should I do next? | `agent_loops/agent_loop.py` |
| Verification loop | Is this output good enough to hand over? | `agent_loops/verify.py` |
| Event loop | When should the agent run? | `agent_loops/events.py` |
| Learning loop | How does the agent get better between runs? | `agent_loops/learn.py` |

The loops are plain Python with no dependencies. `agent_loops/deep_agent.py` wraps a [LangChain Deep Agent](https://docs.langchain.com/oss/python/deepagents/overview) so it can be used inside them.

## Run it

Python 3.10 or later.

```
python -m examples.followup_email
```

The example turns sales call notes into a follow-up email. Without an API key it uses a scripted worker that makes the same mistakes every time until corrected, so you can watch the loops work:

```
Round 1: events arrive (loop 3), each handled with verification (loops 1 and 2)
  round1-call-1: passed=True attempts=2
  round1-call-2: passed=True attempts=2
  round1-call-3: passed=True attempts=2
  passed first try: 0/3
Learning (loop 4): recurring first-attempt failures become standing lessons
  + Start every email with a 'Subject:' line.
  + Restate every commitment and date from the call notes.
  + Never leave bracketed placeholders. Use the names in the notes.
Round 2: same kind of events, agent now starts with the lessons
  round2-call-1: passed=True attempts=1
  round2-call-2: passed=True attempts=1
  round2-call-3: passed=True attempts=1
  passed first try: 3/3
```

These numbers come from the scripted worker, not a model. To run a real deep agent:

```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
python -m examples.followup_email --model anthropic:claude-sonnet-4-6
```

Any `provider:model` string that LangChain accepts works.

## The loops

**Agent loop.** The model is asked what to do next. If it asks for tools, they run and the results go back to it. This repeats until it answers without a tool call or hits the step limit. Tool errors are returned to the model as text, so it can try something else. Deep Agents runs this loop for you; it's written out here to show what the other loops wrap.

**Verification loop.** A worker produces output and a list of checks scores it. Each failed check becomes a line of feedback, and the worker tries again with its previous attempt and the feedback in front of it. Attempts are capped, and the result says whether the output passed.

**Event loop.** Each JSON file dropped into an inbox folder is one event, routed by its `type` to a handler. Handled events move to `done/`. Failed ones move to `failed/` with the reason, and one bad event doesn't stop the rest. A webhook receiver for a chat tool or ticket system would write the same files.

**Learning loop.** Every run is written to a trace file. The learning loop reads the traces, finds the checks that keep failing on the first attempt, and adds a standing instruction for each to a lessons file. The agent reads that file at the start of every run.

## Design choices

**A worker is a function from prompt to text.** That one interface lets the hand-written loop, a deep agent or a plain model call sit inside the same verification, event and learning loops.

**Checks are fixed rules here.** Subject line, length, required facts and leftover placeholders all have right answers. A check can call a model instead where judgment is needed, such as tone, but then the judge needs its own evaluation.

**Lessons are written by people, chosen by data.** Each check carries the instruction to add if it keeps failing. The traces decide which ones are added. No text written by a model goes into the agent's instructions unreviewed.

**First-attempt failures drive learning.** Verification hides problems by fixing them. Counting what failed before the retry shows what the agent still gets wrong on its own.

## Limits

- The offline example proves the plumbing, not model quality. Measure with a live model and real notes before trusting any pass rate.
- The event loop polls a folder in one process. It has no locking, so run one watcher per inbox.
- Lessons only accumulate. Nothing removes a lesson that has stopped helping.

## Tests

```
python -m unittest discover -s tests
```

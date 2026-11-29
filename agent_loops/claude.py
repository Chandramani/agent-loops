"""Claude as the model inside the agent loop, and as a worker for the other loops.

`claude_model` adapts the Anthropic Messages API to the agent loop's model
interface. `claude_worker` runs the hand-written agent loop (loop 1) with that
model, so the verification, event and learning loops wrap a real agent.

Defaults to Claude Haiku 5.5 at low effort, the cheapest current model.
Credentials come from the environment (ANTHROPIC_API_KEY) as the SDK resolves them.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable

from .agent_loop import ModelStopped, Tool, run_agent_loop

DEFAULT_MODEL = "claude-haiku-5-5"

# Models whose safety classifiers can decline a request; for these, requests
# turn on server-side fallbacks so a decline is re-run on Anthropic's
# recommended fallback model instead of failing.
FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5",
                   "claude-fable-5-2", "claude-fable-5-1"}


def tool_schema(name: str, fn: Tool) -> dict:
    """A tool definition from a function's signature and docstring.

    Every parameter is treated as a required string. Enough for the small tools
    in this repo; write the schema by hand for anything richer.
    """
    params = list(inspect.signature(fn).parameters)
    return {"name": name,
            "description": (inspect.getdoc(fn) or name).strip(),
            "input_schema": {"type": "object",
                             "properties": {p: {"type": "string"} for p in params},
                             "required": params,
                             "additionalProperties": False}}


def to_api_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """Convert the agent loop's messages to (system, Messages API messages).

    Assistant turns are replayed from the raw content blocks the API returned,
    so thinking blocks go back unchanged. Consecutive tool results are sent as
    one user message.
    """
    system, out = "", []
    for message in messages:
        role = message["role"]
        if role == "system":
            system = message["content"]
        elif role == "user":
            out.append({"role": "user", "content": message["content"]})
        elif role == "assistant":
            content = message.get("raw")
            if content is None:
                content = [{"type": "text", "text": message["content"]}] if message["content"] else []
                content += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]}
                            for c in message.get("tool_calls", [])]
            out.append({"role": "assistant", "content": content})
        elif role == "tool":
            block = {"type": "tool_result", "tool_use_id": message["tool_call_id"],
                     "content": message["content"]}
            if message.get("is_error"):
                block["is_error"] = True
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                    and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return system, out


def from_api_response(response: Any) -> dict:
    """Convert a Messages API response to the agent loop's reply shape."""
    if response.stop_reason == "refusal":
        raise ModelStopped("refused", "The model declined the request.")
    if response.stop_reason == "max_tokens":
        raise ModelStopped("truncated", "The model hit max_tokens before finishing.")
    text = "".join(b.text for b in response.content if b.type == "text")
    calls = [{"id": b.id, "name": b.name, "args": b.input}
             for b in response.content if b.type == "tool_use"]
    usage = getattr(response, "usage", None)
    return {"content": text, "tool_calls": calls, "raw": response.content,
            "usage": {"input_tokens": getattr(usage, "input_tokens", 0) or 0,
                      "output_tokens": getattr(usage, "output_tokens", 0) or 0}}


def claude_model(tools: dict[str, Tool] | None = None, model: str = DEFAULT_MODEL,
                 effort: str = "low", max_tokens: int = 16000,
                 client: Any = None) -> Callable[[list[dict]], dict]:
    """A model function for `run_agent_loop`, backed by Claude."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    schemas = [tool_schema(name, fn) for name, fn in (tools or {}).items()]

    def call(messages: list[dict], tools_disabled: bool = False) -> dict:
        system, api_messages = to_api_messages(messages)
        kwargs = {"model": model, "max_tokens": max_tokens, "messages": api_messages,
                  "output_config": {"effort": effort}}
        if system:
            kwargs["system"] = system
        if schemas:
            # Earlier turns may hold tool_use blocks, so the definitions stay;
            # tool_choice "none" is what stops new calls on the final step.
            kwargs["tools"] = schemas
            if tools_disabled:
                kwargs["tool_choice"] = {"type": "none"}
        if model in FALLBACK_MODELS:
            return from_api_response(client.beta.messages.create(
                **kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default"))
        return from_api_response(client.messages.create(**kwargs))

    return call


def claude_worker(instructions: str, tools: dict[str, Tool] | None = None,
                  model: str = DEFAULT_MODEL, effort: str = "low",
                  max_steps: int = 8, client: Any = None,
                  max_tokens_total: int | None = None,
                  tool_timeout: float | None = None) -> Callable[[str], str]:
    """A worker (prompt in, text out) that runs the agent loop with Claude.

    After each call, `worker.last_run` holds a summary of that run (see
    `run_summary`), so callers can trace it without changing the interface.
    """
    tools = tools or {}
    llm = claude_model(tools, model=model, effort=effort, client=client)

    def worker(prompt: str) -> str:
        result = run_agent_loop(llm, tools, prompt, system=instructions, max_steps=max_steps,
                                max_tokens_total=max_tokens_total, tool_timeout=tool_timeout)
        worker.last_run = run_summary(result)
        return result["answer"]

    worker.last_run = None
    return worker


def run_summary(result: dict) -> dict:
    """The parts of an agent-loop result worth keeping in a trace."""
    return {"steps": result["steps"], "stop_reason": result["stop_reason"],
            "usage": result["usage"],
            "tool_calls": [call.get("name", "") for m in result["messages"]
                           if m["role"] == "assistant" for call in m.get("tool_calls", [])]}


def claude_grader(model: str = DEFAULT_MODEL, effort: str = "low", client: Any = None):
    """A rubric grader (see agent_loops/rubric.py) backed by Claude.

    One request per output grades every criterion, using structured outputs so
    the reply always parses. `grade.calls` and `grade.usage` count what the
    grader has spent, so its cost can be reported apart from the agent's.
    """
    import json

    from .rubric import GRADER_INSTRUCTIONS, grader_prompt, verdict_schema

    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    def grade(task: dict, output: str, criteria: list) -> dict:
        response = client.messages.create(
            model=model, max_tokens=4096, system=GRADER_INSTRUCTIONS,
            messages=[{"role": "user", "content": grader_prompt(task, output, criteria)}],
            output_config={"effort": effort,
                           "format": {"type": "json_schema", "schema": verdict_schema(criteria)}})
        grade.calls += 1
        _add_usage(grade.usage, response)
        if response.stop_reason in ("refusal", "max_tokens"):
            raise ModelStopped("refused" if response.stop_reason == "refusal" else "truncated",
                               f"The grader stopped: {response.stop_reason}.")
        return json.loads(next(b.text for b in response.content if b.type == "text"))

    grade.calls, grade.usage = 0, {"input_tokens": 0, "output_tokens": 0}
    return grade


def _add_usage(total: dict, response: Any) -> None:
    usage = getattr(response, "usage", None)
    for key in total:
        total[key] += getattr(usage, key, 0) or 0


ANALYST_MODEL = "claude-sonnet-5-5"

ANALYST_INSTRUCTIONS = """You improve an AI agent's standing instructions from evidence.

You get the checks the agent keeps failing on its first attempt, across many different tasks, \
with each failure in the grader's or checker's own words, and the agent's current instructions.

Find what is really going wrong, and propose ONE change to the instructions that would fix the \
most of it:
- Group failures that share a cause, even across checks: list every check the issue covers in \
`checks`, using the check names exactly as given. Say the cause in a sentence.
- Only report an issue if your evidence comes from at least two different tasks. Cite task ids \
exactly as given.
- target_section is the heading in the instructions where the text belongs; use an existing \
heading if one fits, or name a new one.
- proposed_text is the text to insert there: specific, short (under 120 words), in the same \
voice as the instructions, and general enough to help on tasks you haven't seen. Don't repeat \
what the instructions already say; fix why it isn't working. Address only the issues you list.
- List anything you noticed but chose not to act on in rejected, with the reason."""

CHANGE_SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "checks": {"type": "array", "items": {"type": "string"}},
                "recurrence": {"type": "string"},
                "cause": {"type": "string"},
                "evidence": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}, "gap": {"type": "string"}},
                    "required": ["task_id", "gap"], "additionalProperties": False}}},
            "required": ["checks", "recurrence", "cause", "evidence"],
            "additionalProperties": False}},
        "target_section": {"type": "string"},
        "proposed_text": {"type": "string"},
        "rejected": {"type": "array", "items": {
            "type": "object",
            "properties": {"observation": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["observation", "reason"], "additionalProperties": False}}},
    "required": ["issues", "target_section", "proposed_text", "rejected"],
    "additionalProperties": False,
}


def claude_analyst(model: str = ANALYST_MODEL, effort: str = "medium", client: Any = None):
    """An analyst (see agent_loops/analyst.py) backed by Claude.

    Defaults to Claude Sonnet 5.5: it runs once per round, not per request, so
    a stronger model than the worker costs little. Server-side refusal
    fallbacks are on (`fallbacks: "default"`), so a declined request is re-run
    on Anthropic's recommended fallback model instead of failing.
    `analyze.calls` and `analyze.usage` count what it has spent.
    """
    import json

    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    def analyze(gaps: list[dict], instructions: str) -> dict:
        content = (f"<current_instructions>\n{instructions}\n</current_instructions>\n\n"
                   f"<recurring_failures>\n{json.dumps(gaps, indent=1)}\n</recurring_failures>\n\n"
                   "Propose one change.")
        response = client.beta.messages.create(
            model=model, max_tokens=16000, system=ANALYST_INSTRUCTIONS,
            messages=[{"role": "user", "content": content}],
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": effort,
                           "format": {"type": "json_schema", "schema": CHANGE_SCHEMA}})
        analyze.calls += 1
        _add_usage(analyze.usage, response)
        if response.stop_reason in ("refusal", "max_tokens"):
            raise ModelStopped("refused" if response.stop_reason == "refusal" else "truncated",
                               f"The analyst stopped: {response.stop_reason}.")
        return json.loads(next(b.text for b in response.content if b.type == "text"))

    analyze.calls, analyze.usage = 0, {"input_tokens": 0, "output_tokens": 0}
    return analyze


DRAFTER_INSTRUCTIONS = """You review an AI agent's outputs that already passed every existing \
check, to find what the checks miss.

Look for problems that recur across several outputs and that a reader would care about, which \
none of the existing checks covers. For each, propose one pass/fail criterion a grader could \
apply to a single output, with a lesson the agent could follow.
- Only propose a problem you can show in at least two different outputs. For evidence, quote the \
output word for word (a short phrase) and give its task_id exactly.
- Don't propose anything an existing check already covers, and don't use an existing name.
- Name criteria in snake_case. Questions must be answerable from the output alone.
- It's fine to propose nothing. List what you considered and set aside in rejected."""

DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "proposals": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"}, "question": {"type": "string"},
                "lesson": {"type": "string"},
                "evidence": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}, "quote": {"type": "string"}},
                    "required": ["task_id", "quote"], "additionalProperties": False}}},
            "required": ["name", "question", "lesson", "evidence"],
            "additionalProperties": False}},
        "rejected": {"type": "array", "items": {
            "type": "object",
            "properties": {"observation": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["observation", "reason"], "additionalProperties": False}}},
    "required": ["proposals", "rejected"],
    "additionalProperties": False,
}


def claude_check_drafter(model: str = ANALYST_MODEL, effort: str = "medium", client: Any = None):
    """A check drafter (see analyst.draft_checks) backed by Claude, Sonnet 5.5 by default."""
    import json

    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    def draft(outputs: list[dict], existing: list[dict]) -> dict:
        content = (f"<existing_checks>\n{json.dumps(existing, indent=1)}\n</existing_checks>\n\n"
                   f"<passed_outputs>\n{json.dumps(outputs, indent=1)}\n</passed_outputs>")
        response = client.beta.messages.create(
            model=model, max_tokens=16000, system=DRAFTER_INSTRUCTIONS,
            messages=[{"role": "user", "content": content}],
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": effort,
                           "format": {"type": "json_schema", "schema": DRAFT_SCHEMA}})
        draft.calls += 1
        _add_usage(draft.usage, response)
        if response.stop_reason in ("refusal", "max_tokens"):
            raise ModelStopped("refused" if response.stop_reason == "refusal" else "truncated",
                               f"The drafter stopped: {response.stop_reason}.")
        return json.loads(next(b.text for b in response.content if b.type == "text"))

    draft.calls, draft.usage = 0, {"input_tokens": 0, "output_tokens": 0}
    return draft

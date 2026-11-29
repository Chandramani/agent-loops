"""Loop 1: the agent loop, written out by hand.

The model is asked what to do next. If it asks for tools, they are run and the
results are appended to the conversation. This repeats until the model answers
without asking for a tool, or the loop decides to stop.

Frameworks such as Deep Agents run this loop for you. It's written out here so
the other three loops have something concrete to wrap.

A model is any function that takes the message list and returns
{"content": str, "tool_calls": [{"id": str, "name": str, "args": dict}, ...]}.
The id is optional; one is made up if missing. Any other keys in the reply
(such as "raw", the provider's own content blocks) are kept on the assistant
message so the model can replay them on the next step. A reply may include
"usage": {"input_tokens": int, "output_tokens": int}, which the loop totals.

The model is called with `tools_disabled=True` on the final step. A model that
can't accept that keyword is called without it.

Every run ends with a stop reason:
    answered      the model gave a non-empty answer
    empty_answer  the model finished without tools but said nothing
    step_limit    no answer by the last step, even when asked to answer now
    stuck         the same tool call repeated, or tool errors kept coming
    over_budget   the run used more tokens than `max_tokens_total`
    refused       the model declined (raised as ModelStopped by the adapter)
    truncated     the model hit its output cap (raised as ModelStopped)
"""
from __future__ import annotations

import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Callable

Model = Callable[..., dict]
Tool = Callable[..., str]

FINAL_STEP_NOTE = ("This is your last step. Tools are no longer available. "
                   "Give your final answer now, using what you have so far.")
REPEAT_LIMIT = 3       # same (tool, args) this many times -> stuck
ERROR_STREAK_LIMIT = 3  # this many tool errors in a row -> stuck


class StepLimitReached(RuntimeError):
    """The model kept calling tools and never gave a final answer."""


class ModelStopped(RuntimeError):
    """The model stopped without a usable answer. `reason` is a stop reason."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def run_agent_loop(model: Model, tools: dict[str, Tool], task: str,
                   system: str = "", max_steps: int = 8,
                   raise_on_failure: bool = False,
                   max_tokens_total: int | None = None,
                   tool_timeout: float | None = None) -> dict:
    """Run the loop.

    Returns {"answer", "messages", "steps", "stop_reason", "usage"}. With
    `raise_on_failure`, a step limit raises StepLimitReached instead, as the
    loop did before stop reasons existed.

    `max_tokens_total` caps input plus output tokens across all steps. Steps
    count calls, a budget counts cost: a run that keeps re-reading a long
    context can be expensive in few steps. When it's spent, the run stops
    with "over_budget" and whatever answer the last step gave.

    `tool_timeout` (seconds) bounds each tool call. A call that runs longer
    goes back to the model as an error. Python can't kill a thread, so the
    slow call keeps running in the background until it returns.
    """
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": task})
    usage = {"input_tokens": 0, "output_tokens": 0}
    seen_calls: dict[str, int] = {}
    error_streak = 0

    def finish(answer: str, steps: int, reason: str) -> dict:
        if reason == "step_limit" and raise_on_failure:
            raise StepLimitReached(f"No final answer after {max_steps} steps.")
        return {"answer": answer, "messages": messages, "steps": steps,
                "stop_reason": reason, "usage": usage}

    for step in range(1, max_steps + 1):
        final = step == max_steps
        if final and step > 1:
            messages.append({"role": "user", "content": FINAL_STEP_NOTE})
        try:
            reply = _call(model, messages, tools_disabled=final and step > 1)
        except ModelStopped as stopped:
            return finish("", step, stopped.reason)
        for key in usage:
            usage[key] += (reply.get("usage") or {}).get(key, 0)
        spent = usage["input_tokens"] + usage["output_tokens"]

        calls = [{**call, "id": call.get("id") or f"call_{step}_{n}"}
                 for n, call in enumerate(reply.get("tool_calls") or [])]
        text = reply.get("content", "") or ""
        messages.append({**reply, "role": "assistant", "content": text, "tool_calls": calls})

        if not calls:
            return finish(text, step, "answered" if text.strip() else "empty_answer")
        if max_tokens_total is not None and spent >= max_tokens_total:
            return finish(text, step, "over_budget")
        if final:
            return finish(text, step, "step_limit")

        for call in calls:
            content, is_error = _run_tool(tools, call, tool_timeout)
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "name": call.get("name", ""), "content": content,
                             "is_error": is_error})
            error_streak = error_streak + 1 if is_error else 0
            key = json.dumps([call.get("name"), call.get("args")], sort_keys=True, default=str)
            seen_calls[key] = seen_calls.get(key, 0) + 1
            if seen_calls[key] >= REPEAT_LIMIT or error_streak >= ERROR_STREAK_LIMIT:
                return finish(text, step, "stuck")
    return finish("", max_steps, "step_limit")  # only reached when max_steps < 1


def _call(model: Model, messages: list[dict], tools_disabled: bool) -> dict:
    if tools_disabled and _accepts_tools_disabled(model):
        return model(messages, tools_disabled=True)
    return model(messages)


def _accepts_tools_disabled(model: Model) -> bool:
    try:
        params = inspect.signature(model).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "tools_disabled" or p.kind is p.VAR_KEYWORD for p in params)


def _run_tool(tools: dict[str, Tool], call: dict,
              timeout: float | None = None) -> tuple[str, bool]:
    """Run one tool call and return (text, is_error).

    Errors, including a timeout, go back to the model as text so it can recover.
    """
    name = call.get("name")
    tool = tools.get(name) if name else None
    if tool is None:
        return f"Error: unknown tool {name!r}. Available: {', '.join(sorted(tools))}", True
    args = call.get("args") or {}
    try:
        if timeout is None:
            return str(tool(**args)), False
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            return str(pool.submit(tool, **args).result(timeout=timeout)), False
        finally:
            pool.shutdown(wait=False)  # don't wait for a call that timed out
    except FutureTimeout:
        return f"Error: {name} took longer than {timeout:g}s and was abandoned.", True
    except Exception as error:
        return f"Error: {type(error).__name__}: {error}", True

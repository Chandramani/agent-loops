"""Loop 1: the agent loop, written out by hand.

The model is asked what to do next. If it asks for tools, they are run and the
results are appended to the conversation. This repeats until the model answers
without asking for a tool, or the step budget runs out.

Frameworks such as Deep Agents run this loop for you. It's written out here so
the other three loops have something concrete to wrap.

A model is any function that takes the message list and returns
{"content": str, "tool_calls": [{"name": str, "args": dict}, ...]}.
"""
from __future__ import annotations

from typing import Callable

Model = Callable[[list[dict]], dict]
Tool = Callable[..., str]


class StepLimitReached(RuntimeError):
    """The model kept calling tools and never gave a final answer."""


def run_agent_loop(model: Model, tools: dict[str, Tool], task: str,
                   system: str = "", max_steps: int = 8) -> dict:
    """Run the loop and return {"answer": str, "messages": [...], "steps": int}."""
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": task})

    for step in range(1, max_steps + 1):
        reply = model(messages)
        calls = reply.get("tool_calls") or []
        messages.append({"role": "assistant", "content": reply.get("content", ""),
                         "tool_calls": calls})
        if not calls:
            return {"answer": reply.get("content", ""), "messages": messages, "steps": step}
        for call in calls:
            messages.append({"role": "tool", "name": call["name"],
                             "content": _run_tool(tools, call)})
    raise StepLimitReached(f"No final answer after {max_steps} steps.")


def _run_tool(tools: dict[str, Tool], call: dict) -> str:
    """Run one tool call. Errors go back to the model as text so it can recover."""
    tool = tools.get(call["name"])
    if tool is None:
        return f"Error: unknown tool {call['name']!r}. Available: {', '.join(sorted(tools))}"
    try:
        return str(tool(**call.get("args", {})))
    except Exception as error:
        return f"Error: {type(error).__name__}: {error}"

"""Workers backed by a LangChain Deep Agent.

Deep Agents runs the agent loop itself and adds a file system, instructions
loaded from files, skills and subagents. Wrapped as a worker (prompt in, text
out), it drops into the verification, event and learning loops unchanged.

`personal_agent_worker` is the full version: an assistant that acts on one
workspace folder. Its standing instructions are files it loads every run
(`/memories/AGENTS.md`, plus `/memories/lessons.md` from the learning loop),
its procedures are skills it reads only when a request needs them, a model-call
cap ends runaway runs, and tools with side effects wait for a person's yes/no.

`deep_agent_worker` is the minimal version: instructions in code, no files.

Needs `pip install -r requirements.txt` and an API key for the chosen model.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_MODEL = "anthropic:claude-haiku-5-5"
Approve = Callable[[str, dict], bool]


def personal_agent_worker(workspace: str | Path, model: Any = DEFAULT_MODEL,
                          tools: Sequence[Callable] = (), approve: Approve | None = None,
                          gated: Sequence[str] = ("send_email", "delete"),
                          max_model_calls: int = 25) -> Callable[[str], str]:
    """Build a worker that acts on `workspace`.

    The agent sees `workspace` as `/` and can't reach anything outside it.
    Calls to any tool named in `gated` pause for `approve(tool_name, args)`;
    a False answer rejects the call and the agent is told so. The default asks
    on the terminal.

    After each call, `worker.last_run` holds a summary for traces: tool calls
    in order, skills read, approvals asked and given, model calls, tokens and a
    stop reason ("answered", "empty_answer" or "step_limit").
    """
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend
    from langchain.agents.middleware import ModelCallLimitMiddleware
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    agent = create_deep_agent(
        model=model,
        tools=list(tools),
        system_prompt="Your instructions are in /memories/AGENTS.md.",
        backend=FilesystemBackend(root_dir=str(workspace), virtual_mode=True),
        memory=["/memories/AGENTS.md", "/memories/lessons.md"],
        skills=["/skills/"],
        middleware=[ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end")],
        interrupt_on={name: {"allowed_decisions": ["approve", "reject"]} for name in gated},
        checkpointer=InMemorySaver(),  # needed to pause for approval and resume
    )
    approve = approve or ask_on_terminal

    def worker(prompt: str) -> str:
        config = {"configurable": {"thread_id": uuid.uuid4().hex}}
        state = agent.invoke({"messages": [{"role": "user", "content": prompt}]}, config)
        approvals = []
        while state.get("__interrupt__"):
            decisions = []
            for request in state["__interrupt__"][0].value["action_requests"]:
                approved = bool(approve(request["name"], request["args"]))
                approvals.append({"tool": request["name"], "args": request["args"],
                                  "approved": approved})
                decisions.append({"type": "approve"} if approved else
                                 {"type": "reject", "message": "Sam declined this action."})
            state = agent.invoke(Command(resume={"decisions": decisions}), config)
        worker.last_run = summarize_run(state["messages"], approvals, max_model_calls)
        return _text(state["messages"][-1].content) if state["messages"] else ""

    worker.last_run = None
    return worker


def summarize_run(messages: Sequence[Any], approvals: list[dict], max_model_calls: int) -> dict:
    """The parts of a deep agent run worth keeping in a trace.

    Uses the same keys as the hand-written loop's summary (steps, stop_reason,
    usage, tool_calls), plus what only a deep agent has: skills read, files
    touched and approvals.
    """
    ai = [m for m in messages if getattr(m, "type", "") == "ai"]
    calls = [c for m in ai for c in (getattr(m, "tool_calls", None) or [])]
    usage = {"input_tokens": 0, "output_tokens": 0}
    for m in ai:
        for key in usage:
            usage[key] += (getattr(m, "usage_metadata", None) or {}).get(key, 0)
    final = _text(ai[-1].content).strip() if ai else ""
    if len(ai) >= max_model_calls:
        stop_reason = "step_limit"
    else:
        stop_reason = "answered" if final else "empty_answer"
    return {
        "steps": len(ai),
        "stop_reason": stop_reason,
        "usage": usage,
        "tool_calls": [c["name"] for c in calls],
        "files": [c["args"]["file_path"] for c in calls
                  if c["name"] in ("write_file", "edit_file", "delete") and "file_path" in c["args"]
                  and not any(a["tool"] == c["name"] and a["args"] == c["args"] and not a["approved"]
                              for a in approvals)],
        "skills_read": [c["args"]["file_path"].split("/")[-2] for c in calls
                        if c["name"] == "read_file"
                        and c["args"].get("file_path", "").endswith("/SKILL.md")],
        "approvals": approvals,
    }


def ask_on_terminal(tool_name: str, args: dict) -> bool:
    """Default approval: show the call and ask yes/no."""
    shown = ", ".join(f"{key}={value!r}" for key, value in args.items())
    return input(f"\nAllow {tool_name}({shown})? [y/N] ").strip().lower() in ("y", "yes")


def deep_agent_worker(model: object, instructions: str,
                      tools: Sequence[Callable] = ()) -> Callable[[str], str]:
    """Build a minimal worker. `model` is a "provider:model" string or a chat model object."""
    from deepagents import create_deep_agent

    agent = create_deep_agent(model=model, tools=list(tools), system_prompt=instructions)

    def worker(prompt: str) -> str:
        state = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
        return _text(state["messages"][-1].content)

    return worker


def _text(content: object) -> str:
    """Message content is a string, or a list of blocks for some providers."""
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content
                   if isinstance(block, dict) and block.get("type") == "text")

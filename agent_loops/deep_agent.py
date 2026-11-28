"""A worker backed by a LangChain Deep Agent.

Deep Agents runs the agent loop itself and adds planning, a file system and
subagents. Wrapped as a worker (prompt in, text out), it drops into the
verification, event and learning loops unchanged.

Needs `pip install -r requirements.txt` and an API key for the chosen model.
"""
from __future__ import annotations

from typing import Callable, Sequence


def deep_agent_worker(model: object, instructions: str,
                      tools: Sequence[Callable] = ()) -> Callable[[str], str]:
    """Build a worker. `model` is a "provider:model" string or a chat model object."""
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

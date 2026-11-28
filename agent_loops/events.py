"""Loop 3: the event-driven loop.

The agent runs because something happened, not because someone typed a prompt.
Here the event source is a folder: each JSON file dropped into the inbox is one
event, such as {"type": "call_notes", "payload": {...}}. A webhook receiver for
a chat tool or a ticket system would write the same files.

Handled events move to done/. Events that fail, or have no handler, move to
failed/ with the reason alongside, so nothing is processed twice or lost.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

Handler = Callable[[dict], object]


def run_once(inbox: str | Path, handlers: dict[str, Handler]) -> dict:
    """Process every event waiting in the inbox, oldest first."""
    inbox = Path(inbox)
    done, failed = inbox / "done", inbox / "failed"
    done.mkdir(parents=True, exist_ok=True)
    failed.mkdir(parents=True, exist_ok=True)
    counts = {"done": 0, "failed": 0}

    for path in sorted(inbox.glob("*.json"), key=lambda p: (p.stat().st_mtime, p.name)):
        try:
            event = json.loads(path.read_text(encoding="utf-8"))
            handler = handlers.get(event.get("type", ""))
            if handler is None:
                raise LookupError(f"No handler for event type {event.get('type')!r}")
            handler(event.get("payload", {}))
        except Exception as error:  # one bad event must not stop the rest
            (failed / (path.stem + ".error.txt")).write_text(
                f"{type(error).__name__}: {error}\n", encoding="utf-8")
            path.rename(failed / path.name)
            counts["failed"] += 1
        else:
            path.rename(done / path.name)
            counts["done"] += 1
    return counts


def watch(inbox: str | Path, handlers: dict[str, Handler], interval: float = 5.0) -> None:
    """Poll the inbox until interrupted."""
    while True:
        run_once(inbox, handlers)
        time.sleep(interval)

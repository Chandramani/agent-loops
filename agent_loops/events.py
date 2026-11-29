"""Loop 3: the event-driven loop.

The agent runs because something happened, not because someone typed a prompt.
Here the event source is a folder: each JSON file dropped into the inbox is one
event, such as {"type": "call_notes", "payload": {...}}. A webhook receiver for
a chat tool or a ticket system would write the same files.

Handled events move to done/. Events that fail, or have no handler, move to
failed/ with the reason alongside, so nothing is processed twice or lost. An
event whose name is already taken in done/ or failed/ gets a numbered name
rather than replacing the earlier one.

Writers should create each event under another name (e.g. `.tmp`) and rename it
to `.json` when complete, so a half-written file is never picked up.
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

    for path in sorted(inbox.glob("*.json"), key=_age):
        if not path.exists():  # taken by someone else since the listing
            continue
        try:
            event = json.loads(path.read_text(encoding="utf-8"))
            handler = handlers.get(event.get("type", ""))
            if handler is None:
                raise LookupError(f"No handler for event type {event.get('type')!r}")
            handler(event.get("payload", {}))
        except Exception as error:  # one bad event must not stop the rest
            target = _move(path, failed)
            if target is not None:
                target.with_suffix(".error.txt").write_text(
                    f"{type(error).__name__}: {error}\n", encoding="utf-8")
            counts["failed"] += 1
        else:
            _move(path, done)
            counts["done"] += 1
    return counts


def _age(path: Path) -> tuple[float, str]:
    try:
        return path.stat().st_mtime, path.name
    except OSError:  # vanished between the listing and the sort
        return float("inf"), path.name


def _move(path: Path, folder: Path) -> Path | None:
    """Move `path` into `folder` without overwriting an earlier file of the same name.

    Returns the new path, or None if the move failed. A failed move is left for
    the next pass instead of stopping this one.
    """
    target, n = folder / path.name, 1
    while target.exists():
        target = folder / f"{path.stem}.{n}{path.suffix}"
        n += 1
    try:
        path.rename(target)
    except OSError:
        return None
    return target


def watch(inbox: str | Path, handlers: dict[str, Handler], interval: float = 5.0) -> None:
    """Poll the inbox until interrupted."""
    while True:
        run_once(inbox, handlers)
        time.sleep(interval)

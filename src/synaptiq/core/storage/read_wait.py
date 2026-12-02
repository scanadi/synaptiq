"""Bounded wait for a read-only index open while another process holds a lock.

LadybugDB refuses read-only opens while another process holds the index
read-write (``analyze``, an embedding store), and a read-only open also fails
fast while another process runs the WAL probe. Short-lived readers (CLI reads,
the standalone ``synaptiq mcp`` server) wait briefly instead of failing.

Deadline-bounded with jittered exponential backoff: many agents share one
tree, so readers must neither wait unbounded nor retry in a tight loop.
10 s covers an incremental analyze/watch commit or an embedding store; a
longer writer (full rebuild) gets a lock error naming its PID instead.
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from synaptiq.core.storage import ladybug_backend

READ_LOCK_WAIT_SECONDS = 10.0
_FIRST_RETRY_SECONDS = 0.5
_MAX_RETRY_SECONDS = 4.0
_LOCK_HOLDER_PID_RE = re.compile(r"held by PID (\d+)", re.IGNORECASE)

T = TypeVar("T")


def poll_with_backoff(
    attempt: Callable[[], T | None], *, on_wait: Callable[[], None] | None = None
) -> T | None:
    """Call *attempt* until it returns a value or the deadline passes (``None``).

    Same bound and jittered backoff as :func:`open_read_only_with_wait`;
    *on_wait* runs once, before the first sleep.
    """
    deadline = time.monotonic() + READ_LOCK_WAIT_SECONDS
    delay = _FIRST_RETRY_SECONDS
    announced = False
    while True:
        value = attempt()
        if value is not None:
            return value
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        if not announced and on_wait is not None:
            on_wait()
        announced = True
        time.sleep(min(delay * random.uniform(0.75, 1.25), remaining))
        delay = min(delay * 2, _MAX_RETRY_SECONDS)


def lock_holder(exc: BaseException) -> str:
    """Describe the process holding the LadybugDB lock, from the native error."""
    match = _LOCK_HOLDER_PID_RE.search(str(exc))
    if match:
        return f"another process (PID {match.group(1)})"
    return "another process"


def open_read_only_with_wait(
    db_path: Path,
    meta_path: Path | None,
    *,
    on_wait: Callable[[BaseException], None] | None = None,
) -> ladybug_backend.LadybugBackend:
    """``open_with_recovery(read_only=True)``, retrying lock errors until the deadline.

    *on_wait* is called once, with the first lock error, before the first
    sleep. A non-lock error is raised at once; the last lock error is raised
    once the deadline passes. Never takes, steals or cleans any lock.
    """
    deadline = time.monotonic() + READ_LOCK_WAIT_SECONDS
    delay = _FIRST_RETRY_SECONDS
    announced = False
    while True:
        try:
            return ladybug_backend.open_with_recovery(db_path, meta_path, read_only=True)
        except RuntimeError as exc:
            if not ladybug_backend.is_lock_error(exc):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            if not announced and on_wait is not None:
                on_wait(exc)
            announced = True
            time.sleep(min(delay * random.uniform(0.75, 1.25), remaining))
            delay = min(delay * 2, _MAX_RETRY_SECONDS)

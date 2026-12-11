"""What a pass is doing right now, when it's something slow that isn't
frames going through steps: preparing a model for the Neural Engine,
timing where something runs at a new size, compiling a helper. Shown with
how long it's taken so far (the quick try, the queue), so a long wait the
first time something meets a frame size doesn't look like a hang."""
from __future__ import annotations

import contextlib
import threading
import time

_local = threading.local()


def watch(progress) -> None:
    """The engine.Progress this thread's work reports to (None: nowhere)."""
    _local.progress = progress


def current_run():
    """The engine.Progress of the pass or quick try this thread runs (None
    outside one): tells one run from the next."""
    return getattr(_local, "progress", None)


@contextlib.contextmanager
def doing(text: str):
    """progress.activity = text while the block runs (nested: the innermost
    shows, then the outer one again)."""
    p = getattr(_local, "progress", None)
    if p is None:
        yield
        return
    before = (p.activity, p.activity_since)
    p.activity, p.activity_since = text, time.time()
    try:
        yield
    finally:
        p.activity, p.activity_since = before


def one_line(e: BaseException, n: int = 160) -> str:
    """An exception as one short line, for a note in the log: torch's
    messages run to several lines, and the Log shows each as a line of its
    own (the reason then read "... (Size-like symbols: none)" and, on the
    next line, "Cau)")."""
    text = " ".join(str(e).split())
    return f"{type(e).__name__}: {text[:n]}{'…' if len(text) > n else ''}" if text else type(e).__name__

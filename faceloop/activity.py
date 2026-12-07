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

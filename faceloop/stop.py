"""Stopping a pass from another thread (the Build page's Stop, the queue's),
also from inside a long wait that doesn't come back to a checkpoint between
steps: a Core ML preparation, which can take minutes (models/coreml.py)."""
from __future__ import annotations

import threading


class StopRequested(BaseException):
    """A BaseException, like KeyboardInterrupt: the many `except Exception`
    fallbacks (a model Core ML can't take stays on the GPU, remembered) must
    not take a stop for a failure, remember it and carry on."""


_local = threading.local()


def watch(controls) -> None:
    """The controls whose Stop this thread's long waits answer (None: none)."""
    _local.controls = controls


def check() -> None:
    """Raise StopRequested if this thread's pass was asked to stop."""
    c = getattr(_local, "controls", None)
    if c is not None and c.stop_requested:
        raise StopRequested()

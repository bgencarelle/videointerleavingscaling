"""Optional fusing of the heavy per-pixel methods with torch.compile.

Methods like ICBI run hundreds of small whole-frame operations per call; on
the Mac GPU most of their time is launching them. torch.compile can merge a
function's operations into a few GPU kernels. The first call at each frame
size compiles (seconds to a minute; cached on disk afterwards).

Off by default until measured: FACELOOP_COMPILE=1 turns it on (the speed
test's --compile compares both). If compiling or running a compiled
function fails, that function falls back to the plain version for the rest
of the session, with one line in the log.
"""
from __future__ import annotations

import os
import threading

import torch

_lock = threading.Lock()
_compiled: dict = {}
_broken: set = set()
ENABLED = os.environ.get("FACELOOP_COMPILE", "0") not in ("", "0", "no", "off")


def set_enabled(on: bool) -> None:
    global ENABLED
    ENABLED = bool(on)


def fused(fn, device: torch.device | None = None):
    """fn itself, or a compiled version of it that falls back to fn if
    torch.compile can't handle it."""
    if not ENABLED or fn in _broken:
        return fn
    with _lock:
        c = _compiled.get(fn)
        if c is None:
            try:
                c = torch.compile(fn, dynamic=False)
            except Exception as e:  # noqa: BLE001
                _give_up(fn, e)
                return fn
            _compiled[fn] = c

    def run(*a, **k):
        if fn in _broken:
            return fn(*a, **k)
        try:
            return c(*a, **k)
        except Exception as e:  # noqa: BLE001
            _give_up(fn, e)
            return fn(*a, **k)
    return run


def _give_up(fn, e):
    if fn not in _broken:
        _broken.add(fn)
        print(f"note: compiling {fn.__name__} failed ({type(e).__name__}: {str(e)[:200]}); "
              "using the plain version")

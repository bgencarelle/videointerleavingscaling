"""Fusing of the heavy per-pixel methods with torch.compile.

Methods like ICBI run hundreds of small whole-frame operations per call; on
the Mac GPU most of their time is launching them. torch.compile merges a
function's operations into a few GPU kernels. The first call at each frame
size compiles (seconds to half a minute; PyTorch caches it on disk).

Which functions: on the Mac GPU, the ones the speed test showed faster
fused (ON_BY_DEFAULT; measured on an M1: ICBI 21x, Super-xBR 13-22x, DPID
15-25x, Super Eagle 9x, Super 2xSaI 4-5x, 2xSaI 2-4x, NEDI 2-2.5x).
Elsewhere, and for the rest, the plain version. FACELOOP_COMPILE=1 fuses
every fusable function on any device, FACELOOP_COMPILE=0 none.

If compiling or running a compiled function fails, that function falls back
to the plain version for the rest of the session, with one line in the log
(the reason is kept in ERRORS).
"""
from __future__ import annotations

import os
import threading

import torch

_lock = threading.Lock()
_compiled: dict = {}
_broken: set = set()
ERRORS: dict = {}

ON_BY_DEFAULT = {"_icbi_round", "_nedi_fill",
                 "superxbr", "supereagle", "super2xsai", "sai2x", "_dpid_core",
                 "_xbr_rules", "_xbr_blend"}
# not on: scalefx (no faster). xBR is fused in two stages because fused
# whole it needs 33 input buffers and Metal allows 31 per kernel.

_env = os.environ.get("FACELOOP_COMPILE", "").strip().lower()
# None = automatic (the list above, on the Mac GPU); True = everything; False = nothing
ENABLED = None if _env == "" else _env not in ("0", "no", "off", "false")

# each frame size, and each of a method's constant settings, is its own
# compiled version; ICBI x8 alone needs dozens, more than PyTorch keeps by default
RECOMPILE_LIMIT = 256


def set_enabled(on) -> None:
    """True: fuse everything fusable; False: nothing; None: automatic."""
    global ENABLED
    ENABLED = on


def wanted(fn, device: torch.device | None) -> bool:
    if fn in _broken or ENABLED is False:
        return False
    if ENABLED is True:
        return True
    return fn.__name__ in ON_BY_DEFAULT and device is not None and torch.device(device).type == "mps"


def _raise_limits():
    try:
        cfg = torch._dynamo.config
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(cfg, name) and getattr(cfg, name) < RECOMPILE_LIMIT:
                setattr(cfg, name, RECOMPILE_LIMIT)
        if hasattr(cfg, "accumulated_recompile_limit"):
            cfg.accumulated_recompile_limit = max(cfg.accumulated_recompile_limit, 8 * RECOMPILE_LIMIT)
        elif hasattr(cfg, "accumulated_cache_size_limit"):
            cfg.accumulated_cache_size_limit = max(cfg.accumulated_cache_size_limit, 8 * RECOMPILE_LIMIT)
    except Exception:  # noqa: BLE001
        pass


def fused(fn, device: torch.device | None = None):
    """fn itself, or a compiled version of it that falls back to fn if
    torch.compile can't handle it."""
    if not wanted(fn, device):
        return fn
    with _lock:
        c = _compiled.get(fn)
        if c is None:
            _raise_limits()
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
        msg = f"{type(e).__name__}: {str(e)[:600]}"
        ERRORS[fn.__name__] = msg
        print(f"note: compiling {fn.__name__} failed ({msg[:300]}); using the plain version", flush=True)

"""Sharpen and soften as a step (the size never changes), through ffmpeg's
own filters (see ffilter.py); the settings are the filters' own, by
ffmpeg's names.

Modes
  unsharp  ffmpeg's unsharp: a matrix lx x ly (odd, 3-23, together at most
           26) and an amount la (-2..5; above 0 sharpens, below 0 blurs) on
           the brightness, and the same (cx, cy, ca) on the colour. ffmpeg's
           defaults: 5 x 5, 1.0 on the brightness, 0 (left alone) on colour.
  gblur    ffmpeg's gblur (Gaussian blur): sigma (0-1024, ffmpeg's 0.5),
           sigmaV for up and down (-1: the same as sigma), steps (1-6, 1)
  cas      ffmpeg's cas, its port of AMD's FidelityFX contrast-adaptive
           sharpening: strength 0-1 (0.5 here; ffmpeg's own 0 changes almost
           nothing)
"""
from __future__ import annotations

import torch

MODES = ("unsharp", "gblur", "cas")
DEFAULTS = {
    "unsharp": {"lx": 5, "ly": 5, "la": 1.0, "cx": 5, "cy": 5, "ca": 0.0},
    "gblur": {"sigma": 0.5, "sigmaV": -1.0, "steps": 1},
    "cas": {"strength": 0.5},
}
KEYS = {m: set(d) for m, d in DEFAULTS.items()}
# ffmpeg's gblur corrupts memory and takes the whole program down on frames
# one pixel wide and up to three high (seen with PyAV's ffmpeg 7); frames
# under 4 pixels a side aren't given to it at all
GBLUR_MIN = 4


def too_small(step: dict, w: int, h: int) -> str | None:
    """Why ffmpeg's filter can't take frames this size, or None."""
    if step.get("mode", "unsharp") == "gblur" and min(w, h) < GBLUR_MIN:
        return (f"ffmpeg's gblur crashes on frames this small ({w}x{h}); it needs at least "
                f"{GBLUR_MIN} pixels a side")
    return None


def _settings(step: dict) -> tuple[str, dict]:
    mode = step.get("mode", "unsharp")
    return mode, {**DEFAULTS[mode], **{k: v for k, v in step.items() if k in KEYS[mode]}}


def enhance(x: torch.Tensor, step: dict) -> torch.Tensor:
    """(N, 3, H, W) in 0..1 -> the same through the ffmpeg filter."""
    from .ffilter import map_frames, run
    from .recipe import RecipeError
    why = too_small(step, x.shape[-1], x.shape[-2])
    if why:
        raise RecipeError(f"soften: {why}")
    mode, d = _settings(step)
    return map_frames(x, lambda a: run(a, [(mode, d)]))


def validate(s: dict, where: str) -> None:
    from .recipe import RecipeError
    mode = s.get("mode", "unsharp")
    if mode not in MODES:
        raise RecipeError(f"{where}: enhance mode must be one of {', '.join(MODES)} (ffmpeg's filters)")
    extra = set(s) - {"op", "mode"} - KEYS[mode]
    if extra:
        raise RecipeError(f"{where}: {mode} doesn't take {', '.join(sorted(extra))}")
    _, d = _settings(s)
    isnum = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)   # noqa: E731
    if mode == "unsharp":
        for a, b in (("lx", "ly"), ("cx", "cy")):
            for k in (a, b):
                if not isinstance(d[k], int) or isinstance(d[k], bool) or d[k] % 2 == 0 or not 3 <= d[k] <= 23:
                    raise RecipeError(f"{where}: {k} must be an odd number of pixels, 3 to 23")
            if d[a] + d[b] > 26:
                raise RecipeError(f"{where}: {a} and {b} together can be at most 26 (ffmpeg's limit)")
        for k in ("la", "ca"):
            if not isnum(d[k]) or not -2 <= d[k] <= 5:
                raise RecipeError(f"{where}: {k} must be -2 to 5")
    elif mode == "gblur":
        if not isnum(d["sigma"]) or not 0 <= d["sigma"] <= 1024:
            raise RecipeError(f"{where}: sigma must be 0 to 1024")
        if not isnum(d["sigmaV"]) or not (d["sigmaV"] == -1 or 0 <= d["sigmaV"] <= 1024):
            raise RecipeError(f"{where}: sigmaV must be 0 to 1024, or -1 (the same as sigma)")
        if not isinstance(d["steps"], int) or isinstance(d["steps"], bool) or not 1 <= d["steps"] <= 6:
            raise RecipeError(f"{where}: steps must be 1 to 6")
    elif not isnum(d["strength"]) or not 0 <= d["strength"] <= 1:
        raise RecipeError(f"{where}: strength must be 0 to 1")
    if "width" in s:
        raise RecipeError(f"{where}: this step keeps the size, so it takes no width")


def _changed(s: dict) -> dict:
    mode = s.get("mode", "unsharp")
    return {k: s[k] for k in sorted(KEYS[mode]) if k in s and s[k] != DEFAULTS[mode][k]}


def describe(s: dict) -> str:
    mode, d = _settings(s)
    if mode == "unsharp":
        out = f"unsharp {d['lx']}x{d['ly']} {d['la']:g}"
        if d["ca"]:
            out += f", colour {d['cx']}x{d['cy']} {d['ca']:g}"
        return out
    if mode == "gblur":
        return f"gaussian blur {d['sigma']:g}" + (f"/{d['sigmaV']:g}" if d["sigmaV"] != -1 else "") + \
            (f" x{d['steps']}" if d["steps"] != 1 else "")
    return f"CAS {d['strength']:g}"


def slug(s: dict) -> str:
    mode = s.get("mode", "unsharp")
    short = {"unsharp": "usm", "gblur": "gblur", "cas": "cas"}[mode]
    parts = [f"{k}{v:g}" for k, v in _changed(s).items()]
    return (short + "".join(parts)).replace(".", "p").replace("-", "m")

"""The colour holds that run at the end of each cycle (the old-style hold,
which runs after every step, is in engine.py: hold_colour).

curves: at the end of each cycle, each colour channel's
tones are pulled a few levels back toward the frame's as the lead-in left it
(where the loop starts), by ffmpeg's curves filter. faceloop only reads where
the tones sit (the glue's meter) and sets the curve's points; ffmpeg changes
the pixels.

Readings ("marks"): for red, green and blue, the levels below which 1, 10,
25, 50, 75, 90 and 99% of the pixels sit. Each frame's are read once, as it
comes out of the lead-in (not from the source file: shrinking to the loop
size alone moves them by up to 14 levels, unevenly between the colours, and
the hold would tug every cycle toward a size the loop never has). After a
cycle the output's are read, and each mark is moved toward the reference by
at most `window` levels (3 by default). Drift (a level or two a pass, always
the same way: Cinepak green, MPEG-1 darker, waifu2x darker), and steps
pushing different ways, stay pinned; what a tool really does, usually far
more than a few levels, gets through. Being a curve per channel, it can't
move anything or change detail: the same value becomes the same value
everywhere in the frame.

grey: one gain per channel (ffmpeg's colorchannelmixer: rr, gg, bb) so
each channel's average comes back to the frame's as the lead-in left it.
A grey-card white balance with the lead-in as the card.

grayworld: ffmpeg's grayworld filter, as it is: it makes each frame's
average colour neutral (it doesn't look at where the loop started; a warm
face is taken toward grey once, then kept there).
"""
from __future__ import annotations

import numpy as np

MARKS = (1, 10, 25, 50, 75, 90, 99)   # percent
WINDOW_DEFAULT = 3
WINDOW_MAX = 32   # beyond this it is an uncapped match, which swings hues where a tool mixes colours
_GAP = 3 / 255    # ffmpeg's curves refuses points closer than this (and this close to black or white)


def marks(a: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (3, len(MARKS)) levels, from each channel's histogram
    (read between whole levels, so a drift of a fraction of a level shows)."""
    out = np.empty((3, len(MARKS)))
    flat = a.reshape(-1, 3)
    n = flat.shape[0]
    for c in range(3):
        h = np.bincount(flat[:, c], minlength=256).astype(np.float64)
        cdf = np.cumsum(h)
        for k, p in enumerate(MARKS):
            t = p / 100 * n
            lv = int(np.searchsorted(cdf, t))
            lv = min(lv, 255)
            below = cdf[lv - 1] if lv > 0 else 0.0
            out[c, k] = lv - 0.5 + (t - below) / max(h[lv], 1.0)
    return out.clip(0, 255)


def pull(a: np.ndarray, ref: np.ndarray, window: float) -> np.ndarray:
    """a moved toward ref's marks, at most `window` levels at each mark, by
    ffmpeg's curves (monotone, through black and white). Unchanged when no
    mark needs to move."""
    have = marks(a)
    want = have + np.clip(ref - have, -window, window)
    if np.abs(want - have).max() < 0.05:
        return a
    from .ffilter import run
    o = {"interp": "pchip"}
    for c, name in enumerate(("red", "green", "blue")):
        pts = [(0.0, 0.0)]
        for x, y in zip(have[c] / 255, want[c] / 255):
            if _GAP < x < 1 - _GAP and x >= pts[-1][0] + _GAP:
                pts.append((x, float(min(max(y, pts[-1][1]), 1.0))))
        pts.append((1.0, 1.0))
        o[name] = " ".join(f"{x:.5f}/{y:.5f}" for x, y in pts)
    return run(a, [("curves", o)])


GAIN_MAX = 2.0   # colorchannelmixer takes -2..2


def means(a: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (3,) each channel's average level."""
    return a.reshape(-1, 3).mean(0, dtype=np.float64)


def balance(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """a with each channel scaled (ffmpeg's colorchannelmixer) so its average
    is ref's. Unchanged when no channel is off by 0.05 of a level."""
    have = means(a)
    if np.abs(ref - have).max() < 0.05:
        return a
    from .ffilter import run
    g = [float(np.clip(r / max(h, 0.5), 1 / GAIN_MAX, GAIN_MAX)) for r, h in zip(ref, have)]
    return run(a, [("colorchannelmixer", {"rr": f"{g[0]:.6f}", "gg": f"{g[1]:.6f}", "bb": f"{g[2]:.6f}"})])


def grayworld(a: np.ndarray) -> np.ndarray:
    from .ffilter import run
    return run(a, [("grayworld", {})])


def reference(method: str):
    """What a frame's reference is read as for `method` (None: it needs none)."""
    return {"curves": marks, "grey": means}.get(method)

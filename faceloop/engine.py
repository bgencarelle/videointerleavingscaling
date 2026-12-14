"""Runs a pass over one source folder.

Frames are processed in batches. Each batch runs the lead-in once (down to
the loop size), then every cycle in memory at the loop size. At each save
point a copy is finished back to the source size and written. When a
batch is done, a marker records it, so a stopped or crashed run resumes at
the first unfinished batch (and re-runs only that batch).
"""
from __future__ import annotations

import contextlib
import copy
import csv
import datetime as _dt
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from . import __version__, activity, stop
from .colour import Transfer, curves_from_icc, quantize
from .imageio import list_frames, load_as_saved, load_frame, probe, save_frame, webp_backend
from .kernels import KernelResizer
from .recipe import Recipe, RecipeError, pattern_text
from .sizes import Size, gradual_sizes, gradual_text, size_for
from .throttle import THROTTLE


# ------------------------------------------------------------- devices
def pick_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def total_ram_bytes() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 16 * 1024 ** 3


# ------------------------------------------------------------- steps
HOLD_GRID = 8   # colour hold: block averages over blocks of 8 pixels at the smaller size the step meets
SOURCE_REF_W = 192   # the source hold's reference: each source frame area-scaled to this width (run_pass)
SEEN_REF_W = 512   # hold_alpha / hold_black: which source pixels the hold counts, at up to this width
DETAIL_REF_W = 512   # the detail hold's reference: each source frame's lightness at up to this width
DETAIL_GAIN_MAX = 1.5   # the detail hold changes a block's detail by at most this factor a step
HOLD_ROUNDS = 4


def hold_colour(y: torch.Tensor, x: torch.Tensor, ctx, stored: bool = False,
                mask: torch.Tensor | None = None) -> torch.Tensor:
    """The old-style colour hold (hold_method "classic"). Steps drift: each pass shifts the colour or brightness a little and a
    loop piles it up. AI: waifu2x darkens about 0.2 of 255 per pass, IRN's
    enlarge tints pink. Old video codecs' colour conversions round (40
    passes: Cinepak turns green, MPEG-1 darkens 47). Classic filters too, in
    combination: nearest shrink then bicubic grow lifts the darks (+24 in 30
    cycles on a test face), Super Eagle and hq2x darken 3-4 in 30. So every
    step in a cycle is held (turns, mirrors and the colour steps excepted). This keeps the
    output's coarse colour (block averages) equal to the input's and leaves everything finer than that
    (detail, edges, texture, noise) as the model made it. The averages are
    taken the way the recipe's resizes blend (linear light or the stored
    values): measured over 25 cycles, holding them any other way fights the
    resizes and can drift more than no hold at all.
    stored=True holds the averages of the stored values whatever the light
    setting: codecs work on the stored values, so their drift is there (held
    in linear light, codec noise pushes the stored averages up: +14 red in
    20 passes of MPEG-1 on a test face).
    hold_method "source": the same, but against each frame's source
    (ctx.src_ref, area-scaled: block averages survive scaling exactly in the
    light they're taken in), in the lead-in and finish too, so nothing a
    step leaves behind, nor what steps do to each other (codec noise
    averaged in linear light by the next resize brightens), can pile up.
    y: the step's output, x: its input (encoded 0..1, any sizes).
    mask: (1, 1, h, w) of y, 1 where it shows, 0 where it is see-through
    (transparent gaps): the block averages are of what shows, and only that
    is corrected, so the hold doesn't brighten the picture to make up for
    gaps nobody sees. With hold_alpha / hold_black (ctx.src_seen) the same
    goes for the source's see-through or black areas: they're left out of
    both sides' averages and left as they are."""
    source = ctx.hold_method == "source" and ctx.src_ref is not None
    if ctx.cycle < 1 and not source:   # in cycles: the lead-in and finish run once, nothing piles up
        return y
    tr = ctx.transfer
    # one scale for every step against the one reference: the stored values,
    # as the file shows them (measuring codecs there and resizes in linear
    # light, the two pull the same pixels toward different targets each
    # cycle, and with WebP 60 cycles crushed a quarter of a face to black)
    lin = ctx.light == "linear" and not stored and not source
    hy, wy = y.shape[-2:]
    seen = _seen(ctx, y.shape[0], hy, wy, y.device)
    if seen is not None:
        mask = seen if mask is None else seen * mask
    n_x = None   # the share of each block counted on the reference's side
    if source:
        ref = _batch_ref(ctx, "src_ref", y.shape[0], y.device)
        for st in ctx.undo:   # the frames' turns and mirrors so far
            ref = _orient(ref, st)
        cw = max(1, min(x.shape[-1], wy, ref.shape[-1]) // ctx.hold_block)
        ch = max(1, round(cw * hy / wy))
        m_x = None if seen is None else _seen(ctx, y.shape[0], ref.shape[-2], ref.shape[-1], y.device)
        lo_x, n_x = _block_means(ctx, ref, m_x, cw, ch)
        del ref
        Y = tr.decode(y) if lin else y
    else:
        X, Y = (tr.decode(x), tr.decode(y)) if lin else (x, y)
        cw = max(1, min(X.shape[-1], wy) // ctx.hold_block)
        ch = max(1, round(cw * hy / wy))
        m_x = None if seen is None else _seen(ctx, y.shape[0], X.shape[-2], X.shape[-1], y.device)
        lo_x, n_x = _block_means(ctx, X, m_x, cw, ch)
        del X
    # a few rounds: the smooth (bilinear) correction and clipping at black and
    # white leave some of the difference the first time; steps that pile up
    # detail (BasicVSR) need the rounds
    s = hold_strength_now(ctx) / 100
    if s <= 0:
        return tr.encode(Y) if lin else Y
    y0 = Y.clone() if s < 1 else None
    shown = None if mask is None else ctx.resizer.resize(mask, cw, ch, "area")
    # blocks with (next to) nothing counted on either side aren't held
    ok = None if shown is None and n_x is None else \
        ((shown if shown is not None else 1.0) > 1e-3) & ((n_x if n_x is not None else 1.0) > 1e-3)
    if ok is not None:
        ok = ok.float()
        spread = F.interpolate(ok, size=(hy, wy), mode="bilinear", align_corners=False).clamp_min_(1e-6)
    for _ in range(HOLD_ROUNDS):
        if mask is None:
            lo_y = ctx.resizer.resize(Y, cw, ch, "area")
        else:   # the average of what shows
            lo_y = ctx.resizer.resize(Y * mask, cw, ch, "area").div_(shown.clamp_min(1e-6))
        diff = _held_part(lo_x, lo_y, ctx.hold_space, tr, lin)   # always all rounds: frames stay independent of their batch
        if ok is None:
            corr = F.interpolate(diff, size=(hy, wy), mode="bilinear", align_corners=False)
        else:   # spread from the blocks that are held only, so the picture next to a left-out area gets all of it
            corr = F.interpolate(diff * ok, size=(hy, wy), mode="bilinear", align_corners=False).div_(spread)
        if mask is not None:
            corr = corr.mul_(mask)
        Y = Y.add_(corr).clamp_(0, 1)   # in place: frames here can be big
        del corr
    if y0 is not None:   # only part of the way back
        Y = y0.add_(Y.sub_(y0).mul_(s))
    return tr.encode(Y) if lin else Y


def _batch_ref(ctx, name: str, n: int, device, scale: float = 1.0) -> torch.Tensor:
    """The batch's frames of a hold reference (ctx.src_ref, src_seen,
    src_detail) as float32 on the device, times scale: read and copied over
    once per batch, not at every step. Not to be changed in place."""
    arr = getattr(ctx, name)
    key = (id(arr), ctx.frame0, n, str(device), scale)
    got = ctx.ref_cache.get(name)
    if got is None or got[0] != key:
        t = torch.from_numpy(np.array(arr[ctx.frame0:ctx.frame0 + n], dtype=np.float32)).to(device)
        got = ctx.ref_cache[name] = (key, t * scale if scale != 1.0 else t)
    return got[1]


def _block_means(ctx, x: torch.Tensor, m: torch.Tensor | None, cw: int, ch: int):
    """x's block averages (cw x ch blocks) of the pixels m counts (all
    without m), and the share counted (None without m)."""
    if m is None:
        return ctx.resizer.resize(x, cw, ch, "area"), None
    n = ctx.resizer.resize(m, cw, ch, "area")
    return ctx.resizer.resize(x * m, cw, ch, "area").div_(n.clamp_min(1e-6)), n


def _seen(ctx, n: int, h: int, w: int, device) -> torch.Tensor | None:
    """(n, 1, h, w) 1 where the hold counts a pixel, 0 where it leaves it out
    (hold_alpha / hold_black): the batch's frames' ctx.src_seen, turned as the
    frames are, at h x w, against the threshold. None when nothing is left out."""
    if ctx.src_seen is None:
        return None
    a = _batch_ref(ctx, "src_seen", n, device, 1 / 255.0)
    for st in ctx.undo:
        a = _orient(a, st)
    if a.shape[-2:] != (h, w):
        a = ctx.resizer.resize(a, w, h, "area" if w * h < a.shape[-1] * a.shape[-2] else "bilinear")
    t = ctx.hold_alpha / 100 if ctx.hold_alpha else 0.5
    return (a >= t - 0.5 / 255).float()


def source_seen(arr: np.ndarray, alpha: np.ndarray | None, black: int) -> np.ndarray:
    """(H, W) uint8 of one source frame: how much the hold counts each pixel,
    its alpha (255 without one), 0 where all its channels are below `black`
    (hold_black; 0: off)."""
    s = alpha.copy() if alpha is not None else np.full(arr.shape[:2], 255, np.uint8)
    if black:
        s[arr.max(-1) < black] = 0
    return s


DETAIL_SIGMA = 1.0   # the detail hold's band: the frame minus a Gaussian blur of this many pixels


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """(n, c, h, w) Gaussian blur, edges replicated."""
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-t * t / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[1]
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def hold_detail(y: torch.Tensor, ctx) -> torch.Tensor:
    """The detail hold (hold_detail %, with the source hold): the finest
    detail (the frame minus a slight blur) scaled, block by block, toward how
    much of it the source has at the same size: what repeated resizing and
    compression wear away first. Measured on the lightness (Rec. 709 luma of
    the stored values) at the step's size or the reference's (DETAIL_REF_W),
    whichever is smaller, and applied to the three colours alike. At most
    DETAIL_GAIN_MAX either way a step, and toward the source's own amount
    only: it puts back what the source had, it doesn't sharpen past it. The
    band averages out over a block, so the colour hold's block averages stay.
    y: the held output (encoded 0..1)."""
    ref = _batch_ref(ctx, "src_detail", y.shape[0], y.device)
    for st in ctx.undo:
        ref = _orient(ref, st)
    hy, wy = y.shape[-2:]
    ws = min(wy, ref.shape[-1])
    hs = max(1, round(ws * hy / wy))
    cw = max(1, ws // ctx.hold_block)
    ch = max(1, round(cw * hy / wy))
    rs = ctx.resizer.resize

    def energy(lum):   # each block's finest detail: the RMS of lum minus its blur
        band = lum - _blur(lum, DETAIL_SIGMA)
        return rs(band * band, cw, ch, "area").clamp_min(0).sqrt()
    w = torch.tensor([0.2126, 0.7152, 0.0722], device=y.device, dtype=y.dtype).view(1, 3, 1, 1)
    lum = (y * w).sum(1, keepdim=True)
    e_y = energy(rs(lum, ws, hs, "area") if ws != wy else lum)
    e_r = energy(rs(ref, ws, hs, "area"))
    floor = 0.5 / 255   # blocks with next to no detail (flat areas, either side) are left alone
    g = torch.where((e_y > floor) & (e_r > floor), e_r / e_y.clamp_min(1e-6), torch.ones_like(e_y))
    g = g.clamp(1 / DETAIL_GAIN_MAX, DETAIL_GAIN_MAX) ** (ctx.hold_detail / 100)
    g = F.interpolate(g, size=(hy, wy), mode="bilinear", align_corners=False)
    sigma = DETAIL_SIGMA * wy / ws   # the same band at the step's own size
    return (y + (y - _blur(y, sigma)) * (g - 1)).clamp_(0, 1)


def source_luma(arrs) -> np.ndarray:
    """(N, 1, H, W) float16 lightness (Rec. 709 luma of the stored values) of
    source frames as loaded ((H, W, 3) uint8): the detail hold's copy mode."""
    a = np.stack(arrs).astype(np.float32)
    return ((a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722) / 255.0)[:, None].astype(np.float16)


def copy_detail(y: torch.Tensor, ctx) -> torch.Tensor:
    """The detail hold's copy mode (hold_detail %, with the source hold): the
    frame's finest lightness detail (the frame minus a slight blur) is moved
    hold_detail % of the way to the source frame's own finest detail at that
    place, at the step's size, the same on the three colours. Unlike the
    amount mode it brings back the source's texture itself, not just how
    strong it was; at 100% the finest detail is the source's after every
    step. The band averages out over a block, so the colour hold's block
    averages stay. Frames bigger than the source get the source's finest
    detail as it is at that size (it has nothing finer). y: the held output
    (encoded 0..1)."""
    first, lum = ctx.src_luma
    k0 = ctx.frame0 - first
    ref = torch.from_numpy(np.asarray(lum[k0:k0 + y.shape[0]], dtype=np.float32)).to(y.device)
    for st in ctx.undo:
        ref = _orient(ref, st)
    hy, wy = y.shape[-2:]
    hr, wr = ref.shape[-2:]
    if (wr, hr) != (wy, hy):
        ref = ctx.resizer.resize(ref, wy, hy, "area" if wy * hy < wr * hr else "bicubic")
    sigma = DETAIL_SIGMA * max(1.0, wy / wr)
    w = torch.tensor([0.2126, 0.7152, 0.0722], device=y.device, dtype=y.dtype).view(1, 3, 1, 1)
    lum_y = (y * w).sum(1, keepdim=True)
    d = (ref - _blur(ref, sigma)) - (lum_y - _blur(lum_y, sigma))
    return (y + d * (ctx.hold_detail / 100)).clamp_(0, 1)


def _held_part(want: torch.Tensor, have: torch.Tensor, space: str, tr, lin: bool) -> torch.Tensor:
    """The block averages' correction (want - have, same scale as the blocks),
    keeping only what the hold holds. "rgb": all of it. "colour" / "lightness":
    both block colours to OKLab, only a and b (the colour) or only L (the
    lightness) moved to want's, back to the blocks' scale. The averages stay
    averages of the pixels as they are (averaging OKLab itself would be biased:
    it's curved), so "rgb" here is the hold exactly as it always was."""
    if space == "rgb":
        return want - have
    from .colour import linear_from_oklab, oklab_from_linear
    to_lin = (lambda t: t) if lin else tr.decode
    lw, lh = oklab_from_linear(to_lin(want.clamp(0, 1))), oklab_from_linear(to_lin(have.clamp(0, 1)))
    keep = (slice(1, 3) if space == "colour" else slice(0, 1))
    tgt = lh.clone()
    tgt[:, keep] = lw[:, keep]
    out = linear_from_oklab(tgt).clamp(0, 1)
    return (out if lin else tr.encode(out)) - have


@dataclass
class StepContext:
    src: Size
    transfer: Transfer
    light: str
    rounding: str
    resizer: KernelResizer
    models: object | None  # faceloop.models.ModelManager
    loop: Size | None = None  # size after the lead-in
    precision: str = "fp32"   # AI models: "fp32" | "fp16"
    hold_method: str = "classic"   # the colour hold: classic (hold_colour, every step) | curves | grey | grayworld (hold.py, each cycle) | off
    colour_hold: int = 3      # curves: levels a cycle's tones may be pulled back toward where the loop starts
    hold_space: str = "rgb"   # source / old-style hold: rgb (all of it) | colour (OKLab a, b only) | lightness (OKLab L only)
    hold_strength: int = 100  # source / old-style hold: % of the drift taken back
    hold_block: int = HOLD_GRID  # source / old-style hold: block size, pixels at the smaller size the step meets
    hold_detail: int = 0      # source hold: % of each block's detail (variation around its average) put back to the source's; 0 off
    hold_ramp: dict | None = None   # hold_strength moving to {"to": %} by {"cycles": n} (ramp.py)
    soft_clip: int = 0        # resizes: overshoot past black and white rolled off over this many levels (0: cut flat)
    src_detail: object | None = None   # its reference: (n, 1, h, w) source lightness at up to DETAIL_REF_W, stored values
    hold_detail_mode: str = "amount"   # "copy": toward the source's own detail (copy_detail)
    hold_alpha: int = 0       # source / old-style hold: source pixels less visible than this % are left out (0: off)
    hold_black: int = 0       # source / old-style hold: source pixels with every channel below this level are left out (0: off)
    src_seen: object | None = None   # (n, 1, h, w) uint8, up to SEEN_REF_W: how much the hold counts each source pixel (source_seen)
    src_luma: tuple | None = None   # copy mode: (first frame, (n, 1, H, W) float16 source lightness) of the batch running
    marks: object | None = None   # each frame's reference after the lead-in (hold.reference: curves' marks, grey's means)
    check: Callable[[], None] | None = None  # called before every step; may raise to stop
    cycle: int = 1            # which cycle is running (1-based; 0 in the lead-in)
    frame0: int = 0           # sequence position of the batch's first frame
    finishing: int | None = None   # while the finish runs: the cycle it saves (grain differs at each save)
    src_ref: object | None = None   # hold_method "source": (n, 3, h, w) source frames, stored values, area-scaled
    ref_cache: dict = field(default_factory=dict)   # _batch_ref: the running batch's references on the device
    batch_names: list | None = None   # the batch's file names, set only while a cycle runs on it
    turn: int = 0             # degrees the frames are turned by rotate steps in the running part
    undo: list = field(default_factory=list)   # rotate / mirror steps run in this part, to undo at its end
    recolour: list = field(default_factory=list)   # colour conversions to convert back at the part's end (recolour.py)
    recolour_in: tuple | None = None   # (frames before the first, turns then): the hold after converting back
    ne: object | None = None  # nesteps.StepEngines: steps moved to the Neural Engine where as fast or faster
    hold_at: int | None = None   # while a preset cycle runs: the pass's cycle, for the hold's ramp (run_preset)


def _swap(s: Size | None) -> Size | None:
    return Size(s.height, s.width) if s is not None else None


ORIENT_OPS = ("rotate", "mirror")


FREE_RESAMPLE = ("bicubic", "bilinear", "nearest")


def free_angle(step: dict) -> bool:
    """A turn by an angle that isn't a quarter turn (or one that ramps)."""
    return step.get("op") == "rotate" and ("ramp" in step or float(step["angle"]) % 90 != 0)


def free_box(w: int, h: int, deg: float) -> tuple[int, int]:
    """The size a w x h frame needs turned by deg, nothing cut off."""
    r = math.radians(deg)
    c, s = abs(math.cos(r)), abs(math.sin(r))
    return max(1, math.ceil(w * c + h * s - 1e-6)), max(1, math.ceil(w * s + h * c - 1e-6))


def _free_turn(x: torch.Tensor, deg: float, w: int, h: int, mode: str) -> torch.Tensor:
    """x turned counter-clockwise by deg about its centre onto a w x h frame
    centred on it; outside the picture its edge colour carries on."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    hi, wi = x.shape[-2:]
    yo = torch.arange(h, dtype=torch.float32, device=x.device) + 0.5 - h / 2
    xo = torch.arange(w, dtype=torch.float32, device=x.device) + 0.5 - w / 2
    yo, xo = yo[:, None], xo[None, :]
    grid = torch.stack(((xo * c - yo * s) * (2 / wi), (xo * s + yo * c) * (2 / hi)), -1)
    if mode == "bicubic" and x.device.type == "mps":   # the Mac's GPU has no bicubic grid_sample
        return _bicubic_at(x, grid)
    grid = grid.expand(x.shape[0], h, w, 2).to(x.dtype)
    return F.grid_sample(x, grid, mode=mode, padding_mode="border", align_corners=False)


def _bicubic_at(x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """grid_sample(x, grid, "bicubic", padding_mode="border", align_corners=False)
    for one (h, w, 2) grid shared by the batch, by gathering the 16 pixels
    around each point (the same weights as PyTorch's, A = -0.75); for GPUs
    whose grid_sample has no bicubic."""
    n, c, hi, wi = x.shape
    h, w = grid.shape[:2]
    px = ((grid[..., 0] + 1) * wi - 1) / 2   # input pixel coordinates (centres at whole numbers)
    py = ((grid[..., 1] + 1) * hi - 1) / 2
    x0, y0 = px.floor(), py.floor()
    tx, ty = px - x0, py - y0

    def cubic(t):   # the 4 weights for offsets -1, 0, 1, 2 at fraction t
        a = -0.75
        w0 = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a
        w1 = ((a + 2) * t - (a + 3)) * t * t + 1
        u = 1 - t
        w2 = ((a + 2) * u - (a + 3)) * u * u + 1
        return (w0, w1, w2, 1 - w0 - w1 - w2)

    wx, wy = cubic(tx), cubic(ty)
    flat = x.reshape(n, c, hi * wi)
    out = torch.zeros(n, c, h * w, device=x.device, dtype=x.dtype)
    for j in range(4):
        row = (y0 + (j - 1)).clamp(0, hi - 1).long() * wi
        for i in range(4):
            idx = (row + (x0 + (i - 1)).clamp(0, wi - 1).long()).reshape(-1)
            out.add_(flat[:, :, idx] * (wx[i] * wy[j]).reshape(1, 1, -1).to(x.dtype))
    return out.reshape(n, c, h, w)


def _orient(x: torch.Tensor, step: dict, back: bool = False) -> torch.Tensor:
    """A turn or mirror (lossless), or with back=True its undoing. A turn by
    any other angle (free_angle) resamples onto a frame big enough for all of
    the picture (free_box); turned back, it's cut to the size it was, in
    proportion to what the steps between did to the size (the step as
    ctx.undo holds it: "_from", "_to", the sizes before and after)."""
    if step["op"] == "rotate" and free_angle(step):
        deg, mode = float(step["angle"]), step.get("resample", "bicubic")
        if not back:
            return _free_turn(x, deg, *free_box(x.shape[-1], x.shape[-2], deg), mode)
        (w0, h0), (w1, h1) = step["_from"], step["_to"]
        hc, wc = x.shape[-2:]
        return _free_turn(x, -deg, max(1, round(w0 * wc / w1)), max(1, round(h0 * hc / h1)), mode)
    if step["op"] == "mirror":
        return torch.flip(x, dims=(-1,) if step.get("axis", "x") == "x" else (-2,)).contiguous()
    k = (int(step["angle"]) % 360) // 90
    return torch.rot90(x, -k if back else k, dims=(-2, -1)).contiguous()


def orient_net(steps: list[dict]) -> bool:
    """Whether the turns and mirrors in `steps` leave the frames other than
    upright (so the part undoes them at its end)."""
    if any(free_angle(st) for st in steps):
        return True
    probe = torch.arange(6).view(1, 1, 2, 3)
    t = probe
    for st in steps:
        if st.get("op") in ORIENT_OPS:
            t = _orient(t, st)
    return t.shape != probe.shape or not torch.equal(t, probe)


def part_reverts(steps: list[dict]) -> list[str]:
    """What a part (lead-in, cycle, finish) does by itself at its end, in
    the order it's done: its colour conversions converted back (last first;
    not those kept with "undo": false), then its turns and mirrors undone
    (last first) when they leave the frames other than upright."""
    from .recolour import describe
    out = ["colour back from " + describe(st) for st in reversed(steps)
           if st.get("op") == "colour" and st.get("undo", True)]
    orients = [st for st in steps if st.get("op") in ORIENT_OPS]
    if orient_net(orients):
        for st in reversed(orients):
            if st["op"] == "mirror":
                out.append("mirror undone")
            else:
                a = st.get("angle")
                out.append(f"turn {a:g}° undone" if isinstance(a, (int, float)) else "turn undone")
    return out


def revert_label(steps: list[dict]) -> str | None:
    """The contact sheets' heading for the column after a part's last step."""
    r = part_reverts(steps)
    return ("back (automatic): " + ", ".join(r)) if r else None


def _target(step: dict, src: Size, cur: Size, loop: Size | None = None) -> Size | None:
    w = step.get("width")
    if w is None:
        return None
    if w == "source":
        t = src
    elif w == "loop":
        if loop is None:
            raise RecipeError("'loop' width used before the loop size is known")
        t = loop
    else:
        t = size_for(int(w), src)
    return one_way(step, t, cur)


def one_way(step: dict, t: Size | None, cur: Size) -> Size | None:
    """A drop along one axis only (drop_lines "columns" or "rows"): the
    target's width (or height), the other side as it is."""
    lines = step.get("drop_lines", "both") if step.get("op") == "resize" else "both"
    if t is None or lines == "both":
        return t
    return Size(t.width, cur.height) if lines == "columns" else Size(cur.width, t.height)


def ramp_cycle(ctx: StepContext):
    """The cycle ramps are read at: the running cycle, or in the finish the
    cycle it saves (0 in the lead-in)."""
    return ctx.cycle if ctx.finishing is None else ctx.finishing


def hold_strength_now(ctx: StepContext) -> float:
    if not ctx.hold_ramp:
        return ctx.hold_strength
    from .ramp import at
    return at(ctx.hold_strength, ctx.hold_ramp["to"], ctx.hold_ramp["cycles"],
              ctx.hold_at if ctx.hold_at is not None else ramp_cycle(ctx))


def soft_clip(y: torch.Tensor, levels: int, transfer: Transfer | None = None) -> torch.Tensor:
    """y with what goes past black and white rolled off instead of cut flat:
    within `levels` (8-bit, stored values) of either end, values bend
    smoothly (tanh) toward it, so a resize's overshoot keeps its shape as a
    gentle shoulder rather than a flat plateau. What bends also gives up a
    little of the range, and over a loop (rounded each time) black and white
    settle inside it: 1 and 254 with 4 levels, 4 and 251 with 8, 9-10 and
    246 with 16. Everything farther from the ends than `levels` is
    untouched. With `transfer`, y is in linear light
    and the knees are where those stored levels fall in it."""
    k = levels / 255.0
    if transfer is None:
        lo, hi = k, 1.0 - k
    else:
        ends = transfer.decode(torch.tensor([k, 1.0 - k], dtype=torch.float32)).tolist()
        lo, hi = ends[0], ends[1]
    top, bot = 1.0 - hi, lo
    y = torch.where(y > hi, hi + top * torch.tanh((y - hi) / top), y)
    return torch.where(y < lo, lo - bot * torch.tanh((lo - y) / bot), y)


def _kernel(x: torch.Tensor, target: Size, method: str, ctx: StepContext, **kw) -> torch.Tensor:
    if (x.shape[-1], x.shape[-2]) == (target.width, target.height):
        return x
    if method == "perceptual":
        from .contentaware import perceptual
        area = lambda t, w_, h_: ctx.resizer.resize(t, w_, h_, "area")
        if ctx.light == "linear":
            y = perceptual(ctx.transfer.decode(x), target.width, target.height, area, int(kw.get("patch", 2)))
            return ctx.transfer.encode(y.clamp(0, 1))
        return perceptual(x, target.width, target.height, area, int(kw.get("patch", 2))).clamp(0, 1)
    if method == "dpid":
        from .dpid import dpid
        lam = float(kw.get("lam", 1.0))
        if ctx.light == "linear":
            y = dpid(ctx.transfer.decode(x), target.width, target.height, lam)
            return ctx.transfer.encode(y.clamp(0, 1))
        return dpid(x, target.width, target.height, lam).clamp(0, 1)
    if method in ("drop", "gaps"):   # copies pixels: the same in either light (a gap's level is a stored value)
        kw.pop("_whole8", None)
        return ctx.resizer.resize(x, target.width, target.height, method, **kw)
    ring = float(kw.pop("antiring", 0) or 0)
    if ctx.light == "linear":
        whole8 = kw.pop("_whole8", False)
        lin = ctx.transfer.decode8(x) if whole8 else ctx.transfer.decode(x)
        y = ctx.resizer.resize(lin, target.width, target.height, method, **kw)
        y = ctx.transfer.encode(soft_clip(y, ctx.soft_clip, ctx.transfer) if ctx.soft_clip else y.clamp_(0, 1))
    else:
        kw.pop("_whole8", None)
        y = ctx.resizer.resize(x, target.width, target.height, method, **kw)
        y = soft_clip(y, ctx.soft_clip) if ctx.soft_clip else y.clamp_(0, 1)
    if ring > 0:   # the input's own range around each pixel: the same in either light
        from .kernels import antiring
        y = antiring(y, x, ring)
    return y


# A batch is sized for the frames themselves (a few float copies at the
# biggest size a cycle reaches). xBR and DPID build many more temporary copies
# than that, so they (and plain resizes, to be safe) go through the batch in
# pieces small enough for their working memory, and pieces get smaller if the
# GPU still runs out of memory. Results are the same either way: every frame
# is processed on its own.
PIECE_BUDGET = 2 * 1024 ** 3                    # bytes of working memory per piece
WORK_COPIES = {"xbr": 14, "dpid": 32, "chroma": 8, "enhance": 14, "resize": 6, "perceptual": 10,
               "edi_mmpx": 40, "edi_dcci": 40, "edi_nedi": 90, "edi_icbi": 60, "edi_eedi2": 8, "edi_nnedi3": 8,
               "edi_scale2x": 12, "edi_scale3x": 12, "edi_2xsai": 30, "edi_super2xsai": 30, "edi_supereagle": 30,
               "edi_hqx": 6, "edi_superxbr": 60, "edi_scalefx": 120,
               "edi_vt-fast": 6, "edi_vt-best": 6, "edi_metalfx": 6}   # Apple's: 8-bit copies, a frame at a time


def _in_pieces(fn, x: torch.Tensor, work_px: int, kind: str) -> torch.Tensor:
    n = x.shape[0]
    per = max(1, min(n, int(PIECE_BUDGET // (max(1, work_px) * 3 * 4 * WORK_COPIES[kind]))))
    if per >= n:
        try:
            return fn(x)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or n == 1:
                raise
            _free_gpu(x.device)
            per = max(1, n // 2)
    outs, i = [], 0
    while i < n:
        try:
            outs.append(fn(x[i:i + per]))
            i += per
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or per == 1:
                raise
            _free_gpu(x.device)
            per = max(1, per // 2)
    return torch.cat(outs, 0)


EDI_MARGIN = 48   # rows of real picture above and below a strip: more than any edge / pixel-art method reaches
NO_STRIPS = {"edi_eedi2",   # it also runs a pass down whole columns: always whole frames
             "edi_vt-fast", "edi_vt-best", "edi_metalfx"}   # Apple's look at the whole frame, one size per helper


def _edi_pieces(fn, x: torch.Tensor, sc: int, kind: str) -> torch.Tensor:
    """An edge / pixel-art upscale in pieces of frames, or, when a single frame
    wouldn't fit the budget (a big x8 in the lead-in, say: DCCI needs about
    15 copies of its output), frame by frame in full-width strips of rows,
    each with EDI_MARGIN real rows above and below that are cut away after.
    The others only look a few pixels around, so the strips give exactly the
    same picture (tested for every method); EEDI2 also works down
    whole columns, so it always gets whole frames."""
    n, c, h, w = x.shape
    per_frame = h * w * sc * sc * 3 * 4 * WORK_COPIES[kind]
    if per_frame <= PIECE_BUDGET or h <= 2 * EDI_MARGIN or kind in NO_STRIPS:
        return _in_pieces(fn, x, h * w * sc * sc, kind)
    rows = max(16, int(PIECE_BUDGET // (w * sc * sc * 3 * 4 * WORK_COPIES[kind])) - 2 * EDI_MARGIN)
    out = None
    for i in range(n):
        y0 = 0
        while y0 < h:
            r = min(rows, h - y0)
            a, b = max(0, y0 - EDI_MARGIN), min(h, y0 + r + EDI_MARGIN)
            try:
                y = fn(x[i:i + 1, :, a:b])
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or rows <= 16:
                    raise
                _free_gpu(x.device)
                rows = max(16, rows // 2)
                continue
            if out is None:
                out = torch.empty(n, y.shape[1], h * sc, w * sc, dtype=y.dtype, device=y.device)
            out[i:i + 1, :, y0 * sc:(y0 + r) * sc] = y[..., (y0 - a) * sc:(y0 - a + r) * sc, :]
            y0 += r
    return out


def _free_gpu(device):
    try:
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def makes_alpha(step: dict) -> bool:
    """A step that gives frames see-through parts: gaps with see-through
    gaps, a cut that leaves see-through holes."""
    from .kernels import see_through
    from .recipe import gaps_form, preset_recipe
    if step.get("op") == "preset":
        return preset_recipe(step).makes_alpha()
    step = gaps_form(step)
    return ((step.get("op") == "resize" and step.get("method") == "gaps")
            or (step.get("op") == "slice" and step.get("fill") == "holes")) and see_through(step) > 0


def apply_step(x: torch.Tensor, step: dict, ctx: StepContext) -> torch.Tensor:
    """One step. Frames with an alpha channel (N, 4, H, W): the step works on
    the colour only, as always, and the alpha follows (follow_alpha)."""
    if step.get("op") == "gaps":   # gaps & holes: run as it ran before it was a step of its own (recipe.gaps_form)
        from .recipe import gaps_form
        step = gaps_form(step)
    if x.shape[1] != 4 and not makes_alpha(step):
        return _apply_colour(x, step, ctx)
    rgb, a = (x[:, :3].contiguous(), x[:, 3:].contiguous()) if x.shape[1] == 4 else (x, None)
    del x
    h, w = rgb.shape[-2:]
    if a is not None and (step.get("op") not in ORIENT_OPS or free_angle(step)):
        rgb = fill_hidden(rgb, a)
    y = _apply_colour(rgb, step, ctx)
    del rgb
    return torch.cat([y, follow_alpha(a, h, w, y, step, ctx)], 1)


ALPHA_COPIES = ("nearest", "drop", "gaps", "area")   # resizes whose own way suits the alpha exactly


def follow_alpha(a: torch.Tensor | None, h_in: int, w_in: int, y: torch.Tensor, step: dict, ctx) -> torch.Tensor:
    """The alpha after a step that made colour y from frames h_in x w_in
    (a: (N, 1, h_in, w_in), or None: opaque). Turns and mirrors turn it the
    same way; a step that keeps the size keeps it; one that changes the size
    scales it: hard-pixel resizes (nearest, drop, gaps, area) their own way,
    so a pixel's alpha stays with it, everything else (smooth filters, AI
    models, edge upscalers) area-averaged when shrinking, bicubic when
    enlarging. Transparent gaps multiply their gaps in."""
    op = step.get("op")
    n, (h, w) = y.shape[0], y.shape[-2:]
    if a is None:
        a = torch.ones(n, 1, h_in, w_in, device=y.device, dtype=y.dtype)
    if op in ORIENT_OPS:
        a = _orient(a, step)
    elif op == "slice":   # cut and stretched with the picture (holes: left where they are)
        if step.get("fill", "stretch") != "holes":
            a = ctx.resizer.cut_stretch(a, step)
    elif (h, w) != (h_in, w_in):
        m = step.get("method") if op == "resize" else None
        if m in ALPHA_COPIES:
            kw = {k: step[k] for k in ("keep", "band") if m == "drop" and k in step}
            a = ctx.resizer.resize(a, w, h, "drop" if m == "gaps" else m, **kw)
        else:
            a = ctx.resizer.resize(a, w, h, "area" if w * h < w_in * h_in else "bicubic")
    if makes_alpha(step):
        from .kernels import gap_alpha, slice_alpha
        a = a * (slice_alpha(step, h, w) if op == "slice" else gap_alpha(step, h_in, w_in, h, w)).to(a)
    return a.clamp_(0, 1).mul_(255).round_().div_(255)   # whole levels, as the colour


def fill_hidden(rgb: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """The colour under fully see-through pixels (alpha 0) filled in from the
    visible colour around it, so a step that blends (a shrink, an AI model,
    the landing) mixes picture into the edges, not the black a matte leaves
    there. Push-pull: the colour weighted by its alpha, halved down to one
    pixel, then each level laid over the one below it. Visible pixels, even
    barely visible ones, keep their colour exactly; where nothing is visible
    at all, nothing changes."""
    hidden = a <= 0.5 / 255
    if not bool(hidden.any()) or bool(hidden.all()):
        return rgb
    c, w = [rgb * a], [a]
    while c[-1].shape[-1] > 1 or c[-1].shape[-2] > 1:
        c.append(F.avg_pool2d(c[-1], 2, ceil_mode=True, count_include_pad=False))
        w.append(F.avg_pool2d(w[-1], 2, ceil_mode=True, count_include_pad=False))
    col = c[-1] / w[-1].clamp_min(1e-12)
    for ck, wk in zip(reversed(c[:-1]), reversed(w[:-1])):
        up = F.interpolate(col, size=ck.shape[-2:], mode="bilinear", align_corners=False)
        col = ck + up * (1 - wk)   # this level's colour over the coarser guess, where it's see-through
    return torch.where(hidden, col.clamp_(0, 1).mul_(255).round_().div_(255), rgb)


def _split(x: torch.Tensor):
    """(colour, alpha or None) of frames x."""
    return (x[:, :3], x[:, 3:]) if x.shape[1] == 4 else (x, None)


def _apply_colour(x: torch.Tensor, step: dict, ctx: StepContext) -> torch.Tensor:
    op = step["op"]
    if op in ORIENT_OPS:   # lossless; sizes after a quarter turn are for the turned frame
        if free_angle(step):   # resampled: undone at the part's end with the sizes it went between
            h, w = x.shape[-2:]
            ctx.undo.append({**step, "_from": (w, h), "_to": free_box(w, h, float(step["angle"]))})
            return quantize(_orient(x, step), ctx.rounding, ctx.transfer)
        if op == "rotate":
            ctx.turn = (ctx.turn + int(step["angle"])) % 360
        ctx.undo.append(step)
        return _orient(x, step)
    if op == "colour":   # the hold leaves it (and the steps on the converted picture) alone; see _uncolour
        from .recolour import apply as recolour
        if step.get("undo", True):
            if not ctx.recolour:
                ctx.recolour_in = (x, list(ctx.undo))
            ctx.recolour.append(step)
        return quantize(recolour(x, step), ctx.rounding, ctx.transfer)
    # the old-style colour hold (see hold_colour and _held_step): every step in a cycle
    from .recipe import unheld
    every = ctx.hold_method == "source" and ctx.src_ref is not None   # lead-in and finish too
    old = ctx.hold_method in ("classic", "source") and ctx.cycle >= 1  # without a reference (timing runs): as classic
    x_in = x if (every or old) and not unheld(step) and not ctx.recolour else None
    # on the Neural Engine where a pass timed it as fast or faster (nesteps.py), else as written
    ne = ctx.ne.pick(x, step, ctx) if ctx.ne is not None else None
    x = ne(x) if ne is not None else run_op(x, step, ctx)
    if x_in is not None:
        # steps that work on the stored values drift there; resizes in the light they blend in
        stored = op in ("edi", "xbr", "compress", "chroma", "enhance") or (op == "video" and step["mode"] == "fields")
        mask = None
        if op == "resize" and step.get("method") == "gaps":   # hold the pixels, not the gaps
            from .kernels import gap_shown
            mask = gap_shown(step, x_in.shape[-2], x_in.shape[-1], x.shape[-2], x.shape[-1]).to(x)[None, None]
        return _held_step(x, x_in, ctx, stored, mask)
    return quantize(x, ctx.rounding, ctx.transfer)


def run_op(x: torch.Tensor, step: dict, ctx: StepContext) -> torch.Tensor:
    """What a step does to the frames, before its rounding (and hold)."""
    cur = Size(x.shape[-1], x.shape[-2])
    op = step["op"]
    # turned a quarter: "source", "loop" and widths are the turned frame's
    src, loop = (ctx.src, ctx.loop) if ctx.turn % 180 == 0 else (_swap(ctx.src), _swap(ctx.loop))
    if op == "resize":
        if step["method"] == "dpid":
            kw = {"lam": step.get("lambda", 1.0)}
        elif step["method"] == "perceptual":
            kw = {k: step[k] for k in ("patch",) if k in step}
        else:
            kw = {k: step[k] for k in ("antialias", "fixed_point", "phase_bits", "coef_bits", "sigma", "blur", "antiring",
                                       "keep", "gap", "gap_level", "gap_lines", "band", "gap_at") if k in step}
            # a step's input is always whole 8-bit values when rounding in sRGB
            kw["_whole8"] = ctx.rounding == "srgb"
        t = _target(step, src, cur, loop)
        if t is None and step["method"] == "gaps":   # no size given: gaps at the frame's own size, every `cell` pixels
            from .kernels import grid_gaps
            return grid_gaps(x, int(step.get("cell", 3)), int(step.get("gap", 1)), step.get("gap_level", 0),
                             step.get("gap_lines", "grid"), step.get("gap_at", "end"))
        kind = step["method"] if step["method"] in WORK_COPIES else "resize"
        g = step.get("gradual")
        sizes = gradual_sizes(cur, t, g["by"], g["amount"]) if g else [t]
        each = not g or g.get("round", True)   # round to 8 bits after every in-between resize
        for k, sz in enumerate(sizes):
            kk = kw if k == 0 or each else {**kw, "_whole8": False}
            big = max(cur.width * cur.height, sz.width * sz.height)
            x = _in_pieces(lambda p, sz=sz, kk=kk: _kernel(p, sz, step["method"], ctx, **kk), x, big, kind)
            cur = sz
            if each and k < len(sizes) - 1:
                x = quantize(x, ctx.rounding, ctx.transfer)
    elif op == "model":
        if ctx.models is None:
            raise RecipeError("model step used but no models are available")
        model = ctx.models.get(step["model"], x.device, ctx.precision, **({"dn": step["dn"]} if "dn" in step else {}))
        x = model(x).clamp_(0, 1)   # in place: finish frames can be huge
        t = _target(step, src, cur, loop)
        if t is not None:
            x = _kernel(x, t, "area", ctx)
    elif op == "xbr":
        from .pixelart import xbr
        sc = int(step["scale"])
        x = _in_pieces(lambda p: xbr(p, sc).clamp(0, 1), x, cur.width * cur.height * sc * sc, "xbr")
        t = _target(step, src, cur, loop)
        if t is not None:
            x = _kernel(x, t, "area", ctx)
    elif op == "edi":
        from .edi import upscale
        sc, meth = int(step["scale"]), step["method"]
        center = step.get("center", True)
        ekw = {"quality": step["quality"]} if meth == "nnedi3" and "quality" in step else {}
        x = _edi_pieces(lambda p: upscale(p, meth, sc, center, check=ctx.check, **ekw).clamp(0, 1), x, sc,
                        "edi_" + meth)
        t = _target(step, src, cur, loop)
        if t is not None:
            x = _kernel(x, t, "area", ctx)
    elif op == "vsr":
        from .models.basicvsr import run_vsr
        from .recipe import VSR_DEFAULT
        net = ctx.models.get_vsr(step.get("model", VSR_DEFAULT), x.device, ctx.precision)
        names = ctx.batch_names if ctx.batch_names is not None and len(ctx.batch_names) == x.shape[0] else None
        x = run_vsr(net, x, names, ctx.frame0, step.get("direction", "both"), int(step.get("memory", 1)),
                    float(step.get("flow", 1.0)), step.get("order", "normal"), ctx.cycle, ctx.check).clamp(0, 1)
        t = _target(step, src, cur, loop)
        if t is not None:
            x = _kernel(x, t, "area", ctx)
    elif op == "irn":
        from .recipe import irn_id
        m = ctx.models.get_irn(irn_id(step), x.device, ctx.precision)
        x = (m.down(x) if step["direction"] == "down" else m.up(x)).clamp(0, 1)
        t = _target(step, src, cur, loop)
        if t is not None:
            x = _kernel(x, t, "area", ctx)
    elif op == "video":
        from .video import fields, squash
        if step["mode"] == "fields":
            x = fields(x, step.get("field", "alternate"), step.get("rebuild", "linear"), ctx.cycle)
        else:
            def rs(t, w, h, method):
                return _kernel(t, Size(w, h), method, ctx)
            x = _in_pieces(lambda p: squash(p, rs, step.get("axis", "x"), float(step["factor"]),
                                            step.get("down", "area"), step.get("up", "bicubic")),
                           x, cur.width * cur.height, "resize")
    elif op == "enhance":
        if step.get("mode") == "grain":
            from .enhance import grain
            x = grain(x, step, ctx.cycle if ctx.finishing is None else f"finish{ctx.finishing}", ctx.frame0)
        else:
            from .enhance import enhance
            x = _in_pieces(lambda p: enhance(p, step), x, cur.width * cur.height, "enhance")
    elif op == "compress":
        from .compress import compress, fax_size, fit_size
        at = step.get("at")
        if step["format"] == "fax":   # scanned onto the fax's raster, printed back as its dots
            at = {"down": "area", "up": "nearest"}
            tw, th = fax_size(cur.width, cur.height, step)
        elif at:   # the way these ran at 352x240 or 176x144: shrink, compress there, enlarge back
            tw, th = fit_size(cur.width, cur.height, at)
        if at:
            x = _in_pieces(lambda p: _kernel(compress(_kernel(p, Size(tw, th), at.get("down", "area"), ctx).clamp(0, 1),
                                                      step, ctx.cycle), cur, at.get("up", "bicubic"), ctx),
                           x, cur.width * cur.height, "resize")
        else:
            x = compress(x, step, ctx.cycle)
    elif op == "slice":
        x = _in_pieces(lambda p: ctx.resizer.cut_stretch(p, step), x, cur.width * cur.height, "resize")
    elif op == "chroma":
        from .chroma import subsample
        x = _in_pieces(lambda p: subsample(p, step.get("mode", "420"), step.get("matrix", "601"), step.get("up", "nearest")),
                       x, cur.width * cur.height, "chroma")
    else:
        raise RecipeError(f"unknown op {op!r}")
    return x


_BAYER = None


def _held_step(y: torch.Tensor, x: torch.Tensor, ctx, stored: bool, mask: torch.Tensor | None = None) -> torch.Tensor:
    """The old-style hold: the step's output y rounded as usual, then held
    against its input x (hold_colour).
    The drift is measured on the rounded output (what the next step gets:
    rounding alone pulls some steps back, and correcting that again would
    overshoot). Many steps drift by less than half a level per pixel (hq2x:
    -0.37 of 255 a pass), which plain rounding would undo every time while
    it piles up; so the correction goes in as whole levels on a share of the
    pixels (ordered dither, shifted each cycle), keeping the block averages.
    Where a step doesn't drift, nothing changes.
    mask (transparent gaps, see hold_colour): only what shows is held; the
    detail hold is left out (the step copies pixels: the only new "detail"
    is the gaps' edges), and the gaps keep their level."""
    q = quantize(y, ctx.rounding, ctx.transfer)
    held = hold_colour(q.clone(), x, ctx, stored=stored, mask=mask)
    if mask is not None:
        held = quantize(torch.where(mask > 0, held, q), ctx.rounding, ctx.transfer)
        return held if ctx.hold_method == "source" and ctx.src_ref is not None else _dithered(y, q, held, ctx)
    if ctx.hold_method == "source" and ctx.src_ref is not None:
        # against a fixed reference the error can't pile up past half a level, so
        # plain rounding is enough; the dither below would add its pattern as
        # fresh fine noise every step, and sharp resizes grow it (a Lanczos loop:
        # the finest detail at 117% of the source's after 40 cycles, rounded 47%)
        held = quantize(held, ctx.rounding, ctx.transfer)
        if ctx.hold_detail and ctx.hold_detail_mode == "copy" and ctx.src_luma is not None:
            held = quantize(copy_detail(held, ctx), ctx.rounding, ctx.transfer)
        elif ctx.hold_detail and ctx.hold_detail_mode != "copy" and ctx.src_detail is not None:
            held = quantize(hold_detail(held, ctx), ctx.rounding, ctx.transfer)
        return held
    return _dithered(y, q, held, ctx)


def _dithered(y: torch.Tensor, q: torch.Tensor, held: torch.Tensor, ctx) -> torch.Tensor:
    """The classic hold's correction (held - q) in whole levels on a share of
    the pixels (ordered dither, shifted each cycle); see _held_step."""
    global _BAYER
    if ctx.rounding != "srgb":   # rounding in linear light: levels aren't even steps of the stored values
        return quantize(held, ctx.rounding, ctx.transfer)
    if _BAYER is None or _BAYER.device != y.device:
        b = torch.tensor([[0, 2], [3, 1]], dtype=torch.float32)
        for _ in range(2):   # 8x8 Bayer matrix
            b = torch.cat([torch.cat([4 * b, 4 * b + 2], 1), torch.cat([4 * b + 3, 4 * b + 1], 1)], 0)
        _BAYER = ((b + 0.5) / 64).to(y.device)
    h, w = y.shape[-2:]
    t = _BAYER.roll(((ctx.cycle * 3) % 8, (ctx.cycle * 5) % 8), (0, 1)).repeat(-(-h // 8), -(-w // 8))[:h, :w]
    corr = (held - q).mul_(255.0).add_(t).floor_()
    return q.mul_(255.0).round_().add_(corr).clamp_(0, 255).div_(255.0)   # exact levels, as quantize gives


def _held(y: torch.Tensor, x: torch.Tensor, ctx) -> torch.Tensor:
    """The cycle's output y through the cycle's colour hold (hold.py):
    curves: its tones pulled toward the frame's as the lead-in left it, by at
    most ctx.colour_hold levels; grey: each channel's average back to the
    lead-in's; grayworld: ffmpeg's grayworld. Each frame against its own
    reference (ctx.marks, by sequence position); without those (timing runs)
    against the cycle's input x."""
    from . import ffilter
    from .hold import balance, grayworld, pull, reference
    q = quantize(y, ctx.rounding, ctx.transfer)
    a = (q.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    n = a.shape[0]
    read = reference(ctx.hold_method)
    if read is None:
        out = ffilter.map_indices(n, lambda k: grayworld(a[k]))
    else:
        if ctx.marks is not None:
            refs = ctx.marks[ctx.frame0:ctx.frame0 + n]
        else:
            xi = (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            refs = [read(f) for f in xi]
        if ctx.hold_method == "grey":
            out = ffilter.map_indices(n, lambda k: balance(a[k], refs[k]))
        else:
            out = ffilter.map_indices(n, lambda k: pull(a[k], refs[k], ctx.colour_hold))
    t = torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).to(y.device, torch.float32) / 255.0
    return quantize(t, ctx.rounding, ctx.transfer)


def run_steps(x: torch.Tensor, steps: list[dict], ctx: StepContext, land: Size | None,
              capture: Callable[[int, torch.Tensor], None] | None = None, land_method: str = "area") -> torch.Tensor:
    """Run steps; then land on `land` (with `land_method`, area by default) if
    the last step didn't end there.
    Frames turned by rotate steps are turned back at the end (before landing)."""
    ctx.turn, ctx.undo, ctx.recolour, ctx.recolour_in = 0, [], [], None
    try:
        for i, step in enumerate(steps):
            if ctx.check is not None:
                ctx.check()
            if "ramp" in step:
                from .ramp import resolve
                step = resolve(step, ramp_cycle(ctx))
            if step.get("op") == "preset":   # a whole preset, alone in its cycle
                x = run_preset(x, step, ctx)
            else:
                x = apply_step(x, step, ctx)
            if capture:
                capture(i, x)
        reverts = bool(ctx.recolour) or orient_net(ctx.undo)
        if ctx.recolour:
            rgb, a = _split(x)
            x = _uncolour(rgb.contiguous(), ctx) if a is None else torch.cat([_uncolour(rgb.contiguous(), ctx), a], 1)
        if orient_net(ctx.undo):
            for st in reversed(ctx.undo):
                x = _orient(x, st, back=True)
            if any(free_angle(st) for st in ctx.undo):   # resampled: whole levels again
                rgb, a = _split(x)
                rgb = quantize(rgb.contiguous(), ctx.rounding, ctx.transfer)
                x = rgb if a is None else torch.cat([rgb, a.clamp(0, 1).mul(255).round().div(255)], 1)
        if capture and reverts:   # the sheets show the frames as the part hands them on
            capture(len(steps), x)
    finally:
        ctx.turn, ctx.undo, ctx.recolour, ctx.recolour_in = 0, [], [], None
    if land is not None and (x.shape[-1], x.shape[-2]) != (land.width, land.height):
        rgb, a = _split(x)
        rgb = rgb.contiguous() if a is None else fill_hidden(rgb.contiguous(), a.contiguous())
        y = quantize(_kernel(rgb, land, land_method, ctx), ctx.rounding, ctx.transfer)
        if a is not None:
            y = torch.cat([y, follow_alpha(a.contiguous(), x.shape[-2], x.shape[-1], y,
                                           {"op": "resize", "method": land_method}, ctx)], 1)
        x = y
        if capture:
            capture(len(steps) + reverts, x)
    return x


def run_preset(x: torch.Tensor, step: dict, ctx: StepContext) -> torch.Tensor:
    """A preset as a cycle: its lead-in (from the frames as they come; its
    "source" is the pass's source), step["cycles"] of its cycles in its
    pattern (its loop size is where its lead-in ends; its cycles numbered from
    1, for their ramps), then its finish and landing. Hands on wherever that
    ends. The colour hold and the other settings for the whole pass are the
    pass's; the hold's ramp stays at the pass's cycle."""
    from .recipe import preset_recipe
    sub = preset_recipe(step)
    keep = (ctx.cycle, ctx.loop, ctx.finishing, ctx.hold_at)
    try:
        if ctx.hold_at is None:
            ctx.hold_at = ramp_cycle(ctx)
        ctx.cycle, ctx.finishing, ctx.loop = 0, None, None
        x = run_steps(x, sub.lead_in, ctx, None)
        ctx.loop = Size(x.shape[-1], x.shape[-2])
        for k in range(1, int(step["cycles"]) + 1):
            ctx.cycle = k
            x = run_cycle(x, sub.cycles[sub.cycle_at(k)], ctx)
        ctx.cycle, ctx.finishing = 0, int(step["cycles"])
        return run_steps(x, sub.finish, ctx, ctx.src if sub.land_on_source else None, land_method=sub.land_method)
    finally:
        ctx.cycle, ctx.loop, ctx.finishing, ctx.hold_at = keep


def is_preset(steps: list[dict]) -> bool:
    return bool(steps) and steps[0].get("op") == "preset"


def _uncolour(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
    """The part's colour conversions undone, last first, before it hands its
    frames on. The steps on the converted picture weren't held (the hold
    would have pulled a negative back toward the source); the hold runs once
    here instead, against the frames before the first conversion: what the
    steps in between did, now in the picture's own colours."""
    from .recolour import apply as recolour
    for st in reversed(ctx.recolour):
        x = recolour(x, st, back=True)
    x_in, turned = ctx.recolour_in
    every = ctx.hold_method == "source" and ctx.src_ref is not None
    old = ctx.hold_method in ("classic", "source") and ctx.cycle >= 1
    if (every or old) and (every or turned == ctx.undo):   # classic: only facing the same way as then
        return _held_step(x, x_in, ctx, True)
    return quantize(x, ctx.rounding, ctx.transfer)


def run_cycle(x: torch.Tensor, steps: list[dict], ctx: StepContext,
              capture: Callable[[int, torch.Tensor], None] | None = None) -> torch.Tensor:
    """A cycle ends wherever its last step ends; the next cycle's first step
    takes it from there (no automatic resize in between). Then the colour
    hold if it is one that runs once per cycle (curves, grey, grayworld: the
    steps inside a cycle work on each other's output untouched; hold.py).
    The old-style hold runs in apply_step, after every step."""
    y = run_steps(x, steps, ctx, None, capture)
    if ctx.hold_method in ("curves", "grey", "grayworld") and ctx.cycle >= 1 and cycle_held(steps) \
            and not is_preset(steps):   # its own cycles were held
        (cy, a), (cx, _) = _split(y), _split(x)
        y = _held(cy, cx, ctx) if a is None else torch.cat([_held(cy.contiguous(), cx.contiguous(), ctx), a], 1)
    return y


def cycle_held(steps: list[dict]) -> bool:
    """Whether the hold runs after this cycle: not when it only turns or
    mirrors, nor when its last colour-changing step is one whose point is the
    colour (GIF, 16-bit colour, fixed palettes, fax: held, they'd get colours
    back they don't have)."""
    from .recipe import preset_recipe, unheld
    if is_preset(steps):
        return any(cycle_held(v) for v in preset_recipe(steps[0]).cycles.values())
    changing = [st for st in steps if st.get("op") not in ("rotate", "mirror")
                and not (st.get("op") == "colour" and st.get("undo", True))]   # converted back at the end
    return bool(changing) and not unheld(changing[-1])


def run_lead_in(x: torch.Tensor, recipe: Recipe, ctx: StepContext) -> torch.Tensor:
    """Runs with cycle 0, like the finish: no colour hold (it runs once, and
    on source-size frames the hold's copies can run out of memory), except
    the source hold, which needs no copy of the input."""
    was, ctx.cycle = ctx.cycle, 0
    try:
        x = run_steps(x, recipe.lead_in, ctx, None)
    finally:
        ctx.cycle = was
    loop = Size(x.shape[-1], x.shape[-2])
    if ctx.loop is not None and ctx.loop != loop:
        raise RecipeError(f"lead-in gave {loop}, expected {ctx.loop}")
    ctx.loop = loop
    return x


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _cycle_throttled(x, steps, ctx, lock, capture, want, cname, batch, on_contact, first=0):
    """One cycle for a batch. With a reserve set (see throttle.py) the batch
    runs in slices with idle gaps between them, so the Mac's own use of the
    GPU gets regular turns. Frames are independent, so results are the same."""
    sl = THROTTLE.slice_size()
    if sl is None or x.shape[0] <= sl:
        t1 = time.time()
        with lock:
            if capture:
                capture(-1, x)
            ctx.frame0, ctx.batch_names = first, [p.name for p in batch]
            try:
                y = run_cycle(x, steps, ctx, capture)
            finally:
                ctx.batch_names = None
            if sl is not None:
                _sync(x.device)
        THROTTLE.pause_after(time.time() - t1)
        return y
    parts = []
    for j in range(0, x.shape[0], sl):
        xs = x[j:j + sl]
        cap = None
        local = [i - j for i in want if j <= i < j + sl] if capture else []
        if local:
            def cap(step_i, t, _w=local, _j=j):
                on_contact(cname, step_i, [batch[_j + i].name for i in _w], to_uint8(t[_w]))
        t1 = time.time()
        with lock:
            if cap:
                cap(-1, xs)
            ctx.frame0, ctx.batch_names = first + j, [p.name for p in batch[j:j + sl]]
            try:
                parts.append(run_cycle(xs, steps, ctx, cap))
            finally:
                ctx.batch_names = None
            _sync(x.device)
        THROTTLE.pause_after(time.time() - t1)
    return torch.cat(parts, 0)


def lead_in_chunked(arrs: list[np.ndarray], recipe: Recipe, ctx: StepContext, chunk: int,
                    device: torch.device, lock=None, first: int = 0) -> torch.Tensor:
    """Lead-in for a big batch, a few full-size frames at a time, so only the
    small loop-size frames of the whole batch are held on the GPU. first:
    the sequence position of arrs[0] (the source hold's reference)."""
    lock = lock if lock is not None else contextlib.nullcontext()
    parts = []
    for i in range(0, len(arrs), chunk):
        xs = torch.from_numpy(np.stack(arrs[i:i + chunk])).to(device).permute(0, 3, 1, 2).float() / 255.0
        t1 = time.time()
        with lock:
            ctx.frame0 = first + i
            parts.append(run_lead_in(xs, recipe, ctx))
            if THROTTLE.fraction:
                _sync(device)
        THROTTLE.pause_after(time.time() - t1)
    return torch.cat(parts, 0)


def finish_chunked(x: torch.Tensor, recipe: Recipe, ctx: StepContext, chunk: int, lock=None,
                   first: int = 0) -> np.ndarray:
    lock = lock if lock is not None else contextlib.nullcontext()
    parts = []
    for i in range(0, x.shape[0], chunk):
        t1 = time.time()
        with lock:
            ctx.frame0 = first + i
            parts.append(to_uint8(run_finish(x[i:i + chunk], recipe, ctx)))
        THROTTLE.pause_after(time.time() - t1)
    return np.concatenate(parts, 0)


def run_finish(x: torch.Tensor, recipe: Recipe, ctx: StepContext) -> torch.Tensor:
    """The finish steps on a copy of the loop frames; then, if the recipe
    lands on the source, an area resize to the source size when needed.
    Runs with cycle 0 (no colour hold but the source hold: the finish runs once per save)."""
    was, ctx.cycle, ctx.finishing = ctx.cycle, 0, ctx.cycle
    try:
        return run_steps(x, recipe.finish, ctx, ctx.src if recipe.land_on_source else None,
                         land_method=recipe.land_method)
    finally:
        ctx.cycle, ctx.finishing = was, None


# ------------------------------------------------------------- output
def to_uint8(x: torch.Tensor) -> np.ndarray:
    """(N,C,H,W) encoded floats -> (N,H,W,C) uint8 (C: 3, or 4 with alpha)."""
    return (x.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


@dataclass
class Progress:
    frames_total: int = 0
    frames_done: int = 0
    batch: int = 0
    batches: int = 0
    cycle: int = 0
    cycles: int = 0
    started: float = field(default_factory=time.time)
    message: str = ""
    frame_cycles: int = 0   # frames x cycles actually processed in this run
    images_saved: int = 0   # saved frames written in this run
    stage_frames: int = 0   # frames done in the current stage (cycle; 0 = lead-in)
    cycle_to: int | None = None   # running a stretch: cycles `cycle` to `cycle_to` (0 = the lead-in)
    in_batch: int = 0       # frame-cycles done in the batch going through the stretch now
    at_cycle: int = 0       # the cycle that batch is in
    base: float = 0.0       # fraction already done when this run started (resume)
    folder: str = ""        # the pass folder, once known
    split: str = ""         # where the last stage's time went (as in the log)
    activity: str = ""      # something slow going on besides frames through steps (activity.py)
    activity_since: float = 0.0
    _mark: tuple | None = field(default=None, repr=False)   # (time, fraction) when frames were first seen done

    def fraction(self) -> float:
        """Done so far: the lead-in counts as one more cycle's worth."""
        if not self.frames_total or not self.cycles:
            return 0.0
        if self.frames_done >= self.frames_total:
            return 1.0
        if self.cycle_to is not None:   # every frame done in a stretch has been through all its cycles
            done = (self.cycle * self.frames_total + self.stage_frames * (self.cycle_to - self.cycle + 1)
                    + self.in_batch)
        else:
            done = self.cycle * self.frames_total + self.stage_frames
        return min(1.0, done / (self.frames_total * (self.cycles + 1)))

    def eta_seconds(self) -> float | None:
        """Time left at the rate frames have been getting done. Timed from
        the first moment some were seen done, not from the start: getting
        going (reading the frames, loading models, picking up a resume point)
        can take a while, mostly after a restart, and counted in it made the
        first estimates many times too long (hours for minutes of work)."""
        f = self.fraction()
        if f <= self.base:
            return None
        now = time.time()
        if self._mark is None:
            self._mark = (now, f)
            return None
        t1, f1 = self._mark
        if f <= f1 or now - t1 < 1.0:
            return None
        return (now - t1) * (1 - f) / (f - f1)


class Checkpoints:
    """Where a pass keeps the frames at its last save point (.work/).

    A pass runs from save point to save point: a batch of frames goes through
    every cycle up to the next save point on the GPU, is saved, and only then
    does the next batch start. Between save points nothing is kept but the
    frames at the last one, which the next stretch starts from:
      source  the source frames (before the first save point; the lead-in
              runs again with them)
      raw     .work/<file>.npy, 8-bit codes as the cycles left them (in
              "linear" rounding linear-light codes), one copy: the next
              stretch writes each batch over its own place in the same file
              (through .work/journal.npy, so a crash can't leave a batch half
              old and half new), or into a new file when its frames end at
              another size
      saved   the saved loop itself, when it holds exactly those frames
              (lossless PNG, nothing in the finish): then nothing is kept
    ckpt.json says which, the stage the frames are at (-1 = the source, k =
    after cycle k), the stretch being run (to) and how many of its frames
    are done (frames before `done` are at stage `to`, the rest still at
    `stage`)."""

    def __init__(self, path: Path, recipe: Recipe, names: list[str], transfer: Transfer):
        self.path = Path(path)
        self.linear = recipe.rounding == "linear"
        self.transfer = transfer
        self.n = len(names)
        self._mm: dict = {}
        ident = {"code": recipe.code(), "frames": names}
        info = self.path / "pass.json"
        try:
            ok = json.loads(info.read_text()) == ident
        except (OSError, json.JSONDecodeError):
            ok = False
        if not ok:  # another recipe or other frames: start over
            self.remove()
            self.path.mkdir(parents=True, exist_ok=True)
            info.write_text(json.dumps(ident))
        self.state = self._load()
        self._recover()

    # ------------------------------------------------------------- state
    def _load(self) -> dict:
        try:
            st = json.loads((self.path / "ckpt.json").read_text())
            if self._usable(st):
                return st
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            pass
        # a pass begun before save-point runs: its newest complete stage file
        best = -1
        for f in self.path.glob("stage_*.json"):
            try:
                k = int(f.stem.split("_")[1])
                if json.loads(f.read_text()).get("complete") and (self.path / f"stage_{k:04d}.npy").exists():
                    best = max(best, k)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        if best >= 0:
            return {"stage": best, "src": {"kind": "raw", "file": f"stage_{best:04d}.npy"}, "to": None, "done": 0}
        return {"stage": -1, "src": {"kind": "source"}, "to": None, "done": 0}

    def _usable(self, st: dict) -> bool:
        for side in ("src", "dst"):
            d = st.get(side)
            if d and d["kind"] == "raw" and not (self.path / d["file"]).exists():
                return False
        return True

    def _save(self) -> None:
        tmp = self.path / ".ckpt.json.tmp"
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.path / "ckpt.json")

    def _recover(self) -> None:
        """A batch journaled but not yet counted when the pass stopped: put it in place."""
        jj = self.path / "journal.json"
        try:
            j = json.loads(jj.read_text())
        except (OSError, json.JSONDecodeError):
            j = None
        st = self.state
        if j and st.get("to") == j["to"] and st.get("done") == j["i"] and (self.path / "journal.npy").exists():
            arr = np.load(self.path / "journal.npy")
            self._put(st["dst"]["file"], j["i"], arr)
            st["done"] = j["i"] + arr.shape[0]
            self._save()
        for f in (jj, self.path / "journal.npy"):
            try:
                f.unlink()
            except FileNotFoundError:
                pass

    # ------------------------------------------------------------- frames
    def stage_u8(self, x: torch.Tensor) -> np.ndarray:
        """The 8-bit codes kept for frames x (exact: they're rounded to 8 bits already)."""
        if not self.linear:
            return to_uint8(x)
        return to_uint8(torch.cat([self.transfer.decode(x[:, :3]), x[:, 3:]], 1))   # the alpha as it is

    def to_tensor(self, u8: np.ndarray, device) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(u8)).to(device).permute(0, 3, 1, 2).float() / 255.0
        return torch.cat([self.transfer.encode(x[:, :3]), x[:, 3:]], 1) if self.linear else x

    def _file(self, name: str, shape=None):
        if name not in self._mm:
            p = self.path / name
            if shape is not None and not p.exists():
                self._mm[name] = np.lib.format.open_memmap(p, mode="w+", dtype=np.uint8, shape=shape)
            else:
                self._mm[name] = np.load(p, mmap_mode="r+")
        return self._mm[name]

    def _put(self, name: str, i: int, u8: np.ndarray) -> None:
        mm = self._file(name)
        if mm.shape[1:] != u8.shape[1:]:
            raise RecipeError(f"frames changed size between save points: {mm.shape[1:]} vs {u8.shape[1:]}")
        mm[i:i + u8.shape[0]] = u8
        mm.flush()

    def read_raw(self, i: int, j: int) -> np.ndarray:
        return np.array(self._file(self.state["src"]["file"])[i:j])

    # ------------------------------------------------------------- stretches
    def begin(self, to: int, kind: str, shape: tuple | None) -> None:
        """Start the stretch up to stage `to`, its frames kept as `kind` (raw / saved)."""
        st = self.state
        if kind == "raw":
            src = st["src"]
            same = src["kind"] == "raw" and tuple(self._file(src["file"]).shape) == tuple(shape)
            name = src["file"] if same else f"stage_{to:04d}.npy"
            if not same:
                p = self.path / name
                self._mm.pop(name, None)
                if p.exists():
                    p.unlink()
                self._file(name, shape)
            st["dst"] = {"kind": "raw", "file": name, "inplace": same}
        else:
            st["dst"] = {"kind": "saved"}
        st["to"], st["done"] = to, 0
        self._save()

    def commit(self, i: int, u8: np.ndarray | None) -> None:
        """Frames i..i+len are at stage `to` now (their saves are on disk)."""
        st = self.state
        d = st["dst"]
        if d["kind"] == "raw":
            if d.get("inplace"):
                tmp = self.path / ".journal.npy.tmp"
                with open(tmp, "wb") as f:
                    np.lib.format.write_array(f, u8, allow_pickle=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path / "journal.npy")
                (self.path / "journal.json").write_text(json.dumps({"i": i, "to": st["to"]}))
            self._put(d["file"], i, u8)
        st["done"] = i + (u8.shape[0] if u8 is not None else 0)
        self._save()
        if d["kind"] == "raw" and d.get("inplace"):
            for f in ("journal.json", "journal.npy"):
                try:
                    (self.path / f).unlink()
                except FileNotFoundError:
                    pass

    def advance(self, done: int) -> None:
        """For kept-as-saved stretches: frames before `done` are at stage `to`."""
        self.state["done"] = done
        self._save()

    def end(self) -> None:
        """The stretch is done: its frames are where the next one starts."""
        st = self.state
        old, new = st["src"], st["dst"]
        st["stage"], st["src"], st["to"], st["done"] = st["to"], {k: v for k, v in new.items() if k != "inplace"}, None, 0
        st.pop("dst", None)
        self._save()
        if old["kind"] == "raw" and not (new["kind"] == "raw" and new["file"] == old["file"]):
            self._mm.pop(old["file"], None)
            try:
                (self.path / old["file"]).unlink()
            except FileNotFoundError:
                pass
        for f in self.path.glob("stage_*.json"):   # left by a pass begun before save-point runs
            f.unlink()

    def set_loop(self, loop: Size) -> None:
        (self.path / "loop.json").write_text(json.dumps([loop.width, loop.height]))

    def get_loop(self) -> Size | None:
        try:
            w, h = json.loads((self.path / "loop.json").read_text())
            return Size(w, h)
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            return None

    def close(self) -> None:
        for mm in self._mm.values():
            try:
                mm.flush()
            except Exception:  # noqa: BLE001
                pass
        self._mm.clear()

    def remove(self) -> None:
        self._mm.clear()
        import shutil
        shutil.rmtree(self.path, ignore_errors=True)


class Controls:
    """Pause / stop from another thread (the GUI)."""

    def __init__(self):
        self._run = threading.Event()
        self._run.set()
        self.stop_requested = False
        self.stop_after_save = False     # stop once the next save point is written (the queue's "Stop after next save")
        self.stopped_at_save = None      # the saved loop's folder name, when it stopped that way
        self.stop_at_cycle = None        # stop once the save at this cycle is written (a chain's handoff)

    def pause(self):
        self._run.clear()

    def resume(self):
        self._run.set()

    def stop(self):
        self.stop_requested = True
        self._run.set()

    @property
    def paused(self) -> bool:
        return not self._run.is_set()

    def checkpoint(self):
        self._run.wait()
        if self.stop_requested:
            raise StopRequested()


def _fmt_split(tm: dict, total: float) -> str:
    """Where a stage's time went, e.g. 'steps 71% read 4% write 20% ...'."""
    if total <= 0:
        return ""
    parts = [f"{k} {v / total * 100:.0f}%" for k, v in tm.items() if v / total >= 0.005]
    other = total - sum(tm.values())
    if other / total >= 0.005:
        parts.append(f"other {other / total * 100:.0f}%")
    return "time: " + " ".join(parts)


def _fmt_eta(s: float) -> str:
    s = int(round(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else (f"{m}m {sec:02d}s" if m else f"{sec}s")


from .stop import StopRequested  # noqa: E402  (a BaseException: no fallback swallows it)


# ------------------------------------------------------------- the pass
@dataclass
class PassResult:
    folder: Path
    frames: int
    seconds: float
    skipped_frames: int
    stopped: bool = False


def _scale_lookup(models):
    def scale_of(st):
        if st.get("op") in ("xbr", "edi"):
            return int(st["scale"])
        if st.get("op") == "vsr":
            return 4
        info = getattr(models, "catalog", {}).get(st.get("model")) if models is not None else None
        return info.scale if info and info.scale else None
    return scale_of


def step_size(st: dict, cur: Size, src: Size, loop: Size | None, scale_of,
              turned: bool = False) -> tuple[Size, list | None, bool]:
    """(size after the step, raw model/xBR output size or None, scale known?)
    turned: the frames are a quarter turn away from how the source stands."""
    if st.get("op") == "preset":
        end, big, known = preset_end(st, cur, _swap(src) if turned else src, scale_of)
        return end, [big.width, big.height], known
    if turned:
        src, loop = _swap(src), _swap(loop)
    w = st.get("width")
    tgt = src if w == "source" else (loop if w == "loop" else (size_for(int(w), src) if isinstance(w, int) else None))
    tgt = one_way(st, tgt, cur)
    op = st.get("op")
    if op == "irn":
        k = int(st["scale"])
        raw = ([-(-cur.width // k), -(-cur.height // k)] if st.get("direction") == "down"
               else [cur.width * k, cur.height * k])
        return (tgt or Size(*raw)), raw, True
    if op in ("model", "xbr", "edi", "vsr"):
        k = scale_of(st)
        if not k:
            return (tgt or cur), None, False
        raw = [cur.width * k, cur.height * k]
        return (tgt or Size(*raw)), raw, True
    if op in ("chroma", "video", "compress", "mirror", "enhance", "colour", "slice"):
        return cur, None, True
    if op == "rotate":
        if free_angle(st):
            return Size(*free_box(cur.width, cur.height, float(st["angle"]))), None, True
        return (cur if int(st["angle"]) % 180 == 0 else _swap(cur)), None, True
    return (tgt or cur), None, True


_PRESET_ENDS: dict = {}


def preset_end(st: dict, cur: Size, src: Size, scale_of) -> tuple[Size, Size, bool]:
    """Where a preset cycle hands on from `cur` (run_preset), the biggest
    frame inside it, and whether every scale was known. Its cycles are
    followed until their sizes come round again, so a long one is quick."""
    from .recipe import preset_recipe
    key = (json.dumps(st, sort_keys=True, default=str), cur, src)
    if key in _PRESET_ENDS:
        return _PRESET_ENDS[key]
    sub = preset_recipe(st)
    known, big = True, cur

    def follow(steps, c, loop):
        nonlocal known, big
        rows, end = walk_steps(steps, c, src, loop, scale_of)
        for _, _, after, raw, ok, _ in rows:
            known &= ok
            for z in [after] + ([Size(*raw)] if raw else []):
                if z.width * z.height > big.width * big.height:
                    big = z
        return end

    c = follow(sub.lead_in, cur, None)
    loop, n, plen = c, int(st["cycles"]), len(sub.pattern)
    seen, i = {}, 0
    while i < n:
        state = (i % plen, c)
        if state in seen:   # sizes come round again: skip whole repeats
            span = i - seen[state]
            i += (n - i) // span * span
            seen = {}
            if i >= n:
                break
        seen[state] = i
        c = follow(sub.cycles[sub.cycle_at(i + 1)], c, loop)
        i += 1
    c = follow(sub.finish, c, loop)
    if sub.land_on_source:
        c = src
    if len(_PRESET_ENDS) > 512:
        _PRESET_ENDS.clear()
    _PRESET_ENDS[key] = (c, big, known)
    return c, big, known


def walk_steps(steps: list[dict], cur: Size, src: Size, loop: Size | None, scale_of) -> tuple[list, Size]:
    """Follow the size through steps, and which way the frames face.
    Returns ([(step, size before, size after, raw, scale known, turned after)],
    end size): the end is after the automatic turn back (see run_steps)."""
    rows, turned, orients = [], False, []
    for st in steps:
        before = cur
        cur, raw, ok = step_size(st, cur, src, loop, scale_of, turned)
        if st.get("op") == "rotate" and not free_angle(st) and int(st["angle"]) % 180:
            turned = not turned
        if st.get("op") in ORIENT_OPS:
            orients.append((st, before, cur))
        rows.append((st, before, cur, raw, ok, turned))
    return rows, (_unturned(cur, orients) if orient_net(steps) else cur)


def _unturned(cur: Size, orients: list) -> Size:
    """The size after the part's end turns back [(step, size before, after)]."""
    for st, before, after in reversed(orients):
        if free_angle(st):
            cur = Size(max(1, round(before.width * cur.width / after.width)),
                       max(1, round(before.height * cur.height / after.height)))
        elif st.get("op") == "rotate" and int(st["angle"]) % 180:
            cur = _swap(cur)
    return cur


MAX_GROWTH = 16  # a pattern may not make frames bigger than 16x the source's pixels
LEAD_COPIES = 4       # whole frames at the lead-in's biggest size held at once (step output, resize, ...)
LEAD_RAM_SHARE = 0.5  # ... and they must fit in this share of the RAM


def simulate_pattern(recipe: Recipe, src: Size, models=None, rounds: int = 3, cycles: dict | None = None) -> dict:
    """Follow the frame size through the lead-in and a few rounds of the
    pattern. Returns the loop size, where each cycle starts once things have
    settled, the biggest size seen, and whether the sizes settle at all."""
    scale_of = _scale_lookup(models)
    cycles = cycles if cycles is not None else recipe.cycles
    known = True
    cur = src
    biggest = src.width * src.height
    rows, cur = walk_steps(recipe.lead_in, cur, src, None, scale_of)
    for _, _, after, raw, ok, _ in rows:
        known &= ok
        biggest = max(biggest, after.width * after.height, raw[0] * raw[1] if raw else 0)
    loop = cur
    ends, starts = [], {}
    cyc_big = loop.width * loop.height  # biggest size inside the cycles only
    for r in range(rounds):
        for j, k in enumerate(recipe.pattern):
            if r == rounds - 1 and k not in starts:
                starts[k] = cur
            rows, cur = walk_steps(cycles[k] if recipe.runs(k, r * len(recipe.pattern) + j + 1) else [],
                                   cur, src, loop, scale_of)
            for _, _, after, raw, ok, _ in rows:
                known &= ok
                cyc_big = max(cyc_big, after.width * after.height, raw[0] * raw[1] if raw else 0)
        ends.append(cur)
    lead_big = biggest
    biggest = max(biggest, cyc_big)
    stable = (not known) or ends[-1] == ends[-2]
    # the 16x rule is for the loop, where sizes come round again; the lead-in
    # runs once, so it may go bigger (big edge / pixel-art steps run in strips)
    too_big = cyc_big > MAX_GROWTH * src.width * src.height
    return {"loop": loop, "starts": starts, "end": cur, "biggest": biggest, "cycle_biggest": cyc_big,
            "lead_biggest": lead_big, "stable": stable, "known": known, "too_big": too_big}


WORK_MARGIN = 1.1   # free space wanted for .work/, over its estimate


def saves_exact(recipe: Recipe) -> bool:
    """Whether the saved loops can hold the frames exactly, so a pass starts
    each stretch from the last one and keeps nothing else (checked as it runs)."""
    return (recipe.output.get("format") == "png" and recipe.rounding != "linear" and not recipe.finish
            and not recipe.land_on_source)


def work_bytes(recipe: Recipe, src: Size, frames: int, models=None, cycles: dict | None = None,
               exact: bool | None = None) -> int:
    """About how much disk a pass keeps in .work/ while it runs (deleted when
    it's done): the frames at the last save point, uncompressed 8-bit RGB at
    the biggest size they have there, once (twice when the cycles don't all
    end at one size), none when the saved loops hold them exactly; plus the
    source hold's small reference."""
    try:
        if cycles is None:
            cycles, _ = effective_cycles(recipe, src, models)
        sim = simulate_pattern(recipe, src, models, cycles=cycles)
        px = max([sim["loop"].width * sim["loop"].height, sim["end"].width * sim["end"].height]
                 + [z.width * z.height for z in sim["starts"].values()])
    except Exception:  # noqa: BLE001
        px = src.width * src.height
        sim = None
    try:
        sizes = {(z.width, z.height) for z in [sim["loop"], sim["end"], *sim["starts"].values()]}
    except Exception:  # noqa: BLE001
        sizes = {0, 1}
    exact = saves_exact(recipe) if exact is None else exact
    need = 0 if exact else (1 if len(sizes) == 1 else 2) * frames * px * 3
    if recipe.hold_method == "source" and recipe.holds_colour():
        rw = min(SOURCE_REF_W, src.width)
        need += frames * 3 * rw * max(1, round(rw * src.height / src.width)) * 2
    return int(need)


def work_space_problem(need: float, have: float, frames: int) -> str:
    gb = 1024 ** 3
    return (f"not enough disk space for the frames kept between save points: they need about {need / gb:.1f} GB "
            f"while the pass runs (deleted at the end), and the output folder's drive has "
            f"{have / gb:.1f} GB free. They're kept uncompressed, every frame at the loop size, so "
            f"fewer frames per pass (now {frames:,}), a smaller loop size, an output folder on a "
            f"drive with more space, or saving as PNG with nothing in the finish (then the saved loops "
            f"are all that's kept) all help")


def _bytes_in(folder: Path) -> int:
    try:
        return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file())
    except OSError:
        return 0


def effective_cycles(recipe: Recipe, src: Size, models=None) -> tuple[dict, set]:
    """The cycles as they will run. If the sizes wouldn't settle on their own
    (which only happens when no cycle has a fixed-size step), the first cycle
    of the pattern starts with the lead-in steps, added automatically; that
    one fixed point is enough. Otherwise nothing is added. Returns (cycles,
    names of the cycles that got the lead-in)."""
    if simulate_pattern(recipe, src, models)["stable"]:
        return dict(recipe.cycles), set()
    auto = {recipe.pattern[0]}
    cyc = {k: (list(recipe.lead_in) + list(v) if k in auto else v) for k, v in recipe.cycles.items()}
    return cyc, auto


def check_pattern(recipe: Recipe, src: Size, models=None) -> tuple[dict, set]:
    cycles, auto = effective_cycles(recipe, src, models)
    sim = simulate_pattern(recipe, src, models, cycles=cycles)
    if not sim["stable"]:
        raise RecipeError("the frames keep changing size from one round of cycles to the next; "
                          "give a cycle a step with a fixed size, like the loop size")
    if sim["too_big"]:
        raise RecipeError(f"frames would get bigger than {MAX_GROWTH}x the source's pixels inside the loop")
    # the lead-in: one whole frame at its biggest size, a few times over, must fit in memory
    need = sim["lead_biggest"] * 3 * 4 * LEAD_COPIES
    if need > total_ram_bytes() * LEAD_RAM_SHARE:
        side = int((sim["lead_biggest"] / (src.width * src.height)) ** 0.5 * 10) / 10
        raise RecipeError(f"the lead-in makes frames {side}x the source's size on each side, which would need "
                          f"about {need / 1024 ** 3:.0f} GB for one frame; use a smaller scale there, or shrink first")
    return cycles, auto


def describe_plan(recipe: Recipe, src: Size, models=None, cycles: dict | None = None,
                  auto: set | None = None) -> list[str]:
    """What a pass will do, step by step with sizes, for the log: the
    lead-in, each cycle's first run as it actually runs (with an automatic
    lead-in where one was added), the pattern, the finish and the settings."""
    from .contact import step_label
    scale_of = _scale_lookup(models)
    if cycles is None:
        cycles, auto = effective_cycles(recipe, src, models)
    auto = auto or set()

    def walk(steps, cur, loop):
        parts = []
        rows, end = walk_steps(steps, cur, src, loop, scale_of)
        for st, before, after, _, _, turned in rows:
            name = step_label(st).split("->")[0]
            if st.get("op") == "resize":
                name = f"resize {name}"
                if st.get("gradual"):
                    g = st["gradual"]
                    n = len(gradual_sizes(before, after, g["by"], g["amount"]))
                    name += f" in {n} resizes" + ("" if g.get("round", True) else " (rounded once)")
            elif st.get("op") == "model" and scale_of(st):
                name = f"{name} x{scale_of(st)}"
            parts.append(f"{name} -> {after.width}x{after.height}")
        if any(st.get("op") == "colour" and st.get("undo", True) for st in steps):
            parts.append("colours converted back (automatic)")
        if orient_net(steps):
            parts.append(f"turned / mirrored back -> {end.width}x{end.height}")
        return parts, end

    lines = []
    lead, loop = walk(recipe.lead_in, src, None)
    lines.append(f"  lead-in (once): " + (" | ".join(lead) if lead else f"none, the loop runs at {src.width}x{src.height}"))
    cur, seen = loop, set()
    for k in recipe.pattern:
        if k not in cycles:
            continue
        parts, end = walk(cycles[k], cur, loop)
        if k not in seen:
            seen.add(k)
            extra = " (starts with the lead-in again, added automatically so sizes don't keep growing)" if k in auto else ""
            lines.append(f"  cycle {k}{extra}, first run from {cur.width}x{cur.height}: "
                         + (" | ".join(parts) or "no steps, the frames go on as they are"))
        cur = end
    lines.append(f"  pattern {pattern_text(recipe.pattern)}: {recipe.iterations} cycles, saving every {recipe.save_every}")
    fin, fend = walk(recipe.finish, cur, loop)
    if recipe.land_on_source and (fend.width, fend.height) != (src.width, src.height):
        fin.append(f"resize {recipe.land_method} -> {src.width}x{src.height}")
    lines.append(f"  finish (each save): " + (" | ".join(fin) if fin else "nothing"))
    sets = ["8-bit rounding " + ("in linear light" if recipe.rounding == "linear" else "in sRGB"),
            "resizes " + ("in linear light" if recipe.light == "linear" else "on the stored values")]
    if recipe.holds_colour():
        sets.append({"classic": "colour hold: old style (block averages, every step)",
                     "curves": f"colour hold: curves within {recipe.colour_hold} levels of the lead-in, each cycle",
                     "grey": "colour hold: grey balance toward the lead-in, each cycle",
                     "grayworld": "colour hold: ffmpeg grayworld, each cycle",
                     "off": "colour hold off",
                     "source": "colour hold: every step's coarse colour back to its frame's source, scaled"}[recipe.hold_method])
    if recipe.model_ids():
        sets.append("AI " + ("half precision" if recipe.precision == "fp16" else "full precision"))
    lines.append("  settings: " + ", ".join(sets))
    return lines


def finish_warning(recipe: Recipe, src: Size, models=None, cycles: dict | None = None) -> str | None:
    """A warning when the finish makes frames so big that one frame may not
    fit in memory (it runs one frame at a time): it fails only at the first
    save, so this is said when the pass starts."""
    fin = finish_biggest(recipe, src, models, cycles=cycles)
    need = fin[0] * fin[1] * 3 * 4 * LEAD_COPIES
    if need <= total_ram_bytes() * LEAD_RAM_SHARE:
        return None
    side = int((fin[0] * fin[1] / (src.width * src.height)) ** 0.5 * 10) / 10
    return (f"the finish makes frames {fin[0]}x{fin[1]} ({side}x the source's size on each side, about "
            f"{fin[0] * fin[1] * 12 / 1024 ** 3:.1f} GB per frame); it may run out of memory at the first save. "
            f"A resize between its upscalers keeps it smaller")


def finish_biggest(recipe: Recipe, src: Size, models=None, sim: dict | None = None,
                   cycles: dict | None = None) -> tuple[int, int]:
    """The biggest frame (width, height) the finish makes, from wherever a
    save can happen (the end of any cycle). cycles: as run (effective_cycles)."""
    scale_of = _scale_lookup(models)
    if cycles is None:
        cycles, _ = effective_cycles(recipe, src, models)
    sim = sim or simulate_pattern(recipe, src, models, cycles=cycles)
    starts = [sim["end"]]
    for k, cur in sim["starts"].items():   # where each cycle ends: a save can follow any of them
        starts.append(walk_steps(cycles.get(k, []), cur, src, sim["loop"], scale_of)[1])
    best = (0, 0)
    for cur in starts:
        for _, _, after, _, _, _ in walk_steps(recipe.finish, cur, src, sim["loop"], scale_of)[0]:
            if after.width * after.height > best[0] * best[1]:
                best = (after.width, after.height)
    return best


def _sim(steps: list[dict], cur: Size, src: Size, loop: Size | None, biggest: int) -> tuple[Size, int]:
    turned, src0, loop0, orients = False, src, loop, []
    for s in steps:
        if s.get("op") == "mirror":
            continue
        if s.get("op") == "preset":
            cur, big, _ = preset_end(s, cur, src, lambda st: int(st.get("scale", 4)) if st.get("op") in ("xbr", "edi") else 4)
            biggest = max(biggest, big.width * big.height, cur.width * cur.height)
            continue
        if s.get("op") == "rotate" and free_angle(s):
            before, cur = cur, Size(*free_box(cur.width, cur.height, float(s["angle"])))
            orients.append((s, before, cur))
            biggest = max(biggest, cur.width * cur.height)
            continue
        if s.get("op") == "rotate":
            orients.append((s, cur, _swap(cur)))
            if int(s["angle"]) % 180:
                turned, cur = not turned, _swap(cur)
                src, loop = (_swap(src0), _swap(loop0)) if turned else (src0, loop0)
            continue
        w = s.get("width")
        if w == "source":
            tgt = src
        elif w == "loop":
            tgt = loop
        elif isinstance(w, int):
            tgt = size_for(w, src)
        else:
            tgt = None
        tgt = one_way(s, tgt, cur)
        if s.get("op") == "irn" and s.get("direction") == "down":
            cur = tgt or Size(-(-cur.width // int(s["scale"])), -(-cur.height // int(s["scale"])))
        elif s.get("op") in ("model", "xbr", "irn", "edi", "vsr"):
            k = int(s.get("scale", 4))  # models: assume up to x4 before landing
            biggest = max(biggest, cur.width * cur.height * k * k)
            cur = tgt or Size(cur.width * k, cur.height * k)
        elif tgt is not None:
            cur = tgt
        biggest = max(biggest, cur.width * cur.height)
    if any(free_angle(st) for st, _, _ in orients):
        return _unturned(cur, orients), biggest
    return (_swap(cur) if turned else cur), biggest


def plan_sizes(recipe: Recipe, src: Size, models=None, engine_of=None) -> dict:
    """Every step's output size, for showing in the GUI before a run.

    Returns {"loop", "lead_in", "cycles", "cycle_starts", "cycle_later", "finish", "stable"}.
    Cycles are shown from their first run in the pattern, which depends only
    on the steps before it, so a size picked in a cycle can't move the base
    its own menu is measured from. Where later runs of a cycle start
    somewhere else (a cycle that doesn't end at the size it started from),
    "cycle_later" has that start. A row is
    {"width", "height", "from", "raw", "scale", "error", "note"}, and
    "engine" when engine_of(step, width, height) (where it runs: placement)
    is given."""
    from .sizes import aspect_error
    scale_of = _scale_lookup(models)

    def run(steps, cur, loop, land, land_label):
        rows = []
        walked, cur = walk_steps(steps, cur, src, loop, scale_of)
        for i, (st, before, after, raw, ok, turned) in enumerate(walked):
            squash = st.get("op") == "resize" and st.get("drop_lines", "both") != "both" and after != before
            free = free_angle(st) or any(free_angle(o) for o in steps[:i] if o.get("op") == "rotate")
            rows.append({"width": after.width, "height": after.height, "from": [before.width, before.height],
                         "raw": None if st.get("op") == "preset" else raw,
                         "scale": (int(st["scale"]) if st.get("op") == "irn"
                                               else scale_of(st) if st.get("op") in ("model", "xbr", "edi", "vsr")
                                               else None),
                         "dir": st.get("direction"), "turned": turned,
                         "orient": st.get("op") if st.get("op") in ORIENT_OPS else None,
                         "increments": (len(gradual_sizes(before, after, st["gradual"]["by"], st["gradual"]["amount"]))
                                        if st.get("op") == "resize" and st.get("gradual") else None),
                         "error": 0.0 if squash or free else round(aspect_error(after, _swap(src) if turned else src), 3),
                         "note": ("squashed on purpose: " + st["drop_lines"] + " only" if squash
                                  else "a bigger frame for the turned picture, cut back at the part's end" if free
                                  else "" if ok else "scale unknown until loaded")})
            if st.get("op") == "enhance":
                from .enhance import too_small
                why = too_small(st, before.width, before.height)
                if why:
                    rows[-1]["note"] = why + ": the pass would stop here"
            if st.get("op") == "preset":
                rows[-1]["preset"] = {"biggest": raw, "once": bool(st.get("once"))}
            elif engine_of is not None:
                rows[-1]["engine"] = engine_of(st, before.width, before.height, after.width, after.height)
        back = part_reverts(steps)
        if rows and back:   # a row of its own after the last step (index.html: putSizes)
            rows[-1]["back"] = {"note": "at the part's end, by itself: " + ", then ".join(back),
                                "width": cur.width, "height": cur.height,
                                "from": [rows[-1]["width"], rows[-1]["height"]]}
        if land is not None and cur != land:
            rows.append({"width": land.width, "height": land.height, "from": [cur.width, cur.height],
                         "raw": None, "scale": None, "error": round(aspect_error(land, src), 3),
                         "note": land_label})
            cur = land
        return rows, cur

    eff, auto = effective_cycles(recipe, src, models)
    sim = simulate_pattern(recipe, src, models, cycles=eff)
    loop = sim["loop"]
    lead, _ = run(recipe.lead_in, src, None, None, "")
    first: dict = {}          # where each cycle starts the first time it runs
    cur = loop
    for k in recipe.pattern:
        if k not in recipe.cycles:
            continue
        first.setdefault(k, cur)
        cur = walk_steps(eff[k], cur, src, loop, scale_of)[1]
    later = {k: v for k, v in sim["starts"].items() if k in first and v != first[k]}
    cycles, cycle_auto = {}, {}
    for k in dict.fromkeys(recipe.pattern):
        if k not in recipe.cycles:
            continue
        rows, _ = run(eff[k], first[k], loop, None, "")
        n_auto = len(recipe.lead_in) if k in auto else 0
        for r in rows[:n_auto]:
            r["note"] = "lead-in, added automatically so the sizes don't keep growing"
        cycle_auto[k], cycles[k] = rows[:n_auto], rows[n_auto:]
    fin, saved = run(recipe.finish, sim["end"], loop, src if recipe.land_on_source else None,
                     "area lands on the source size")
    for rows in [lead, fin, *cycles.values()]:
        for r in rows:
            if r["note"] != "area lands on the source size" and "preset" not in r:
                r["choices"] = width_choices(r, _swap(src) if r.get("turned") else src)
    return {"loop": loop, "lead_in": lead, "cycles": cycles, "cycle_auto": cycle_auto, "finish": fin,
            "saved": [saved.width, saved.height],
            "cycle_starts": {k: [v.width, v.height] for k, v in first.items()},
            "cycle_later": {k: [v.width, v.height] for k, v in later.items()},
            "auto": sorted(auto), "stable": sim["stable"], "too_big": sim["too_big"]}


POW2_DIVS = (2, 4, 8, 16, 32, 64)
MIN_CHOICE_WIDTH = 4


def width_choices(row: dict, src: Size, max_mult: int = 4) -> list[dict]:
    """Widths the GUI offers for a step: the ones that divide the width coming
    into the resize exactly (for a model, xBR or IRN step, its own output),
    and for a plain resize also whole multiples of it. Each is
    {"width", "height", "k", "op" ("/" or "x"), "exact"}; exact means the
    height divides (or multiplies) exactly too, not just the width. ÷2, ÷4,
    ÷8 ... are always there, rounded to the nearest pixel when they don't
    divide (those also carry "rounded": True)."""
    from .sizes import aspect_error
    base_w, base_h = row["raw"] if row.get("raw") else row["from"]
    out = []
    for k in range(base_w // 2, 1, -1):  # biggest result first
        if base_w % k:
            continue
        s = size_for(base_w // k, src)
        out.append({"width": s.width, "height": s.height, "k": k, "op": "/",
                    "exact": base_h % k == 0 and s.height == base_h // k,
                    "error": round(aspect_error(s, src), 3)})
    out.reverse()  # ÷2 first
    # powers of two are always offered; when they don't divide, the width is
    # rounded to the nearest pixel ("rounded": True)
    have = {c["width"] for c in out}
    for k in POW2_DIVS:
        w = int(base_w / k + 0.5)
        if base_w % k == 0 or w < MIN_CHOICE_WIDTH or w in have:
            continue
        s = size_for(w, src)
        have.add(s.width)
        out.append({"width": s.width, "height": s.height, "k": k, "op": "/", "exact": False, "rounded": True,
                    "error": round(aspect_error(s, src), 3)})
    out.sort(key=lambda c: -c["width"])  # ÷2 first
    if not row.get("raw"):
        for k in range(2, max_mult + 1):
            s = size_for(base_w * k, src)
            out.append({"width": s.width, "height": s.height, "k": k, "op": "x",
                        "exact": s.height == base_h * k, "error": round(aspect_error(s, src), 3)})
    return out


MAX_BATCH = 256


def batch_sizes(src: Size, recipe: Recipe, ram: int | None = None, models=None) -> tuple[int, int]:
    """(frames per batch, frames per full-size chunk).

    A batch lives on the GPU through all its cycles at the sizes the cycles
    use, so it can be big when those are small. The lead-in and the finish work at
    full size, so they run a few frames (a chunk) at a time. Sized on what
    PyTorch may use on the GPU (the cap the GUI sets, leaving room for the
    Mac), not on all of memory: sized on all 16 GB, a batch and a finish
    together could run the Mac out (an AI model's own working memory, on top,
    is limited per call: models.ModelRunner._frames_per_call)."""
    if not ram:
        from .throttle import gpu_budget_bytes
        ram = gpu_budget_bytes()
    _, lead_big = _sim(recipe.lead_in, src, src, None, src.width * src.height)
    cycles, _ = effective_cycles(recipe, src, models)
    sim = simulate_pattern(recipe, src, models, cycles=cycles)
    loop = sim["loop"]
    cyc_big = max(sim["cycle_biggest"] if sim["known"] else 0, loop.width * loop.height)
    for k in set(recipe.pattern):  # unknown model scales: assume up to x4
        _, cyc_big = _sim(cycles[k], sim["starts"].get(k, loop), src, loop, cyc_big)
    _, fin_big = _sim(recipe.finish, sim["end"], src, loop, src.width * src.height)
    f32 = 3 * 4 * 4  # float32 RGB, a few temporaries
    chunk = int(max(1, min(64, ram * 0.15 // (max(lead_big, fin_big) * f32))))
    by_gpu = ram * 0.20 // (cyc_big * f32)
    # uint8 frames read ahead: current + next batch, at the size cycles read them
    # (saves are handed over a chunk at a time, so full-size frames don't scale with it)
    by_prefetch = ram * 0.10 // (loop.width * loop.height * 3 * 2)
    batch = int(max(1, min(MAX_BATCH, by_gpu, by_prefetch)))
    return batch, chunk


def default_batch_size(src: Size, recipe: Recipe, ram: int | None = None, models=None) -> int:
    return batch_sizes(src, recipe, ram, models)[0]


SAVE_DIR = re.compile(r"(?:.+_)?c(\d{4})")   # a saved loop: <source>_<recipe>_c0024 (passes before: c0024)


LOOP_MARK = ".faceloop.json"   # in a saved loop: its frames are exactly where its cycles left them


def _names_key(names: list[str]) -> str:
    import hashlib
    return hashlib.sha1("\n".join(names).encode()).hexdigest()[:16]


def mark_exact(cdir: Path, recipe: Recipe, stage: int, names: list[str], loop: Size | None) -> None:
    """Note in a saved loop (a dot file: Finder, players and editors don't
    show it) that its frames are exactly the frames after cycle `stage`, so
    a longer run of the recipe can continue from it."""
    info = {"faceloop": __version__, "code": recipe.code(), "stage": stage, "frames": len(names),
            "names": _names_key(names), "loop": [loop.width, loop.height] if loop else None, "exact": True}
    tmp = Path(cdir) / (LOOP_MARK + ".tmp")
    tmp.write_text(json.dumps(info))
    os.replace(tmp, Path(cdir) / LOOP_MARK)


def continue_point(folder: Path, recipe: Recipe, names: list[str]) -> dict | None:
    """A finished pass of this recipe in `folder`: {done: cycles it ran,
    complete: whether that's enough, from: the newest saved loop (cycle) it
    can continue from, or None, loop: [w, h]}. None when it isn't finished."""
    try:
        info = json.loads((Path(folder) / ".done.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if info.get("code") != recipe.code():
        return None
    done = int(info.get("iterations", 0))
    out = {"done": done, "complete": recipe.iterations <= done, "from": None, "loop": None}
    if out["complete"]:
        return out
    key = _names_key(names)
    for c, d in sorted(save_dirs(folder).items(), reverse=True):
        if c > done:
            continue
        try:
            m = json.loads((d / LOOP_MARK).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (m.get("exact") and m.get("code") == recipe.code() and m.get("stage") == c and m.get("loop")
                and m.get("names") == key and m.get("frames") == len(names)
                and all((d / (Path(nm).stem + ".png")).exists() for nm in names)):
            out["from"], out["loop"] = c, m["loop"]
            break
    return out


def save_dirs(folder: Path) -> dict[int, Path]:
    """The saved loops of a pass folder: {cycle: folder}."""
    out = {}
    try:
        it = list(os.scandir(folder))
    except OSError:
        return out
    for e in it:
        m = SAVE_DIR.fullmatch(e.name)
        if m and e.is_dir():
            out.setdefault(int(m.group(1)), Path(e.path))
    return dict(sorted(out.items()))


def save_stem(source_label: str, name: str, fallback: str = "") -> str:
    """<source>_<recipe name>: what the saved loops are called before _c0024.
    A recipe with no name gets `fallback` (Recipe.short_label: its steps)."""
    nm = "".join(ch if ch.isalnum() or ch in "-." else "-" for ch in (name or fallback or "").strip()).strip("-")[:30]
    return "_".join(x for x in (source_label, nm) if x)


def _stem_of(folder: Path) -> str:
    try:
        info = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
        label = info.get("source", {}).get("label") or folder.parent.name
        try:
            fallback = Recipe.from_dict(info).short_label()
        except Exception:  # noqa: BLE001
            fallback = info.get("code", "")
        return save_stem(label, info.get("name", ""), fallback)
    except (OSError, json.JSONDecodeError, AttributeError):
        return folder.name


def save_dir(folder: Path, cycle: int, stem: str | None = None) -> Path:
    """Where cycle's loop is saved: <source>_<recipe>_c0024, so a saved loop
    copied anywhere still says what it was made from, by which recipe and after
    how many cycles. A pass begun before (with plain c0024 folders, or
    <recipe folder>_c0024) keeps its own naming."""
    have = save_dirs(folder)
    if cycle in have:
        return have[cycle]
    if have:   # follow what the pass already has
        d = next(iter(have.values()))
        return folder / (d.name[:-4] + f"{cycle:04d}")
    return folder / f"{stem or _stem_of(folder)}_c{cycle:04d}"


CHAIN_LABEL_MAX = 120   # a chained source's label past this keeps its root and its last passes


def _name_part(name: str) -> str:
    """A pass's name as it goes in a chained label: letters, digits, - and .
    ('+' and '_' separate the parts)."""
    return "".join(ch if ch.isalnum() or ch in "-." else "-" for ch in (name or "").strip()).strip("-.")[:30]


def source_identity(source: Path) -> dict:
    """Name a source for output folders. A saved loop of an earlier pass
    (a <recipe>_cXXXX or cXXXX folder next to a recipe.json) is named after
    its origin: the source it came from, '+', that pass's name and the cycle,
    e.g. 'BG_faceSource+soft200' ('+chA2-200' when the name ends in a digit;
    its code when it has no name). It keeps the original source as its root,
    and "chain": [root, {name, code, cycle}, ...] for showing.
    "exact": the same with the pass's code too, for when another source
    already has the readable label in the output folder (place_source)."""
    source = Path(source)
    parent_rec = source.parent / "recipe.json"
    m = SAVE_DIR.fullmatch(source.name)
    if m and parent_rec.exists():
        try:
            info = json.loads(parent_rec.read_text(encoding="utf-8"))
            psrc = info.get("source", {})
            plabel = psrc.get("label") or source.parent.parent.name
            root = psrc.get("root") or plabel
            code, cycle = info.get("code", ""), int(m.group(1))
            nm = _name_part(info.get("name", "")) or code
            piece = f"{nm}{'-' if nm[-1:].isdigit() else ''}{cycle}"
            chain = list(psrc.get("chain") or [root]) + [{"name": info.get("name") or "", "code": code, "cycle": cycle}]

            def fit(label):
                if len(label) <= CHAIN_LABEL_MAX:
                    return label
                parts = label.split("+")
                while len(parts) > 2 and len("+".join([parts[0], "…"] + parts[2:])) > CHAIN_LABEL_MAX:
                    parts.pop(1)
                return "+".join([parts[0], "…"] + parts[2:]) if len(parts) > 2 else label[:CHAIN_LABEL_MAX]
            return {"label": fit(f"{plabel}+{piece}"), "exact": fit(f"{plabel}+{nm}-{code}c{cycle}"), "root": root,
                    "chained_from": str(source), "chain": chain}
        except (json.JSONDecodeError, OSError, ValueError):
            pass
    return {"label": source.name, "root": source.name}


def lineage(src: dict, _depth: int = 0) -> list:
    """Where a pass's frames came from, read back through the passes: [the
    original source's label, {name, code, cycle, folder}, ...] (the pass
    folders' own recipe.json; for one that's gone, what the pass recorded)."""
    root = src.get("root") or src.get("label") or ""
    cf = src.get("chained_from")
    if not cf or _depth > 50:
        return [root]
    p = Path(cf)
    m = SAVE_DIR.fullmatch(p.name)
    try:
        info = json.loads((p.parent / "recipe.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return list(src.get("chain") or [root, {"name": "", "code": "", "cycle": int(m.group(1)) if m else None}])
    return lineage(info.get("source") or {}, _depth + 1) + [
        {"name": info.get("name") or "", "code": info.get("code", ""), "cycle": int(m.group(1)) if m else None,
         "folder": str(p.parent)}]


def place_source(ident: dict, out_root: Path) -> dict:
    """A chained source's label in this output folder: the readable one,
    unless another source already went there under it (two passes with the
    same name, a preset replaced since): then the one with the code."""
    if "chained_from" not in ident:
        return ident
    try:
        have = json.loads((Path(out_root) / ident["label"] / ".source.json").read_text(encoding="utf-8")).get("chained_from")
    except (OSError, ValueError):
        return ident
    if have and Path(have) != Path(ident["chained_from"]):
        return {**ident, "label": ident["exact"]}
    return ident


def contact_indices(n_frames: int, source_name: str, k: int = 6) -> list[int]:
    """The same random frames for every pass of one source."""
    rnd = random.Random(f"faceloop:{source_name}")
    k = min(k, n_frames)
    return sorted(rnd.sample(range(n_frames), k))


def run_pass(recipe: Recipe, source: Path, out_root: Path, *, models=None, **kw) -> PassResult:
    """See _run_pass. Every model the recipe uses stays loaded for the pass."""
    if models is None or not hasattr(models, "holding"):
        return _run_pass(recipe, source, out_root, models=models, **kw)
    with models.holding(recipe.models_loaded()):
        return _run_pass(recipe, source, out_root, models=models, **kw)


def _run_pass(recipe: Recipe, source: Path, out_root: Path, *,
             models=None, device: torch.device | None = None,
             batch_size: int | None = None, frame_limit: int | None = None,
             progress: Progress | None = None, controls: Controls | None = None,
             on_contact: Callable | None = None, log: Callable[[str], None] | None = None,
             write: bool = True, contact: bool = True, gpu_lock=None,
             step_sheets: bool = False, sheet_frames: int = 3, lossless_at=()) -> PassResult:
    """gpu_lock: held around each GPU stretch (lead-in, one cycle, one finish),
    so another thread (the GUI's estimate) can use the GPU in between.
    lossless_at: cycles whose saves are written losslessly whatever the
    recipe's format (a chain's handoff: the next pass starts from them)."""
    source = Path(source)
    out_root = Path(out_root)
    device = device or pick_device()
    progress = progress or Progress()
    controls = controls or Controls()
    gan = models.gan_ids() if models is not None else set()
    known = models.known_ids() if models is not None else None
    recipe.validate(known)
    from .compress import check as compress_check
    for _, st in recipe.all_steps():
        if st.get("op") == "compress":
            compress_check(st["format"], st)

    frames = list_frames(source)
    if not frames:
        raise RecipeError(f"no PNG/JPEG/WebP frames in {source}")
    if frame_limit:
        frames = frames[:frame_limit]
    w0, h0, icc = probe(frames[0])
    src = Size(w0, h0)
    # alpha "keep": sources with an alpha channel keep it through the pass
    # (follow_alpha); the code says so, so such a pass isn't taken for one without
    from .imageio import load_alpha, load_rgba
    keeps_alpha = recipe.alpha == "keep" and load_alpha(frames[0]) is not None
    if keeps_alpha != recipe.alpha_kept:
        recipe = copy.copy(recipe)
        recipe.alpha_kept = keeps_alpha
    curves, warn = curves_from_icc(icc)
    transfer = Transfer(curves)

    ident = place_source(source_identity(source), out_root)
    folder = out_root / ident["label"] / recipe.folder_name(gan)
    stem = save_stem(ident["label"], recipe.name, recipe.short_label())   # names the saved loops
    if progress is not None:
        progress.folder = str(folder)
    recorder = None
    if write and contact:   # the progression sheet always; the step sheets when asked for
        from .contact import ContactRecorder, sample_indices
        recorder = ContactRecorder(folder, recipe, step_sheets=step_sheets and on_contact is None,
                                   sources={frames[i].stem: frames[i] for i in sample_indices(len(frames), sheet_frames)})
        if recorder.step_sheets:
            on_contact = recorder
    sampled = set(recorder.sources) if recorder is not None else set()
    lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
    if write:
        folder.mkdir(parents=True, exist_ok=True)
        mark = out_root / ident["label"] / ".source.json"
        if "chained_from" in ident and not mark.exists():   # which source this label is (place_source)
            mark.write_text(json.dumps({"chained_from": ident["chained_from"]}), encoding="utf-8")

    def _log(msg: str):
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {msg}"
        if log:
            log(line)
        if write:
            with open(folder / "log.txt", "a", encoding="utf-8") as f:
                f.write(line + "\n")

    _, webp_desc = webp_backend()
    if write:
        d = recipe.to_dict()
        d["slug"] = recipe.slug(gan)
        d["engine"] = {
            "faceloop": __version__, "torch": torch.__version__, "device": str(device),
            "webp": webp_desc, "tone_curve": transfer.describe(),
            "models": models.describe_used(recipe) if models is not None else {},
        }
        d["source"] = {"folder": str(source), "frames": len(frames), "size": str(src), **ident}
        (folder / "recipe.json").write_text(json.dumps(d, indent=2), encoding="utf-8")

    _log(f"pass {folder.name} on {ident['label']}: {len(frames)} frames at {src}, device {device}")
    if warn:
        _log(f"warning: {warn}")
    if recipe.output.get("format") == "webp" and recipe.output.get("sharp_yuv", True) and webp_desc.startswith("Pillow"):
        _log(f"warning: {webp_desc}")

    cycles, auto = check_pattern(recipe, src, models)
    _log("recipe:")
    for line in describe_plan(recipe, src, models, cycles, auto):
        _log(line)
    fw = finish_warning(recipe, src, models, cycles)
    if fw:
        _log(f"warning: {fw}")
    bs, chunk = batch_sizes(src, recipe, models=models)
    bs = batch_size or bs
    chunk = min(chunk, bs)
    save_pts = set(recipe.save_points())
    contact_idx = set(contact_indices(len(frames), ident["root"]))
    contact_names = {frames[i].name for i in contact_idx}
    from .contact import capture_runs
    sheet_runs_ = capture_runs(recipe)   # cycle runs the contact sheets show (see contact.py)
    per_run = getattr(on_contact, "per_run", False)

    ctx = StepContext(src=src, transfer=transfer, light=recipe.light, rounding=recipe.rounding,
                      resizer=KernelResizer(), models=models, precision=recipe.precision,
                      colour_hold=recipe.colour_hold, hold_method=recipe.hold_method,
                      hold_space=recipe.hold_space, hold_strength=recipe.hold_strength, hold_block=recipe.hold_block, hold_detail=recipe.hold_detail,
                      hold_ramp=recipe.hold_ramp, soft_clip=recipe.soft_clip, hold_detail_mode=recipe.hold_detail_mode,
                      hold_alpha=recipe.hold_alpha, hold_black=recipe.hold_black)
    # with the alpha kept, the hold leaves out what's less than half visible
    load_src = load_rgba if keeps_alpha else load_frame
    hold_alpha = recipe.hold_alpha or (50 if keeps_alpha else 0)
    ctx.hold_alpha = hold_alpha
    if keeps_alpha:
        _log("the sources have an alpha channel: it's kept through the pass (each step works on the colour, "
             "the alpha follows its size), and the saved frames have it")
    from .nesteps import for_device
    ctx.ne = for_device(device, getattr(models, "weights_dir", None))

    def _stop_check():  # Stop takes effect between steps, not only between cycles
        if controls.stop_requested:
            raise StopRequested()
    ctx.check = _stop_check
    stop.watch(controls)   # and inside a long wait in a step (a Core ML preparation)
    activity.watch(progress)
    if models is not None and recipe.precision == "fp16":
        for mid in sorted(recipe.model_ids()):
            _log(f"{mid} runs in {models.precision_of(mid, device, 'fp16')}")

    # ---- save point to save point: a batch of frames goes through every
    # cycle up to the next save point on the GPU and is saved there, then the
    # next batch; once every frame is saved there, the next stretch. Only the
    # frames at the last save point are kept between (Checkpoints, in .work/,
    # deleted when the pass is done; nothing when the saved loop is exact).
    import tempfile
    work = Checkpoints(folder / ".work" if write else Path(tempfile.mkdtemp(prefix="faceloop-")) / ".work",
                       recipe, [p.name for p in frames], transfer)
    extending = False
    cp = continue_point(folder, recipe, [p.name for p in frames]) if write else None
    if cp is not None:
        if cp["complete"]:
            _log("already complete")
            return PassResult(folder=folder, frames=len(frames), seconds=0.0, skipped_frames=len(frames))
        if cp["from"] is not None:   # a longer run: on from the newest exact saved loop
            _log(f"this pass finished {cp['done']} cycles; it continues to {recipe.iterations} from "
                 f"{save_dir(folder, cp['from'], stem).name}, whose frames are exactly where its cycles left them")
            work.state = {"stage": cp["from"], "src": {"kind": "saved"}, "to": None, "done": 0}
            work._save()
            work.set_loop(Size(*cp["loop"]))
            extending = True
        else:
            _log(f"this pass finished {cp['done']} cycles, but its saved loops aren't exact copies of the "
                 "frames (only PNG with nothing in the finish and no landing are), so running it to "
                 f"{recipe.iterations} starts again from the source (the saved loops it has come out the same)")
        (folder / ".done.json").unlink()
    n = len(frames)
    if write and (folder / ".batches").is_dir():  # a pass from before cycle-by-cycle runs
        old = set()
        for m in (folder / ".batches").glob("batch_*.json"):
            try:
                info = json.loads(m.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if info.get("code") == recipe.code() and info.get("iterations", 0) >= recipe.iterations:
                old.update(info.get("frames", []))
        if all(p.name in old for p in frames):
            _log("already complete")
            work.remove()
            return PassResult(folder=folder, frames=n, seconds=0.0, skipped_frames=n)
        if old:
            _log(f"this pass was started before cycle-by-cycle runs; its {len(old)} finished frames "
                 "are done again (same pixels)")
    if work.state["stage"] >= 0:  # the lead-in won't run again: it's what sets the loop size
        ctx.loop = work.get_loop()
        if ctx.loop is None:
            work.remove()
            work = Checkpoints(work.path, recipe, [p.name for p in frames], transfer)
    resume_stage = work.state["stage"]
    resume_done = work.state["done"] if work.state.get("to") is not None else 0
    if resume_stage >= 0 and not extending:
        _log(f"resuming after cycle {resume_stage} (the frames kept at it)")

    # the colour hold's reference (curves: tone marks, grey: channel averages;
    # hold.py) as each frame comes out of the lead-in, where the cycles start
    # from (not the source file itself: shrinking it to the loop size alone
    # moves its marks by up to 14 levels, unevenly between the colours, and the
    # hold would tug every cycle toward a size the loop never has); kept in
    # .work/ for resuming
    from .hold import reference
    tone_marks = reference(recipe.hold_method)
    marks_file = work.path / ("means.npy" if recipe.hold_method == "grey" else "marks.npy")
    marks_missing = 0
    if tone_marks is not None and recipe.holds_colour() and recipe.iterations > 0:
        from .hold import MARKS
        shape = (n, 3) if recipe.hold_method == "grey" else (n, 3, len(MARKS))
        ctx.marks = None
        if resume_stage >= 0 or resume_done:
            try:
                m = np.load(marks_file)
                if m.shape == shape:
                    ctx.marks = m
            except (OSError, ValueError):
                pass
        if ctx.marks is None:
            ctx.marks = np.zeros(shape)
            marks_missing = n if resume_stage >= 0 else resume_done   # frames the lead-in won't run again

    # the source hold's reference: every source frame area-scaled to a small
    # size, in the stored values (where the hold measures; hold_colour scales
    # it on to each step's blocks); kept in .work/ for resuming
    if recipe.hold_method == "source" and recipe.holds_colour():
        rw = min(SOURCE_REF_W, w0)
        rh = max(1, round(rw * h0 / w0))
        ref_file = work.path / "srcref.npy"
        ctx.src_ref = None
        try:
            r = np.load(ref_file, mmap_mode="r")
            if r.shape == (n, 3, rh, rw):
                ctx.src_ref = r
        except (OSError, ValueError):
            pass
        if ctx.src_ref is None:
            t1 = time.time()
            work.path.mkdir(parents=True, exist_ok=True)
            r = np.lib.format.open_memmap(ref_file, mode="w+", dtype=np.float16, shape=(n, 3, rh, rw))
            rd = ThreadPoolExecutor(max_workers=4)
            for i in range(0, n, chunk):
                arrs = [a for a, _icc in rd.map(load_frame, frames[i:i + chunk])]
                xs = torch.from_numpy(np.stack(arrs)).to(device).permute(0, 3, 1, 2).float() / 255.0
                r[i:i + xs.shape[0]] = ctx.resizer.resize(xs, rw, rh, "area").cpu().numpy()
            rd.shutdown()
            r.flush()
            del r
            ctx.src_ref = np.load(ref_file, mmap_mode="r")
            _log(f"colour hold: the source colours of {n} frames, scaled for the reference ({time.time() - t1:.1f} s)")
        if recipe.hold_detail and recipe.hold_detail_mode != "copy":   # the detail hold's reference: each source frame's lightness, larger
            dw = min(DETAIL_REF_W, w0)
            dh = max(1, round(dw * h0 / w0))
            dfile = work.path / "srcdetail.npy"
            ctx.src_detail = None
            try:
                r = np.load(dfile, mmap_mode="r")
                if r.shape == (n, 1, dh, dw):
                    ctx.src_detail = r
            except (OSError, ValueError):
                pass
            if ctx.src_detail is None:
                t1 = time.time()
                work.path.mkdir(parents=True, exist_ok=True)
                r = np.lib.format.open_memmap(dfile, mode="w+", dtype=np.float16, shape=(n, 1, dh, dw))
                lw = torch.tensor([0.2126, 0.7152, 0.0722], device=device).view(1, 3, 1, 1)
                rd = ThreadPoolExecutor(max_workers=4)
                for i in range(0, n, chunk):
                    arrs = [a for a, _icc in rd.map(load_frame, frames[i:i + chunk])]
                    xs = torch.from_numpy(np.stack(arrs)).to(device).permute(0, 3, 1, 2).float() / 255.0
                    r[i:i + xs.shape[0]] = ctx.resizer.resize((xs[:, :3] * lw).sum(1, keepdim=True), dw, dh, "area").cpu().numpy()
                rd.shutdown()
                r.flush()
                del r
                ctx.src_detail = np.load(dfile, mmap_mode="r")
                _log(f"detail hold: the source's lightness of {n} frames at {dw} px for the reference ({time.time() - t1:.1f} s)")

    # hold_alpha / hold_black: which source pixels the hold counts (source_seen),
    # at up to SEEN_REF_W; kept in .work/ for resuming
    if (hold_alpha or recipe.hold_black) and recipe.hold_method in ("source", "classic") and recipe.holds_colour():
        sw = min(SEEN_REF_W, w0)
        sh = max(1, round(sw * h0 / w0))
        sfile = work.path / f"srcseen-k{recipe.hold_black}.npy"
        ctx.src_seen = None
        try:
            r = np.load(sfile, mmap_mode="r")
            if r.shape == (n, 1, sh, sw):
                ctx.src_seen = r
        except (OSError, ValueError):
            pass
        if ctx.src_seen is None:
            t1 = time.time()
            work.path.mkdir(parents=True, exist_ok=True)
            r = np.lib.format.open_memmap(sfile, mode="w+", dtype=np.uint8, shape=(n, 1, sh, sw))
            rd = ThreadPoolExecutor(max_workers=4)
            alphas = 0
            for i in range(0, n, chunk):
                arrs = [a for a, _icc in rd.map(load_frame, frames[i:i + chunk])]
                als = list(rd.map(load_alpha, frames[i:i + chunk])) if hold_alpha else [None] * len(arrs)
                alphas += sum(a is not None for a in als)
                s = np.stack([source_seen(a, al, recipe.hold_black) for a, al in zip(arrs, als)])[:, None]
                xs = torch.from_numpy(s).to(device).float() / 255.0
                r[i:i + xs.shape[0]] = ctx.resizer.resize(xs, sw, sh, "area").mul_(255).round_().cpu().numpy().astype(np.uint8)
            rd.shutdown()
            r.flush()
            del r
            ctx.src_seen = np.load(sfile, mmap_mode="r")
            what = ([f"less than {hold_alpha}% visible" + ("" if alphas else " (none of the sources has an alpha channel)")]
                    if hold_alpha else []) + ([f"black (below level {recipe.hold_black})"] if recipe.hold_black else [])
            _log(f"colour hold: leaving out source pixels {' or '.join(what)} ({time.time() - t1:.1f} s)")

    def lead_in_marks(i, x):
        """The reference of the lead-in's output for frames i.. (stored values)."""
        a = (x[:, :3].detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        for k in range(a.shape[0]):
            ctx.marks[i + k] = tone_marks(a[k])

    meter = None
    if write:   # drift readings: a few frames of every save against their source (drift.json)
        from .drift import Meter
        t1 = time.time()
        meter = Meter(folder, frames, lambda p: load_frame(p)[0])
        _log(f"drift readings: {len(meter.refs)} frames of each save against the source ({time.time() - t1:.1f} s to read them)")

    progress.frames_total = n
    progress.cycles = recipe.iterations
    progress.batches = -(-n // bs)
    pts = sorted(save_pts)

    def stretch_end(a):
        return next(p for p in pts if p > a)
    progress.cycle = resume_stage + 1
    progress.cycle_to = work.state["to"] if work.state.get("to") is not None else stretch_end(resume_stage)
    progress.stage_frames = resume_done
    progress.base = progress.fraction()
    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1))  # encoding is all CPU
    loader = ThreadPoolExecutor(max_workers=4)  # reads the next batch while the GPU works
    writer = ThreadPoolExecutor(max_workers=1)  # keeps each batch once its saves are on disk, in order
    side = ThreadPoolExecutor(max_workers=1)    # drift readings and contact sheets, off the GPU's way
    side_jobs: list = []         # (save number, its folder's name or None, futures): logged once done

    def flush_side(block: bool = False):
        """Log the drift of saves whose readings are done (all of them with block)."""
        while side_jobs and (block or all(f.done() for f in side_jobs[0][2])):
            b_, name, fs = side_jobs.pop(0)
            for f in fs:
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001  (a reading or a sheet must never stop a pass)
                    _log(f"couldn't finish the drift readings or contact sheets of {name or f'c{b_:04d}'}: {e}")
            if name and meter is not None and meter.line(b_):
                _log(f"drift at {name}: {meter.line(b_)}")
    saved_size = None
    noted: set[str] = set()
    stopped = False
    # the saved loops can be where the next stretch starts when they hold the
    # frames exactly: lossless, nothing in the finish, 8-bit codes as stored
    # (checked on every batch; if they ever differ the stretch runs again, kept raw)
    exact = write and saves_exact(recipe)
    alpha_share = 4 / 3 if keeps_alpha or recipe.makes_alpha() else 1   # work copies with a 4th channel
    need = int(work_bytes(recipe, src, n, models, cycles=cycles, exact=exact) * alpha_share)

    def space_check(need):
        if write and need:
            import shutil
            have = shutil.disk_usage(folder).free + _bytes_in(work.path)   # what's there already is reused
            if have < need * WORK_MARGIN:
                raise RecipeError(work_space_problem(need, have, n))
    _log(f"save point to save point over all {n} frames, {bs} at a time on the GPU through every cycle up to "
         f"the next save point (full-size work in chunks of {chunk}); "
         + (f"the frames at the last save point kept in .work/ (about {need / 1024 ** 3:.1f} GB while running, "
            "deleted at the end)" if need else
            "the saved loops are lossless and exact, so each stretch starts from the last one (nothing else kept)"))
    space_check(need)
    if auto:
        _log(f"cycle{'s' if len(auto) > 1 else ''} {', '.join(sorted(auto))} start with the lead-in "
             "(added automatically: without it the frame sizes would keep growing)")
    if recorder is not None:
        recorder.cycles, recorder.auto, recorder.n_lead = cycles, auto, len(recipe.lead_in)

    ctx_luma: dict = {}   # batch start -> its source frames' lightness, read ahead
    copying = recipe.hold_method == "source" and recipe.hold_detail and recipe.hold_detail_mode == "copy" \
        and recipe.holds_colour()

    def read(a, i):
        """Frames i.. of the batch at stage a (a future): the source when a < 0."""
        names = frames[i:min(n, i + bs)]
        if a < 0:
            return [loader.submit(load_src, p) for p in names]
        if copying:   # the detail hold copies from the source frames: theirs for the batch too
            ctx_luma[i] = loader.submit(lambda: source_luma([load_frame(p)[0] for p in names]))
        if work.state["src"]["kind"] == "raw":
            return loader.submit(work.read_raw, i, i + len(names))
        d = save_dir(folder, a, stem)

        def from_saved():
            out = []
            for p in names:
                f = d / (p.stem + ".png")
                if not f.exists():
                    raise RecipeError(f"{f.name} is missing from {d.name}, the saved loop this pass continues "
                                      "from: put it back, or delete the pass folder's .work to start over")
                out.append(load_as_saved(f))
            return np.stack(out)
        return loader.submit(from_saved)

    def run_batch(a, b, i, got):
        """One batch from stage a through every cycle up to b."""
        names = frames[i:min(n, i + bs)]
        t1 = time.time()
        if a < 0:
            arrs = [f.result()[0] for f in got]
            for p, arr in zip(names, arrs):
                if arr.shape[:2] != (h0, w0):
                    raise RecipeError(f"{p.name} is {arr.shape[1]}x{arr.shape[0]}, expected {w0}x{h0}")
            if copying:
                ctx.src_luma = (i, source_luma(arrs))
            tm["read"] += time.time() - t1
            t1 = time.time()
            progress.at_cycle = 0
            x = lead_in_chunked(arrs, recipe, ctx, chunk, device, lock, first=i)
            if ctx.marks is not None:
                lead_in_marks(i, x)
            progress.in_batch += len(arrs)
            del arrs
        else:
            x = work.to_tensor(got.result(), device)
            if copying:
                ctx.src_luma = (i, ctx_luma.pop(i).result())
            tm["read"] += time.time() - t1
            t1 = time.time()
        for ci in range(max(1, a + 1), b + 1):
            controls.checkpoint()
            ctx.cycle = progress.at_cycle = ci
            cname = recipe.cycle_at(ci)
            want = [k for k, p in enumerate(names) if p.name in contact_names] \
                if ci in sheet_runs_ and on_contact is not None else []
            capture = None
            if want:
                def capture(step_i, t, _c=cname, _w=want, _b=names, _r=ci):
                    on_contact(_c, step_i, [_b[k].name for k in _w], to_uint8(t[_w]),
                               **({"run": _r} if per_run else {}))
            x = _cycle_throttled(x, cycles[cname] if recipe.runs(cname, ci) else [], ctx, lock, capture, want, cname, names,
                                 (lambda *z, _r=ci: on_contact(*z, run=_r)) if per_run else on_contact, i)
            progress.frame_cycles += x.shape[0]
            progress.in_batch += x.shape[0]
        _sync(x.device)          # so the GPU's time counts as steps, not as the saves after it
        tm["steps"] += time.time() - t1
        return x

    class NotExact(Exception):
        pass

    tm = {"read": 0.0, "steps": 0.0, "finish": 0.0, "save wait": 0.0}
    save_cap = max(256 * 1024 ** 2, min(2 * 1024 ** 3, total_ram_bytes() // 10))   # bytes of frames waiting
    inflight: list = []          # (bytes, futures) of frames being encoded or kept

    def cap_saves():
        nonlocal inflight
        inflight = [(b_, fs) for b_, fs in inflight if not all(f.done() for f in fs)]
        while inflight and sum(b_ for b_, _ in inflight) > save_cap:
            _, fs = inflight.pop(0)
            t1 = time.time()
            for f in fs:
                f.result()
            tm["save wait"] += time.time() - t1

    kept: list = []              # the writer's jobs for this stretch

    def wait_kept():
        t1 = time.time()
        while kept:
            kept.pop(0).result()
        tm["save wait"] += time.time() - t1

    if marks_missing:   # a pass resumed without its marks (started before they were kept): the lead-in again
        _log(f"running the lead-in again on {marks_missing} frames for the colour hold's reference")
        for i in range(0, marks_missing, chunk):
            arrs = [arr for arr, _icc in loader.map(load_src, frames[i:min(marks_missing, i + chunk)])]
            if copying:
                ctx.src_luma = (i, source_luma(arrs))
            lead_in_marks(i, lead_in_chunked(arrs, recipe, ctx, chunk, device, lock, first=i))
        if write and work.state["stage"] < 0:
            np.save(marks_file, ctx.marks)

    last_note = time.time()
    what = "the pass"
    try:
        a = resume_stage
        while a < recipe.iterations:
            st = work.state
            if st.get("to") is not None:
                b, kind, first, begun = st["to"], st["dst"]["kind"], st["done"], True
            else:
                b, kind, first, begun = stretch_end(a), ("saved" if exact else "raw"), 0, False
            progress.cycle, progress.cycle_to, progress.stage_frames, progress.in_batch = a + 1, b, first, 0
            what = (f"the lead-in and cycle{'s 1–' if b > 1 else ' '}{b}" if a < 0
                    else f"cycle{f's {a + 1}–' if b > a + 1 else ' '}{b}")
            if first:
                _log(f"resuming {what} at frame {first + 1} of {n}")
            tb = time.time()
            saved_before, fc_before = progress.images_saved, progress.frame_cycles
            for k in tm:
                tm[k] = 0.0
            cdir, drift_futs = None, []
            if write:
                cdir = save_dir(folder, b, stem)
                out_opts = {**recipe.output, "lossless": True} if b in lossless_at else recipe.output
                cdir.mkdir(exist_ok=True)
            try:
                nxt = read(a, first)
                for i in range(first, n, bs):
                    got = nxt
                    if i + bs < n:
                        nxt = read(a, i + bs)
                    x = run_batch(a, b, i, got)
                    j = i + x.shape[0]
                    progress.batch = i // bs + 1
                    su8 = work.stage_u8(x)
                    if not begun:
                        work.begin(b, kind, (n,) + su8.shape[1:])
                        begun = True
                    futs = []
                    if write:
                        for c in range(0, x.shape[0], chunk):   # a chunk at a time: full-size frames stay few
                            t1 = time.time()
                            u8 = finish_chunked(x[c:c + chunk], recipe, ctx, chunk, lock, first=i + c)
                            tm["finish"] += time.time() - t1
                            if kind == "saved" and (u8.shape != su8[c:c + chunk].shape
                                                    or not np.array_equal(u8, su8[c:c + chunk])):
                                raise NotExact()
                            saved_size = Size(u8.shape[2], u8.shape[1])
                            if meter is not None and meter.wants(i + c, i + c + u8.shape[0]):
                                drift_futs.append(side.submit(meter.take, b, i + c, u8[..., :3]))
                            cf = []
                            for p, img in zip(frames[i + c:i + c + u8.shape[0]], u8):
                                if p.stem in sampled:
                                    recorder.keep_saved(b, p.stem, img.copy())
                                cf.append(pool.submit(save_frame, cdir / (p.stem + "." + recipe.output.get("format", "webp")),
                                                      img, icc, out_opts))
                                progress.images_saved += 1
                            futs.extend(cf)
                            inflight.append((u8.nbytes, cf))
                            del u8
                    del x

                    def keep(i=i, j=j, su8=(su8 if kind == "raw" else None), futs=futs, a=a):
                        for f in futs:
                            f.result()
                        if su8 is not None:
                            work.commit(i, su8)
                        else:
                            work.advance(j)
                        if a < 0 and ctx.marks is not None and write:
                            np.save(marks_file, ctx.marks)
                    job = writer.submit(keep)
                    kept.append(job)
                    inflight.append((su8.nbytes if kind == "raw" else 0, [job]))
                    cap_saves()
                    while kept and kept[0].done():
                        kept.pop(0).result()     # (raises what went wrong keeping it)
                    progress.stage_frames, progress.in_batch = j, 0
                    if models is not None and hasattr(models, "take_notes"):
                        for note in models.take_notes(noted, recipe.model_ids()):
                            _log(note)
                    if ctx.ne is not None:
                        for note in ctx.ne.take_notes(noted):
                            _log(note)
                    if time.time() - last_note > 600:
                        last_note = time.time()
                        eta = progress.eta_seconds()
                        _log(f"{what}: {j:,} of {n:,} frames" + (f" · ~{_fmt_eta(eta)} left" if eta else ""))
                wait_kept()
            except NotExact:
                wait_kept()
                exact = False
                _log(f"the saved frames of {cdir.name} aren't exactly the frames the cycles left (the finish "
                     "or the colour profile changes them), so they can't be where the next cycles start: "
                     f"{what} runs again from frame 1, keeping the frames in .work/")
                work.state["to"] = None
                work.state.pop("dst", None)
                work._save()
                space_check(int(work_bytes(recipe, src, n, models, cycles=cycles, exact=False) * alpha_share))
                continue
            if a < 0:
                if ctx.loop is not None:
                    work.set_loop(ctx.loop)
                if ctx.marks is not None and write:
                    np.save(marks_file, ctx.marks)
            work.end()
            if kind == "saved" and write:
                mark_exact(save_dir(folder, b, stem), recipe, b, [p.name for p in frames], ctx.loop)
            if recorder is not None:
                drift_futs.append(side.submit(recorder.build, b))
            side_jobs.append((b, save_dir(folder, b, stem).name if write else None, drift_futs))
            flush_side()
            _free_gpu(device)
            dt = time.time() - tb
            fc = progress.frame_cycles - fc_before
            eta = progress.eta_seconds()
            _log(f"{what} done for {n - first} frames in {dt:.1f}s"
                 + (f" ({dt / fc * 1000:.2f} ms per frame per cycle)" if fc else "")
                 + f" · saved {save_dir(folder, b, stem).name if write else f'c{b:04d}'} ({progress.images_saved - saved_before} images)"
                 + f" · {_fmt_eta(time.time() - t0)} elapsed" + (f" · ~{_fmt_eta(eta)} left" if eta else "")
                 + " · " + _fmt_split(tm, dt))
            progress.split = _fmt_split(tm, dt)
            a = b
            at_handoff = controls.stop_at_cycle is not None and a >= controls.stop_at_cycle
            if (controls.stop_after_save or at_handoff) and write and a < recipe.iterations:   # asked for: this save is enough for now
                controls.stopped_at_save = save_dir(folder, b, stem).name
                _log(f"stopped after saving {controls.stopped_at_save}, as asked; continuing runs cycles "
                     f"{a + 1}–{recipe.iterations} from there")
                raise StopRequested()
        progress.frames_done = n
        if write:
            (folder / ".done.json").write_text(json.dumps({"code": recipe.code(), "iterations": recipe.iterations}))
        work.remove()
    except StopRequested:
        stopped = True
        try:   # what's finished is kept: the batches done so far, once their saves are written
            wait_kept()
        except Exception as e:  # noqa: BLE001
            _log(f"couldn't keep the last frames: {e}")
        st = work.state
        if controls.stopped_at_save is None:
            _log(f"stopped in {what}; it continues from frame {st['done'] + 1 if st.get('to') is not None else 1} of {n}")
    finally:
        stop.watch(None)
        activity.watch(None)
        writer.shutdown(wait=True)
        pool.shutdown(wait=True)
        flush_side(block=True)
        side.shutdown(wait=True)
        if recorder is not None:
            recorder.close()
        loader.shutdown(wait=False, cancel_futures=True)
        work.close()
        if not write:
            work.remove()
        if "faceloop.apple" in sys.modules:   # Apple's upscalers: their helper processes end with the pass
            sys.modules["faceloop.apple"].close_all()

    secs = time.time() - t0
    if write and not stopped:
        _update_catalog(out_root, ident["label"], folder, recipe, gan, src, len(frames), saved_size)
        _log(f"pass complete in {_fmt_eta(secs)}: {progress.frame_cycles:,} frame-cycles, {progress.images_saved:,} images saved")
    return PassResult(folder=folder, frames=len(frames), seconds=secs,
                      skipped_frames=resume_done if resume_stage < 0 else len(frames), stopped=stopped)


CATALOG_FIELDS = ["code", "source", "folder", "slug", "name", "pattern", "cycles", "iterations",
                  "save_every", "rounding", "light", "gan", "size", "saved_size", "frames", "date"]


def _update_catalog(out_root: Path, source_label: str, folder: Path, recipe: Recipe,
                    gan: set[str], src: Size, n: int, saved: Size | None = None) -> None:
    path = out_root / "catalog.csv"
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if not (r.get("code") == recipe.code() and r.get("source") == source_label)]
    cyc = describe_recipe(recipe)
    rows.append({
        "code": recipe.code(), "source": source_label, "folder": str(folder.relative_to(out_root)),
        "slug": recipe.slug(gan), "name": recipe.name, "pattern": ",".join(recipe.pattern),
        "cycles": cyc, "iterations": recipe.iterations, "save_every": recipe.save_every,
        "rounding": recipe.rounding, "light": recipe.light,
        "gan": "yes" if recipe.uses_gan(gan) else "no", "size": str(src), "saved_size": str(saved or src),
        "frames": n,
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
    })
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=CATALOG_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, path)


def describe_recipe(recipe: Recipe) -> str:
    """One line for the catalog and the results cards: lead-in | each cycle | finish."""
    fin = ", ".join(_describe_step(s) for s in recipe.finish)
    lm = recipe.land_method
    fin = ((f"{fin}, {lm} to the source" if fin and lm != "area" else fin) or lm) if recipe.land_on_source else (fin + ", no landing" if fin else "none")
    return ("lead-in: " + ", ".join(_describe_step(s) for s in recipe.lead_in) + " | "
            + " | ".join(f"{k}: " + ", ".join(_describe_step(s) for s in recipe.cycles[k])
                         for k in dict.fromkeys(recipe.pattern))
            + f" | finish: {fin}")


def _describe_step(s: dict) -> str:
    from .ramp import describe as ramp_describe
    return _plain_describe_step(s) + ramp_describe(s)


def _plain_describe_step(s: dict) -> str:
    w = s.get("width", "")
    if s["op"] == "preset":
        from .recipe import preset_text
        return preset_text(s)
    if s["op"] == "resize":
        extra = []
        if s.get("antialias") is False:
            extra.append("no-AA")
        if s.get("fixed_point"):
            extra.append("fixed-point")
        if s.get("gradual"):
            extra.append(gradual_text(s["gradual"]))
        return f"{s['method']}{'(' + ','.join(extra) + ')' if extra else ''}->{w}"
    if s["op"] == "model":
        return f"{s['model']}->{w if w else 'native'}"
    if s["op"] == "xbr":
        return f"xBR x{s['scale']}->{w if w else 'native'}"
    if s["op"] == "edi":
        return f"{s['method']} x{s['scale']}->{w if w else 'native'}"
    if s["op"] == "slice":
        from .recipe import slice_text
        return slice_text(s)
    if s["op"] == "chroma":
        up = s.get("up", "nearest")
        return f"chroma {s.get('mode', '420')} ({s.get('matrix', '601')}" + (f", {up})" if up != "nearest" else ")")
    if s["op"] == "colour":
        from .recolour import describe
        return "colour: " + describe(s)
    if s["op"] == "rotate":
        return f"turn {s['angle']:g}" + ("" if s.get("resample", "bicubic") == "bicubic" else f" ({s['resample']})")
    if s["op"] == "mirror":
        return "mirror " + ("left-right" if s.get("axis", "x") == "x" else "top-bottom")
    if s["op"] == "compress":
        from .compress import describe
        return describe(s)
    if s["op"] == "enhance":
        from .enhance import describe as enhance_describe
        return enhance_describe(s)
    if s["op"] == "vsr":
        mem = s.get("memory", 1)
        how = ("each frame alone" if mem == 1 else
               f"memory {mem} frames, {s.get('direction', 'both')}, {s.get('order', 'normal')} order, "
               f"flow x{s.get('flow', 1.0)}")
        return f"{s.get('model', 'basicvsr-reds4')} x4 ({how})"
    if s["op"] == "video":
        if s["mode"] == "fields":
            return f"fields {s.get('field', 'alternate')} ({s.get('rebuild', 'linear')})"
        return f"squash {s.get('axis', 'x')} x{s['factor']} ({s.get('down', 'area')}/{s.get('up', 'bicubic')})"
    if s["op"] == "irn":
        v = {"plus": "IRN+", "finetune": "IRN-finetune"}.get(s.get("variant", "standard"), "IRN")
        return f"{v} {s['direction']} x{s['scale']}->{w if w else 'native'}"
    return f"{s['op']}->{w}"


def placement(models, device: torch.device, precision: str, step: dict, w: int, h: int,
              ow: int | None = None, oh: int | None = None) -> dict | None:
    """Where a step runs (_placement), and "slow": why, when the speed tests
    timed it over speedsummary.PULL_MS a frame at this size (or estimate so)
    or their summary flagged it as stupidly slow (speedsummary.outliers).
    Only a warning on the Build page: nothing stops it running."""
    got = _placement(models, device, precision, step, w, h, ow, oh)
    if got is None or getattr(models, "weights_dir", None) is None:
        return got
    from . import speedsummary
    from .models import engines as eng
    op = step.get("op")
    key = (f"model|{step.get('model')}|{eng.model_class(h, w)}" if op == "model"
           else eng.step_class(step, w, h, ow, oh) if ow is not None else None)
    coreml = Path(models.weights_dir) / "coreml"
    timed = (f"model|{step.get('model')}" if op == "model" else key)   # frametimes.json's key
    over = speedsummary.too_slow(coreml / "frametimes.json", timed, w, h) if timed else None
    why = over or (speedsummary.flag(coreml / "outliers.json", key) if key else None)   # a warning only
    return {**got, "slow": why} if why else got


def _placement(models, device: torch.device, precision: str, step: dict, w: int, h: int,
               ow: int | None = None, oh: int | None = None) -> dict | None:
    """Where a step runs, for the GUI: {"where": "ne" | "gpu" | "cpu" | "full" |
    "first", "label", "why"}. AI steps: models.engines.planned (from what
    earlier runs timed). The rest are fixed by the tool: PyTorch steps run on
    this device, the compiled C filters and the codecs on the CPU."""
    op = step.get("op")
    if op in ("model", "irn", "vsr"):
        from .models.engines import planned
        return planned(models, device, precision, step, w, h)
    here = "GPU" if device.type in ("mps", "cuda") else "CPU"
    gpu = {"where": "gpu" if here == "GPU" else "cpu", "label": here,
           "why": "PyTorch on the GPU" if here == "GPU" else "PyTorch on the CPU (no GPU here)"}
    from .nesteps import movable
    from .models import engines as eng
    if movable(step) and here == "GPU" and eng.can_pick(device) and getattr(models, "weights_dir", None):
        if w * h > eng.MAX_PIXELS:
            return {**gpu, "why": f"PyTorch on the GPU: frames over a megapixel ({w}×{h}) stay off the Neural Engine"}
        got = eng._remembered(Path(models.weights_dir) / "coreml" / "engines.json",
                              f"step:{json.dumps(step, sort_keys=True)}|{w}x{h}|", eng._versions(device))
        if got == "coreml-ne":
            return {"where": "ne", "label": "Neural Engine",
                    "why": f"an earlier pass timed it at {w}×{h}: as fast or faster on the Neural Engine, so it moved "
                           "there to free the GPU (its values can come out a level apart)"}
        if got == "torch":
            return {**gpu, "why": f"an earlier pass timed it at {w}×{h}: faster on the GPU, or the Neural "
                                  "Engine couldn't run it"}
        if ow is not None:
            test = eng.tool_choice(Path(models.weights_dir) / "coreml", eng.step_class(step, w, h, ow, oh), device)
            if test == "ne":
                return {"where": "ne", "label": "Neural Engine",
                        "why": "the speed test chose the Neural Engine for this tool (its values can come out a level apart)"}
            if test == "gpu":
                return {**gpu, "why": "the speed test chose the GPU for this tool"}
        return {"where": "first", "label": "GPU, timed on first run",
                "why": f"not run at {w}×{h} yet: the first pass times it on the GPU and the Neural Engine, and moves it "
                       "if the Neural Engine is as fast or faster"}
    cpu = lambda why: {"where": "cpu", "label": "CPU", "why": why}   # noqa: E731
    if op == "edi" and step.get("method") in ("eedi2", "nnedi3"):
        return cpu(f"the {step['method'].upper()} filter itself (compiled C), on the CPU, on 8-bit codes")
    if op == "edi" and step.get("method") == "hqx":
        return cpu("the hqx C library, on the CPU")
    if op == "edi" and step.get("method") in ("vt-fast", "vt-best"):
        return {"where": "ne", "label": "Apple VideoToolbox",
                "why": "Apple's own machine-learning upscaler, in macOS: macOS decides where it runs (normally the "
                       "Neural Engine); frames go to it as 8-bit codes"}
    if op == "edi" and step.get("method") == "metalfx":
        return {"where": "gpu", "label": "GPU (MetalFX)", "why": "Apple's MetalFX spatial upscaler, on the GPU, on 8-bit codes"}
    if op == "compress":
        at = " (the resizes to and from its size on the " + here + ")" if step.get("at") else ""
        return cpu("the format's own encoder and decoder (Pillow or ffmpeg), on the CPU" + at)
    if op == "enhance":
        return cpu("ffmpeg's filter, on the CPU")
    return gpu

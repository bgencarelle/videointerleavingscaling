"""Sharpen, soften and edge enhancement as a step (the size never changes).

Modes
  edge     edge enhancement as TVs, VCRs, camcorders and DVD mastering did it:
           an unsharp mask on the brightness only, by default across the
           scan lines only (analog video was processed line by line), so it
           leaves light and dark halos beside vertical edges. amount 1,
           radius 1.5 px
  unsharp  Photoshop's unsharp mask: each colour on its own, both ways.
           amount 0.5, radius 1 px, threshold 0 (differences smaller than
           the threshold, in 8-bit levels, are left alone)
  soften   a Gaussian blur mixed in: amount 0..1 (1 = all blur), radius 1 px
  cas      AMD's contrast-adaptive sharpening (FidelityFX CAS): sharpens
           soft areas more and strong edges less, so it rings less. amount
           0..1 (0.5)

edge, unsharp and soften take "axis" (both, x = across only, y = down only)
and "channels" (luma = brightness only, rgb = each colour). Everything works
on the stored values, frame by frame, on the GPU.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MODES = ("edge", "unsharp", "soften", "cas")
DEFAULTS = {
    "edge": {"amount": 1.0, "radius": 1.5, "threshold": 0, "axis": "x", "channels": "luma"},
    "unsharp": {"amount": 0.5, "radius": 1.0, "threshold": 0, "axis": "both", "channels": "rgb"},
    "soften": {"amount": 1.0, "radius": 1.0, "axis": "both", "channels": "rgb"},
    "cas": {"amount": 0.5, "channels": "rgb"},
}
KEYS = {m: set(d) for m, d in DEFAULTS.items()}
LUMA = (0.299, 0.587, 0.114)   # BT.601, as video did


def _gauss(sigma: float, device, dtype) -> torch.Tensor:
    half = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-half, half + 1, device=device, dtype=dtype)
    k = torch.exp(-t * t / (2 * sigma * sigma))
    return k / k.sum()


def blur(x: torch.Tensor, sigma: float, axis: str = "both") -> torch.Tensor:
    """Gaussian blur of (N, C, H, W), edges repeated."""
    k = _gauss(sigma, x.device, x.dtype)
    h = k.numel() // 2
    c = x.shape[1]
    if axis in ("both", "x"):
        w = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
        x = F.conv2d(F.pad(x, (h, h, 0, 0), mode="replicate"), w, groups=c)
    if axis in ("both", "y"):
        w = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
        x = F.conv2d(F.pad(x, (0, 0, h, h), mode="replicate"), w, groups=c)
    return x


def _unsharp(x: torch.Tensor, amount: float, radius: float, threshold: int, axis: str, channels: str) -> torch.Tensor:
    src = (x * torch.tensor(LUMA, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)).sum(1, keepdim=True) \
        if channels == "luma" else x
    detail = src - blur(src, radius, axis)
    if threshold:
        detail = torch.where(detail.abs() * 255 >= threshold, detail, torch.zeros_like(detail))
    return x + amount * detail          # luma: the same change in every colour


def _cas(x: torch.Tensor, amount: float, channels: str) -> torch.Tensor:
    """FidelityFX CAS (no scaling): the cross of 4 neighbours weighted by
    how much room the pixel's 3x3 neighbourhood leaves before clipping."""
    src = (x * torch.tensor(LUMA, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)).sum(1, keepdim=True) \
        if channels == "luma" else x
    p = F.pad(src, (1, 1, 1, 1), mode="replicate")
    H, W = src.shape[-2:]
    at = lambda dy, dx: p[..., 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]   # noqa: E731
    n, s_, e, w_, c = at(-1, 0), at(1, 0), at(0, 1), at(0, -1), at(0, 0)
    ring = [at(-1, -1), at(-1, 1), at(1, -1), at(1, 1)]
    mn = torch.minimum(torch.minimum(torch.minimum(n, s_), torch.minimum(e, w_)), c)
    mx = torch.maximum(torch.maximum(torch.maximum(n, s_), torch.maximum(e, w_)), c)
    mn2 = torch.minimum(mn, torch.minimum(torch.minimum(ring[0], ring[1]), torch.minimum(ring[2], ring[3])))
    mx2 = torch.maximum(mx, torch.maximum(torch.maximum(ring[0], ring[1]), torch.maximum(ring[2], ring[3])))
    mn, mx = mn + mn2, mx + mx2                                # as CAS: cross + box
    amp = torch.sqrt((torch.minimum(mn, 2 - mx) / mx.clamp_min(1e-5)).clamp(0, 1))
    peak = -1 / (8 - 3 * amount)                               # amount 0 -> -1/8, 1 -> -1/5
    wgt = amp * peak
    out = (wgt * (n + s_ + e + w_) + c) / (1 + 4 * wgt)
    return x + (out - src) if channels == "luma" else out


def enhance(x: torch.Tensor, step: dict) -> torch.Tensor:
    """(N, 3, H, W) in 0..1 -> the same, sharpened, softened or edge-enhanced."""
    mode = step.get("mode", "edge")
    d = {**DEFAULTS[mode], **{k: v for k, v in step.items() if k in KEYS[mode]}}
    if mode == "cas":
        y = _cas(x, float(d["amount"]), d["channels"])
    elif mode == "soften":
        y = x + float(d["amount"]) * (blur(x, float(d["radius"]), d["axis"]) - x) if d["channels"] == "rgb" \
            else _unsharp(x, -float(d["amount"]), float(d["radius"]), 0, d["axis"], "luma")
    else:
        y = _unsharp(x, float(d["amount"]), float(d["radius"]), int(d["threshold"]), d["axis"], d["channels"])
    return y.clamp(0, 1)


def validate(s: dict, where: str) -> None:
    from .recipe import RecipeError
    mode = s.get("mode", "edge")
    if mode not in MODES:
        raise RecipeError(f"{where}: enhance mode must be one of {', '.join(MODES)}")
    extra = set(s) - {"op", "mode"} - KEYS[mode]
    if extra:
        raise RecipeError(f"{where}: {mode} doesn't take {', '.join(sorted(extra))}")
    num = lambda k, lo, hi: (lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi)(s.get(k, DEFAULTS[mode][k]))  # noqa: E731
    lo_hi = {"edge": (0, 5), "unsharp": (0, 5), "soften": (0, 1), "cas": (0, 1)}[mode]
    if not num("amount", *lo_hi):
        raise RecipeError(f"{where}: {mode} amount must be {lo_hi[0]} to {lo_hi[1]}")
    if "radius" in KEYS[mode] and not num("radius", 0.3, 10):
        raise RecipeError(f"{where}: radius must be 0.3 to 10 pixels")
    if "threshold" in KEYS[mode]:
        t = s.get("threshold", 0)
        if not isinstance(t, int) or isinstance(t, bool) or not 0 <= t <= 64:
            raise RecipeError(f"{where}: threshold must be a whole number of levels, 0 to 64")
    if "axis" in KEYS[mode] and s.get("axis", DEFAULTS[mode]["axis"]) not in ("both", "x", "y"):
        raise RecipeError(f"{where}: axis must be both, x (across) or y (down)")
    if s.get("channels", DEFAULTS[mode]["channels"]) not in ("luma", "rgb"):
        raise RecipeError(f"{where}: channels must be luma or rgb")
    if "width" in s:
        raise RecipeError(f"{where}: this step keeps the size, so it takes no width")


def _changed(s: dict) -> dict:
    mode = s.get("mode", "edge")
    return {k: s[k] for k in sorted(KEYS[mode]) if k in s and s[k] != DEFAULTS[mode][k]}


def describe(s: dict) -> str:
    mode = s.get("mode", "edge")
    name = {"edge": "edge enhance", "unsharp": "unsharp mask", "soften": "soften", "cas": "CAS sharpen"}[mode]
    d = {**DEFAULTS[mode], **{k: v for k, v in s.items() if k in KEYS[mode]}}
    out = f"{name} {d['amount']:g}"
    if "radius" in d:
        out += f" r{d['radius']:g}"
    if d.get("threshold"):
        out += f" t{d['threshold']}"
    if d.get("axis", "both") != "both":
        out += " across" if d["axis"] == "x" else " down"
    if mode != "cas" and d["channels"] != DEFAULTS[mode]["channels"]:
        out += " " + d["channels"]
    return out


def slug(s: dict) -> str:
    mode = s.get("mode", "edge")
    short = {"edge": "ee", "unsharp": "usm", "soften": "soft", "cas": "cas"}[mode]
    abbr = {"amount": "a", "radius": "r", "threshold": "t", "axis": "", "channels": ""}
    parts = [f"{abbr[k]}{v:g}" if isinstance(v, (int, float)) else str(v) for k, v in _changed(s).items()]
    return short + "".join(parts).replace(".", "p")

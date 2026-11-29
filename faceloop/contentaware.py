"""Content-aware downscaling: perceptual downscaling. Works on (N,3,H,W)
float frames on any device, frames independent. (Kopf's content-adaptive
downscaling was here; it was removed as thousands of times slower than
perceptual or DPID.)

perceptual   Öztireli & Gross, "Perceptually Based Downscaling of Images",
             SIGGRAPH 2015, Algorithm 1 (appendix B). For whole-number
             factors it is exactly their algorithm; other factors use the
             same box (area) average for its first two lines.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ===================================================================== perceptual
def perceptual(x: torch.Tensor, width: int, height: int, area, patch: int = 2, eps: float = 1e-6) -> torch.Tensor:
    """x: (N,C,H,W) in the light the caller chose. area(t, w, h) is a box
    (area) downscale. patch is sqrt(np) in the paper (2 = their np = 4)."""
    L = area(x, width, height)
    L2 = area(x * x, width, height)
    if height < patch or width < patch:
        return L
    valid = lambda t: F.avg_pool2d(t, patch, stride=1)                       # convValid
    full = lambda t: F.avg_pool2d(F.pad(t, (patch - 1,) * 4), patch, stride=1)  # convFull, zero padded
    M = valid(L)
    Sl = valid(L * L) - M * M
    Sh = valid(L2) - M * M
    R = torch.sqrt(Sh.clamp(min=0) / Sl.clamp(min=eps))
    R = torch.where(Sl < eps, torch.zeros_like(R), R)
    N = full(torch.ones_like(M))
    T = full(R * M)
    Mf = full(M)
    Rf = full(R)
    return (Mf + Rf * L - T) / N

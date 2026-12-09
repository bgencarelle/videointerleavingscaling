"""Colour-resolution (chroma subsampling) step, as video codecs do it.

RGB (stored values) -> Y'CbCr (BT.601 or BT.709, full range, 8-bit), colour
made smaller, then brought back, -> RGB. Brightness (Y') keeps full
resolution. The frame size does not change.

How the colour is brought back (`up`):
  nearest   each block repeats its colour (blocky colour edges; the default,
            as before)
  bilinear  blended between block centres, as players and JPEG decoders do
            (the colour sits in the middle of each block)
  cosited   MPEG-2 / H.264 / HEVC's usual siting: across, the colour samples
            sit on the first column of each block (made with a tent filter
            around it, as encoders do) and are blended between; down, block
            centres as bilinear

Edges that don't fill a whole block are padded by repeating the last
row/column, as encoders do.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# mode -> (block width, block height)
MODES = {
    "422": (2, 1),
    "420": (2, 2),
    "411": (4, 1),   # DV NTSC
    "410": (4, 4),   # YUV9 (Indeo, Cinepak era)
}
MATRICES = {"601": (0.299, 0.114), "709": (0.2126, 0.0722)}  # (Kr, Kb)
UPS = ("nearest", "bilinear", "cosited")


def _q8(t):
    return torch.round(t * 255.0) / 255.0


@torch.no_grad()
def _tent_across(c: torch.Tensor, bw: int) -> torch.Tensor:
    """(N, C, H, W), W a multiple of bw -> (N, C, H, W / bw): samples on
    columns 0, bw, 2 bw ..., each a tent-weighted average of the bw - 1
    columns either side (1 2 1 for 2), edges repeated."""
    if bw == 1:
        return c
    k = torch.cat([torch.arange(1, bw + 1), torch.arange(bw - 1, 0, -1)]).to(c)
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(c.shape[1], 1, 1, 1)
    return F.conv2d(F.pad(c, (bw - 1, bw - 1, 0, 0), mode="replicate"), k, stride=(1, bw), groups=c.shape[1])[..., :c.shape[-1] // bw]


def _blend_across(c: torch.Tensor, bw: int, w: int) -> torch.Tensor:
    """Samples on columns 0, bw, 2 bw ... -> w columns, blended linearly
    between them (past the last one it repeats)."""
    m = c.shape[-1]
    xs = torch.arange(w, device=c.device)
    i0 = (xs // bw).clamp(max=m - 1)
    i1 = (i0 + 1).clamp(max=m - 1)
    t = ((xs % bw).to(c.dtype) / bw)
    return c[..., i0] * (1 - t) + c[..., i1] * t


def subsample(x: torch.Tensor, mode: str = "420", matrix: str = "601", up: str = "nearest") -> torch.Tensor:
    if mode not in MODES:
        raise ValueError(f"chroma mode must be one of {sorted(MODES)}")
    if matrix not in MATRICES:
        raise ValueError(f"matrix must be one of {sorted(MATRICES)}")
    if up not in UPS:
        raise ValueError(f"chroma up must be one of {', '.join(UPS)}")
    bw, bh = MODES[mode]
    kr, kb = MATRICES[matrix]
    kg = 1.0 - kr - kb
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = kr * r + kg * g + kb * b
    cb = (b - y) / (2 * (1 - kb)) + 0.5
    cr = (r - y) / (2 * (1 - kr)) + 0.5
    y, cb, cr = _q8(y), _q8(cb), _q8(cr)

    n, _, h, w = x.shape
    ph, pw = (-h) % bh, (-w) % bw
    chroma = torch.cat([cb, cr], 1)
    if ph or pw:
        chroma = F.pad(chroma, (0, pw, 0, ph), mode="replicate")
    H, W = chroma.shape[-2:]
    if up == "cosited":
        small = _q8(F.avg_pool2d(_tent_across(chroma, bw), (bh, 1)))
        tall = F.interpolate(small, size=(H, small.shape[-1]), mode="bilinear", align_corners=False) if bh > 1 else small
        back = _blend_across(tall, bw, W)[..., :h, :w]
    else:
        small = _q8(F.avg_pool2d(chroma, (bh, bw)))
        if up == "bilinear":
            back = F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False)[..., :h, :w]
        else:
            back = small.repeat_interleave(bh, 2).repeat_interleave(bw, 3)[..., :h, :w]
    cb, cr = back[:, 0:1] - 0.5, back[:, 1:2] - 0.5

    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / kg
    return torch.cat([r, g, b], 1).clamp(0, 1)

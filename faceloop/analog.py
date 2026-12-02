"""Composite video and levels/gamma mismatches as steps (the size never
changes, the picture stays in place).

Composite (op "composite"): the frame is laid on a TV raster (by default the
standard's active picture: NTSC 768 samples x 480 lines at four times the
colour subcarrier, PAL 948 x 576), encoded into one composite signal exactly
as the standard defines it, decoded the way TV sets and capture cards did, and
laid back on the frame.

  encode  Y'UV (BT.601 weights); NTSC: I and Q limited to 1.3 and 0.4 MHz
          (FCC), Y to 4.2 MHz; PAL: U and V to 1.3 MHz, Y to 5 MHz.
          Chroma on the subcarrier (NTSC 315/88 MHz, phase turning 180
          degrees line to line; PAL 4.43361875 MHz, 270 degrees, V switched
          every line), added to Y.
  decode  notch: a band filter at the subcarrier splits luma and chroma
          (cheap sets: soft picture, dot crawl, rainbows on fine stripes);
          comb: lines a half (NTSC, 1 line) or a whole (PAL, 2 lines)
          subcarrier turn apart are added and subtracted (better sets and
          capture cards: sharper, vertical colour smear, hanging dots).
          PAL's comb decoder also averages the colour of two lines (the PAL
          delay line). Chroma demodulated and limited to 1.3 MHz.

The subcarrier's phase also turns from frame to frame; here it follows the
cycle, so the dots crawl cycle by cycle (every frame the same within one).
No noise, tape or circuit faults are added: only what the signal format and
the decoder design themselves do.

Levels (op "levels"): what went wrong between 80s/90s video and computers.
  stretch   video levels (16-235) expanded to full range twice: blacks crush,
            whites blow, colour saturates
  squeeze   full range squeezed into video levels without being expanded
            back: washed-out greys, weaker colour
  mac_on_pc a picture made on a Mac (gamma 1.8) shown on a PC (2.2): darker
  pc_on_mac the other way: lighter
Exact arithmetic (Y'CbCr per BT.601 for the levels).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

STANDARDS = {
    # fsc MHz, active samples, active lines, per-line phase turn (cycles), luma MHz, chroma bands MHz
    "ntsc": (315 / 88, 768, 480, 0.5, 4.2, (1.3, 0.4)),
    "pal": (4.43361875, 948, 576, 0.75, 5.0, (1.3, 1.3)),
}
DECODERS = ("notch", "comb")
MISMATCHES = ("stretch", "squeeze", "mac_on_pc", "pc_on_mac")


def _lowpass(fc: float, fs: float, device, dtype) -> torch.Tensor:
    """A symmetric windowed-sinc low-pass (zero phase: nothing moves)."""
    half = min(127, max(8, int(math.ceil(2.5 * fs / fc))))
    t = torch.arange(-half, half + 1, device=device, dtype=torch.float64)
    h = torch.where(t == 0, torch.tensor(2 * fc / fs, dtype=torch.float64, device=device),
                    torch.sin(2 * math.pi * fc / fs * t) / (math.pi * t))
    w = 0.5 + 0.5 * torch.cos(math.pi * t / (half + 1))   # Hann
    h = h * w
    return (h / h.sum()).to(dtype)


def _filt(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Filter (..., S) along S with edges repeated."""
    shp = x.shape
    h = k.numel() // 2
    y = F.conv1d(F.pad(x.reshape(-1, 1, shp[-1]), (h, h), mode="replicate"), k.view(1, 1, -1))
    return y.reshape(shp)


def _bandpass(fsc: float, bw: float, fs: float, device, dtype) -> torch.Tensor:
    a, b = _lowpass(fsc + bw, fs, device, dtype), _lowpass(fsc - bw, fs, device, dtype)
    n = max(a.numel(), b.numel())
    pad = lambda k: F.pad(k, ((n - k.numel()) // 2, (n - k.numel()) // 2))   # noqa: E731
    return pad(a) - pad(b)


def encode_decode(img: torch.Tensor, standard: str, decoder: str, frame_phase: int = 0) -> torch.Tensor:
    """(N, 3, L, S) on the raster -> the same after composite and back."""
    fsc, _, _, turn, ybw, (b1, b2) = STANDARDS[standard]
    fs = 4 * fsc
    dev, dt = img.device, img.dtype
    R, G, B = img[:, 0], img[:, 1], img[:, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    U, V = 0.492 * (B - Y), 0.877 * (R - Y)
    if standard == "ntsc":   # I and Q: U/V turned 33 degrees, each with its own band
        c, s = math.cos(math.radians(33)), math.sin(math.radians(33))
        I, Q = -U * s + V * c, U * c + V * s
        I, Q = _filt(I, _lowpass(b1, fs, dev, dt)), _filt(Q, _lowpass(b2, fs, dev, dt))
        U, V = -I * s + Q * c, I * c + Q * s
    else:
        U, V = _filt(U, _lowpass(b1, fs, dev, dt)), _filt(V, _lowpass(b2, fs, dev, dt))
    Y = _filt(Y, _lowpass(ybw, fs, dev, dt))
    L, S = Y.shape[-2:]
    k = torch.arange(S, device=dev, dtype=dt)
    n = torch.arange(L, device=dev, dtype=dt)[:, None]
    phi = math.pi / 2 * k[None, :] + 2 * math.pi * turn * n + math.pi * (frame_phase % 2)
    sw = torch.ones_like(n) if standard == "ntsc" else (1 - 2 * (torch.arange(L, device=dev) % 2)).to(dt)[:, None]
    comp = Y + U * torch.sin(phi) + sw * V * torch.cos(phi)

    bp = _bandpass(fsc, 1.3, fs, dev, dt)
    C = _filt(comp, bp)
    if decoder == "comb" and L > 2:
        d = 1 if standard == "ntsc" else 2      # lines whose subcarrier is half a turn apart
        prev = torch.cat([comp[..., :d, :], comp[..., :-d, :]], -2)
        Cc = _filt((comp - prev) / 2, bp)
        C = torch.cat([C[..., :d, :], Cc[..., d:, :]], -2)
    Yd = comp - C
    lp = _lowpass(1.3, fs, dev, dt)
    Ud = _filt(2 * C * torch.sin(phi), lp)
    Vd = _filt(2 * C * torch.cos(phi), lp) * sw
    if standard == "pal" and decoder == "comb":   # the PAL delay line: colour averaged over two lines
        Ud = (Ud + torch.cat([Ud[..., :1, :], Ud[..., :-1, :]], -2)) / 2
        Vd = (Vd + torch.cat([Vd[..., :1, :], Vd[..., :-1, :]], -2)) / 2
    Rr = Yd + 1.140 * Vd
    Gr = Yd - 0.395 * Ud - 0.581 * Vd
    Br = Yd + 2.032 * Ud
    return torch.stack([Rr, Gr, Br], 1)


def composite(x: torch.Tensor, resize, step: dict, cycle: int = 0) -> torch.Tensor:
    """(N, 3, H, W) in 0..1; resize(t, w, h) lays it on the raster and back."""
    standard = step.get("standard", "ntsc")
    _, S, L, *_ = STANDARDS[standard]
    H, W = x.shape[-2:]
    lines = L if step.get("lines", "standard") == "standard" else H
    r = resize(x, S, lines)
    y = encode_decode(r.double(), standard, step.get("decoder", "notch"), cycle).to(x.dtype)
    return resize(y, W, H).clamp(0, 1)


LUMA = (0.299, 0.587, 0.114)


def levels(x: torch.Tensor, step: dict) -> torch.Tensor:
    m = step.get("mismatch", "stretch")
    if m in ("mac_on_pc", "pc_on_mac"):
        g = 2.2 / 1.8 if m == "mac_on_pc" else 1.8 / 2.2
        return x.clamp(0, 1) ** g
    R, G, B = x[:, 0], x[:, 1], x[:, 2]
    Y = LUMA[0] * R + LUMA[1] * G + LUMA[2] * B
    Cb, Cr = (B - Y) / 1.772, (R - Y) / 1.402
    if m == "stretch":   # 16..235 -> 0..255 (and chroma 16..240 -> 0..255) once too often
        Y, Cb, Cr = (Y - 16 / 255) * 255 / 219, Cb * 255 / 224, Cr * 255 / 224
    else:                # 0..255 -> 16..235, never expanded back
        Y, Cb, Cr = 16 / 255 + Y * 219 / 255, Cb * 224 / 255, Cr * 224 / 255
    R2, B2 = Y + 1.402 * Cr, Y + 1.772 * Cb
    G2 = (Y - LUMA[0] * R2 - LUMA[2] * B2) / LUMA[1]
    return torch.stack([R2, G2, B2], 1).clamp(0, 1)


def validate(s: dict, where: str) -> None:
    from .recipe import RecipeError
    if s["op"] == "composite":
        if s.get("standard", "ntsc") not in STANDARDS:
            raise RecipeError(f"{where}: composite standard must be ntsc or pal")
        if s.get("decoder", "notch") not in DECODERS:
            raise RecipeError(f"{where}: composite decoder must be notch or comb")
        if s.get("lines", "standard") not in ("standard", "frame"):
            raise RecipeError(f"{where}: composite lines must be standard or frame")
        extra = set(s) - {"op", "standard", "decoder", "lines"}
    else:
        if s.get("mismatch", "stretch") not in MISMATCHES:
            raise RecipeError(f"{where}: levels mismatch must be one of {', '.join(MISMATCHES)}")
        extra = set(s) - {"op", "mismatch"}
    if extra:
        raise RecipeError(f"{where}: this step doesn't take {', '.join(sorted(extra))}")


def describe(s: dict) -> str:
    if s["op"] == "composite":
        return (f"composite {s.get('standard', 'ntsc').upper()} {s.get('decoder', 'notch')}"
                + ("" if s.get("lines", "standard") == "standard" else " frame lines"))
    return {"stretch": "levels stretched", "squeeze": "levels squeezed", "mac_on_pc": "Mac gamma on a PC",
            "pc_on_mac": "PC gamma on a Mac"}[s.get("mismatch", "stretch")]


def slug(s: dict) -> str:
    if s["op"] == "composite":
        return ("cvbs" + s.get("standard", "ntsc") + ("" if s.get("decoder", "notch") == "notch" else "comb")
                + ("" if s.get("lines", "standard") == "standard" else "fl"))
    return "lvl" + {"stretch": "str", "squeeze": "sqz", "mac_on_pc": "mac", "pc_on_mac": "pc"}[s.get("mismatch", "stretch")]

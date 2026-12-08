"""Colour conversions: the steps after one work on the converted picture,
and at the end of the part (lead-in, each cycle, the finish) it is converted
back, like turns and mirrors. An AI step on a negative, on swapped channels or
on a picture's YCbCr shown as RGB makes its mistakes in that colour, and the
mistakes come back in another one. "undo": false keeps the conversion.

All work on the stored values (sRGB-encoded 0..1), frames (N,3,H,W).
Values pushed out of 0..1 (a hue turn, the wrong matrix) are clipped by the
rounding after the step, so those don't come back exactly.

    negative        1 - every channel
    invert_luma     brightness flipped, colour kept (BT.601 luma)
    invert_channel  1 - one channel ("channel": r, g or b)
    swap            channels reordered ("order": e.g. "bgr", "gbr")
    hue             colour turned around the grey axis ("angle", degrees)
    yuv             YCbCr (BT.601, full range) shown as RGB
    lab             CIELAB (D65) shown as RGB: L, a, b scaled to 0..1
    hsv             hue, saturation, value shown as RGB
    601_as_709      made as BT.601 YCbCr, read back as BT.709 (and the
    709_as_601      other way): the colour shift of a mismatched player
"""
from __future__ import annotations

import math

import torch

MODES = ("negative", "invert_luma", "invert_channel", "swap", "hue", "yuv", "lab", "hsv",
         "601_as_709", "709_as_601")
ORDERS = ("rbg", "grb", "gbr", "brg", "bgr")
CHANNELS = ("r", "g", "b")
_KR = {"601": (0.299, 0.114), "709": (0.2126, 0.0722)}


def validate(s: dict, where: str) -> None:
    from .recipe import RecipeError
    m = s.get("mode")
    if m not in MODES:
        raise RecipeError(f"{where}: colour mode must be one of {list(MODES)}")
    allowed = {"op", "mode", "undo"} | {"invert_channel": {"channel"}, "swap": {"order"}, "hue": {"angle"}}.get(m, set())
    if set(s) - allowed:
        raise RecipeError(f"{where}: colour {m} doesn't take {sorted(set(s) - allowed)}")
    if m == "invert_channel" and s.get("channel", "r") not in CHANNELS:
        raise RecipeError(f"{where}: channel must be r, g or b")
    if m == "swap" and s.get("order", "bgr") not in ORDERS:
        raise RecipeError(f"{where}: order must be one of {list(ORDERS)}")
    if m == "hue" and not isinstance(s.get("angle", 180), (int, float)):
        raise RecipeError(f"{where}: hue angle is degrees")
    if not isinstance(s.get("undo", True), bool):
        raise RecipeError(f"{where}: undo is true or false")


def describe(s: dict) -> str:
    m = s["mode"]
    t = {"negative": "negative", "invert_luma": "invert brightness",
         "invert_channel": f"invert {s.get('channel', 'r').upper()}",
         "swap": f"RGB as {s.get('order', 'bgr').upper()}", "hue": f"hue {s.get('angle', 180):g}°",
         "yuv": "YCbCr as RGB", "lab": "Lab as RGB", "hsv": "HSV as RGB",
         "601_as_709": "601 read as 709", "709_as_601": "709 read as 601"}[m]
    return t + ("" if s.get("undo", True) else " (kept)")


def slug(s: dict) -> str:
    m = s["mode"]
    t = {"negative": "neg", "invert_luma": "invY", "invert_channel": "inv" + s.get("channel", "r").upper(),
         "swap": s.get("order", "bgr"), "hue": f"hue{s.get('angle', 180):g}", "yuv": "asYUV", "lab": "asLab",
         "hsv": "asHSV", "601_as_709": "601as709", "709_as_601": "709as601"}[m]
    return "k" + t + ("" if s.get("undo", True) else "K")


def apply(x: torch.Tensor, s: dict, back: bool = False) -> torch.Tensor:
    """The conversion (back=False) or its inverse (back=True)."""
    m = s["mode"]
    if m == "negative":
        return 1.0 - x
    if m == "invert_luma":
        y = _luma(x, "601")
        return x + (1.0 - 2.0 * y)
    if m == "invert_channel":
        i = CHANNELS.index(s.get("channel", "r"))
        x = x.clone()
        x[:, i] = 1.0 - x[:, i]
        return x
    if m == "swap":
        perm = ["rgb".index(c) for c in s.get("order", "bgr")]
        if back:
            perm = [perm.index(i) for i in range(3)]
        return x[:, perm]
    if m == "hue":
        a = math.radians(float(s.get("angle", 180))) * (-1 if back else 1)
        y, cb, cr = _to_ycc(x, "601")
        c, sn = math.cos(a), math.sin(a)
        return _from_ycc(y, c * cb - sn * cr, sn * cb + c * cr, "601")
    if m == "yuv":
        if back:
            return _from_ycc(x[:, 0:1], x[:, 1:2] - 0.5, x[:, 2:3] - 0.5, "601")
        y, cb, cr = _to_ycc(x, "601")
        return torch.cat([y, cb + 0.5, cr + 0.5], 1)
    if m in ("601_as_709", "709_as_601"):
        a, b = ("601", "709") if m == "601_as_709" else ("709", "601")
        if back:
            a, b = b, a
        return _from_ycc(*_to_ycc(x, a), b)
    if m == "hsv":
        return _from_hsv(x) if back else _to_hsv(x)
    if m == "lab":
        return _from_lab(x) if back else _to_lab(x)
    raise ValueError(m)


def _luma(x, mx):
    kr, kb = _KR[mx]
    return kr * x[:, 0:1] + (1 - kr - kb) * x[:, 1:2] + kb * x[:, 2:3]


def _to_ycc(x, mx):
    kr, kb = _KR[mx]
    y = _luma(x, mx)
    return y, (x[:, 2:3] - y) / (2 * (1 - kb)), (x[:, 0:1] - y) / (2 * (1 - kr))


def _from_ycc(y, cb, cr, mx):
    kr, kb = _KR[mx]
    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / (1 - kr - kb)
    return torch.cat([r, g, b], 1)


def _to_hsv(x):
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    v, _ = x.max(1)
    mn, _ = x.min(1)
    d = v - mn
    s = torch.where(v > 0, d / v.clamp_min(1e-12), torch.zeros_like(v))
    dd = d.clamp_min(1e-12)
    h = torch.where(v == r, ((g - b) / dd) % 6, torch.where(v == g, (b - r) / dd + 2, (r - g) / dd + 4))
    h = torch.where(d > 0, h / 6, torch.zeros_like(h))
    return torch.stack([h, s, v], 1)


def _from_hsv(x):
    h, s, v = x[:, 0] % 1.0 * 6, x[:, 1], x[:, 2]
    i = h.floor()
    f = h - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.long() % 6
    r = torch.stack([v, q, p, p, t, v], 0).gather(0, i[None])[0]
    g = torch.stack([t, v, v, q, p, p], 0).gather(0, i[None])[0]
    b = torch.stack([p, p, t, v, v, q], 0).gather(0, i[None])[0]
    return torch.stack([r, g, b], 1)


_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])
_MI = torch.linalg.inv(_M)
_WHITE = (0.95047, 1.0, 1.08883)


def _lin(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def _enc(x):
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(0) ** (1 / 2.4) - 0.055)


def _to_lab(x):
    xyz = torch.einsum("ij,njhw->nihw", _M.to(x), _lin(x))
    e = 216 / 24389
    f = [torch.where(t > e, t.clamp_min(0) ** (1 / 3), (24389 / 27 * t + 16) / 116)
         for t in (xyz[:, i] / _WHITE[i] for i in range(3))]
    L, a, b = 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])
    return torch.stack([L / 100, (a + 128) / 255, (b + 128) / 255], 1)


def _from_lab(x):
    L, a, b = x[:, 0] * 100, x[:, 1] * 255 - 128, x[:, 2] * 255 - 128
    fy = (L + 16) / 116
    fs = (fy + a / 500, fy, fy - b / 200)
    e = 6 / 29
    t = [torch.where(f > e, f ** 3, 3 * e * e * (f - 4 / 29)) * _WHITE[i] for i, f in enumerate(fs)]
    xyz = torch.stack(t, 1)
    rgb = torch.einsum("ij,njhw->nihw", _MI.to(x), xyz)
    return _enc(rgb)

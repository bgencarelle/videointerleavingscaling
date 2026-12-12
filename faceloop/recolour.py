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
    hue             colour turned around the grey axis ("angle", degrees),
                    in "space" ycc (YCbCr, the default), lab, oklab or yiq:
                    its colour plane spun, lightness left alone
    adjust          one channel ("channel" 0, 1, 2) of a "space" (SPACES)
                    scaled ("scale") and moved ("offset", in that channel's
                    0..1 as shown below), then back to RGB
    yuv             YCbCr (BT.601, full range) shown as RGB
    lab             CIELAB (D65) shown as RGB: L, a, b scaled to 0..1
    oklab           OKLab (more even than Lab) shown as RGB: L, a+0.4, b+0.4 over 0.8
    lch             CIE LCh shown as RGB: L/100, chroma/150, hue angle as 0..1
    oklch           OKLCh shown as RGB: L, chroma/0.4, hue angle as 0..1
    hsv             hue, saturation, value shown as RGB
    hsl             hue, saturation, lightness shown as RGB
    yiq             YIQ (NTSC) shown as RGB: Y, I and Q scaled to 0..1
    601_as_709      made as BT.601 YCbCr, read back as BT.709 (and the
    709_as_601      other way): the colour shift of a mismatched player

(CMY shown as RGB is the negative.)
"""
from __future__ import annotations

import math

import torch

MODES = ("negative", "invert_luma", "invert_channel", "swap", "hue", "adjust", "yuv", "lab", "oklab", "lch",
         "oklch", "hsv", "hsl", "yiq", "601_as_709", "709_as_601")
SPACES = ("rgb", "ycc", "lab", "oklab", "lch", "oklch", "hsv", "hsl", "yiq")   # adjust: where the channel is
HUE_SPACES = ("ycc", "lab", "oklab", "yiq")                                  # hue: whose colour plane turns
SPACE_CHANNELS = {"rgb": "RGB", "ycc": ("Y", "Cb", "Cr"), "lab": "Lab", "oklab": "Lab", "lch": "LCh",
                  "oklch": "LCh", "hsv": "HSV", "hsl": "HSL", "yiq": "YIQ"}
SPACE_NAME = {"rgb": "RGB", "ycc": "YCbCr", "lab": "Lab", "oklab": "OKLab", "lch": "LCh", "oklch": "OKLCh",
              "hsv": "HSV", "hsl": "HSL", "yiq": "YIQ"}
ADJUST = {"space": "lab", "channel": 0, "scale": 1.25, "offset": 0.0}
ORDERS = ("rbg", "grb", "gbr", "brg", "bgr")
CHANNELS = ("r", "g", "b")
_KR = {"601": (0.299, 0.114), "709": (0.2126, 0.0722)}


def validate(s: dict, where: str) -> None:
    from .recipe import RecipeError
    m = s.get("mode")
    if m not in MODES:
        raise RecipeError(f"{where}: colour mode must be one of {list(MODES)}")
    allowed = {"op", "mode", "undo", "ramp", "off"} | {"invert_channel": {"channel"}, "swap": {"order"}, "hue": {"angle", "space"},
                                                       "adjust": set(ADJUST)}.get(m, set())
    if set(s) - allowed:
        raise RecipeError(f"{where}: colour {m} doesn't take {sorted(set(s) - allowed)}")
    if m == "invert_channel" and s.get("channel", "r") not in CHANNELS:
        raise RecipeError(f"{where}: channel must be r, g or b")
    if m == "swap" and s.get("order", "bgr") not in ORDERS:
        raise RecipeError(f"{where}: order must be one of {list(ORDERS)}")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)   # noqa: E731
    if m == "hue" and not num(s.get("angle", 180)):
        raise RecipeError(f"{where}: hue angle is degrees")
    if m == "hue" and s.get("space", "ycc") not in HUE_SPACES:
        raise RecipeError(f"{where}: the hue turns in one of {', '.join(HUE_SPACES)}")
    if m == "adjust":
        g = lambda k: s.get(k, ADJUST[k])   # noqa: E731
        if g("space") not in SPACES:
            raise RecipeError(f"{where}: adjust works in one of {', '.join(SPACES)}")
        if g("channel") not in (0, 1, 2) or isinstance(g("channel"), bool):
            raise RecipeError(f"{where}: channel is 0, 1 or 2 (the first, second or third of {SPACE_NAME[g('space')]})")
        if not num(g("scale")) or not 0.01 <= abs(g("scale")) <= 100:
            raise RecipeError(f"{where}: scale is a number, 0.01 to 100 (or -0.01 to -100: flipped)")
        if not num(g("offset")) or abs(g("offset")) > 1:
            raise RecipeError(f"{where}: offset is -1 to 1 (the channel's whole range is 1)")
    if not isinstance(s.get("undo", True), bool):
        raise RecipeError(f"{where}: undo is true or false")


def describe(s: dict) -> str:
    m = s["mode"]
    t = {"negative": "negative", "invert_luma": "invert brightness",
         "invert_channel": f"invert {str(s.get('channel', 'r')).upper()}",
         "swap": f"RGB as {s.get('order', 'bgr').upper()}",
         "hue": f"hue {s.get('angle', 180):g}°" + ("" if s.get("space", "ycc") == "ycc" else f" in {SPACE_NAME[s['space']]}"),
         "adjust": _adjust_text(s),
         "yuv": "YCbCr as RGB", "lab": "Lab as RGB", "oklab": "OKLab as RGB", "lch": "LCh as RGB",
         "oklch": "OKLCh as RGB", "hsv": "HSV as RGB", "hsl": "HSL as RGB", "yiq": "YIQ as RGB",
         "601_as_709": "601 read as 709", "709_as_601": "709 read as 601"}[m]
    return t + ("" if s.get("undo", True) else " (kept)")


def _adjust_text(s: dict) -> str:
    g = lambda k: s.get(k, ADJUST[k])   # noqa: E731
    sp = g("space")
    ch = SPACE_CHANNELS[sp][g("channel")]
    parts = ([f"x{g('scale'):g}"] if g("scale") != 1 else []) + ([f"{g('offset'):+g}"] if g("offset") else [])
    return f"{SPACE_NAME[sp]} {ch} {' '.join(parts) or 'as is'}"


def slug(s: dict) -> str:
    m = s["mode"]
    if m == "adjust":
        g = lambda k: s.get(k, ADJUST[k])   # noqa: E731
        sp = g("space")
        t = (f"adj{sp}{SPACE_CHANNELS[sp][g('channel')]}" + (f"x{g('scale'):g}" if g("scale") != 1 else "")
             + (f"{g('offset'):+g}" if g("offset") else ""))
    else:
        t = {"negative": "neg", "invert_luma": "invY", "invert_channel": "inv" + s.get("channel", "r").upper(),
             "swap": s.get("order", "bgr"),
             "hue": f"hue{s.get('angle', 180):g}" + ("" if s.get("space", "ycc") == "ycc" else s["space"]),
             "yuv": "asYUV", "lab": "asLab", "oklab": "asOKLab", "lch": "asLCh", "oklch": "asOKLCh",
             "hsv": "asHSV", "hsl": "asHSL", "yiq": "asYIQ", "601_as_709": "601as709", "709_as_601": "709as601"}[m]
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
        c, sn = math.cos(a), math.sin(a)
        sp = s.get("space", "ycc")
        if sp == "ycc":
            y, cb, cr = _to_ycc(x, "601")
            return _from_ycc(y, c * cb - sn * cr, sn * cb + c * cr, "601")
        if sp == "yiq":
            t = _mat(x, _YIQ)
            i, q = t[:, 1:2], t[:, 2:3]
            return _mat(torch.cat([t[:, 0:1], c * i - sn * q, sn * i + c * q], 1), _YIQ_I)
        t = to_space(x, sp)   # lab, oklab: a and b scaled alike, around 0.5
        u, v = t[:, 1:2] - 0.5, t[:, 2:3] - 0.5
        return from_space(torch.cat([t[:, 0:1], c * u - sn * v + 0.5, sn * u + c * v + 0.5], 1), sp)
    if m == "adjust":
        g = lambda k: float(s.get(k, ADJUST[k]))   # noqa: E731
        sp, ch = s.get("space", ADJUST["space"]), int(s.get("channel", ADJUST["channel"]))
        t = to_space(x, sp).clone()
        t[:, ch] = (t[:, ch] - g("offset")) / g("scale") if back else t[:, ch] * g("scale") + g("offset")
        return from_space(t, sp)
    if m in ("oklab", "lch", "oklch", "hsl", "yiq"):
        return from_space(x, m) if back else to_space(x, m)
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


def to_space(x: torch.Tensor, sp: str) -> torch.Tensor:
    """RGB to `sp` (SPACES), each channel scaled to about 0..1 (as shown as RGB)."""
    if sp == "rgb":
        return x
    if sp == "ycc":
        y, cb, cr = _to_ycc(x, "601")
        return torch.cat([y, cb + 0.5, cr + 0.5], 1)
    if sp == "lab":
        return _to_lab(x)
    if sp == "hsv":
        return _to_hsv(x)
    if sp == "hsl":
        return _to_hsl(x)
    if sp == "yiq":
        t = _mat(x, _YIQ)
        return torch.cat([t[:, 0:1], t[:, 1:2] / (2 * _IQ[0]) + 0.5, t[:, 2:3] / (2 * _IQ[1]) + 0.5], 1)
    if sp == "oklab":
        L, a, b = _oklab(x)
        return torch.cat([L, (a + 0.4) / 0.8, (b + 0.4) / 0.8], 1)
    if sp in ("lch", "oklch"):
        if sp == "lch":
            t = _to_lab(x)
            L, a, b, cs = t[:, 0:1], t[:, 1:2] * 255 - 128, t[:, 2:3] * 255 - 128, 150.0
        else:
            (L, a, b), cs = _oklab(x), 0.4
        return torch.cat([L, torch.hypot(a, b) / cs, torch.atan2(b, a) / (2 * math.pi) % 1.0], 1)
    raise ValueError(sp)


def from_space(t: torch.Tensor, sp: str) -> torch.Tensor:
    """to_space undone."""
    if sp == "rgb":
        return t
    if sp == "ycc":
        return _from_ycc(t[:, 0:1], t[:, 1:2] - 0.5, t[:, 2:3] - 0.5, "601")
    if sp == "lab":
        return _from_lab(t)
    if sp == "hsv":
        return _from_hsv(t)
    if sp == "hsl":
        return _from_hsl(t)
    if sp == "yiq":
        return _mat(torch.cat([t[:, 0:1], (t[:, 1:2] - 0.5) * 2 * _IQ[0], (t[:, 2:3] - 0.5) * 2 * _IQ[1]], 1), _YIQ_I)
    if sp == "oklab":
        return _from_oklab(t[:, 0:1], t[:, 1:2] * 0.8 - 0.4, t[:, 2:3] * 0.8 - 0.4)
    if sp in ("lch", "oklch"):
        cs = 150.0 if sp == "lch" else 0.4
        L, C, h = t[:, 0:1], t[:, 1:2] * cs, t[:, 2:3] * 2 * math.pi
        a, b = C * torch.cos(h), C * torch.sin(h)
        if sp == "lch":
            return _from_lab(torch.cat([L, (a + 128) / 255, (b + 128) / 255], 1))
        return _from_oklab(L, a, b)
    raise ValueError(sp)


def _mat(x, m):
    return torch.einsum("ij,njhw->nihw", m.to(x), x)


_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.5959, -0.2746, -0.3213], [0.2115, -0.5227, 0.3112]], dtype=torch.float64)
_YIQ_I = torch.linalg.inv(_YIQ)
_IQ = (0.5959, 0.5227)   # the most I and Q reach
_OK1 = torch.tensor([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                     [0.0883024619, 0.2817188376, 0.6299787005]], dtype=torch.float64)
_OK2 = torch.tensor([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]], dtype=torch.float64)
_OK1I, _OK2I = torch.linalg.inv(_OK1), torch.linalg.inv(_OK2)


def _oklab(x):
    lms = _mat(_lin(x), _OK1)
    t = _mat(torch.sign(lms) * lms.abs() ** (1 / 3), _OK2)
    return t[:, 0:1], t[:, 1:2], t[:, 2:3]


def _from_oklab(L, a, b):
    lms = _mat(torch.cat([L, a, b], 1), _OK2I) ** 3
    return _enc(_mat(lms, _OK1I))


def _to_hsl(x):
    mx, _ = x.max(1)
    mn, _ = x.min(1)
    h = _to_hsv(x)[:, 0]
    l = (mx + mn) / 2
    d = mx - mn
    s = torch.where(d > 0, d / (1 - (2 * l - 1).abs()).clamp_min(1e-12), torch.zeros_like(l))
    return torch.stack([h, s, l], 1)


def _from_hsl(t):
    h, s, l = t[:, 0], t[:, 1], t[:, 2]
    v = l + s * torch.minimum(l, 1 - l)
    sv = torch.where(v > 0, 2 * (1 - l / v.clamp_min(1e-12)), torch.zeros_like(v))
    return _from_hsv(torch.stack([h, sv, v], 1))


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

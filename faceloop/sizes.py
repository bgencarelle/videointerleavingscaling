"""Frame sizes that keep the source aspect ratio.

Every size in faceloop is chosen by width. The height follows from the
source aspect ratio, rounded to the nearest whole pixel. When the aspect
cannot be hit exactly, the error (in pixels of height) is reported so the
GUI can show it.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Size:
    width: int
    height: int

    def __str__(self) -> str:
        return f"{self.width}x{self.height}"


def height_for(width: int, src: Size) -> int:
    """Height for `width` that best keeps the aspect of `src` (at least 1)."""
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    exact = Fraction(width * src.height, src.width)
    # round half up, deterministic (no banker's rounding)
    h = int(exact + Fraction(1, 2))
    return max(1, h)


def size_for(width: int, src: Size) -> Size:
    if width == src.width:
        return src
    return Size(width, height_for(width, src))


def aspect_error(size: Size, src: Size) -> float:
    """How far `size` is from the exact source aspect, in pixels of height."""
    exact = size.width * src.height / src.width
    return abs(size.height - exact)


def exact_widths(src: Size, max_width: int | None = None) -> list[int]:
    """Widths whose height hits the source aspect exactly."""
    g = Fraction(src.width, src.height)
    unit = g.numerator  # smallest exact width
    max_width = max_width or src.width
    return list(range(unit, max_width + 1, unit))


GRADUAL_BY = ("px", "pct", "steps")


def gradual_sizes(cur: Size, tgt: Size, by: str, amount) -> list[Size]:
    """The sizes of a resize done in small steps from `cur` to `tgt`, `tgt`
    last. by "px": the width changes `amount` pixels each time; "pct": the
    width changes `amount` percent of itself each time; "steps": `amount`
    resizes, evenly spaced. The height moves in proportion to the width (the
    height leads when only the height changes), rounded to whole pixels; the
    last size is exactly `tgt`. Sizes that would repeat are skipped."""
    if cur == tgt:
        return [tgt]
    lead_w = cur.width != tgt.width
    a0, a1 = (cur.width, tgt.width) if lead_w else (cur.height, tgt.height)
    down = a1 < a0
    vals: list[Fraction] = []
    if by == "steps":
        n = int(amount)
        vals = [a0 + Fraction((a1 - a0) * k, n) for k in range(1, n)]
    elif by == "px":
        d = Fraction(amount) * (-1 if down else 1)
        v = a0 + d
        while (v > a1) if down else (v < a1):
            vals.append(v)
            v += d
    elif by == "pct":
        r = 1 - Fraction(amount) / 100 if down else 1 + Fraction(amount) / 100
        v = a0 * r
        while (v > a1) if down else (v < a1):
            vals.append(v)
            v *= r
            v = Fraction(round(v * 10 ** 6), 10 ** 6)   # keep the fractions small
    else:
        raise ValueError(f"unknown step kind {by!r}")
    out: list[Size] = []
    for v in vals:
        t = (v - a0) / (a1 - a0)
        s = Size(max(1, int(cur.width + (tgt.width - cur.width) * t + Fraction(1, 2))),
                 max(1, int(cur.height + (tgt.height - cur.height) * t + Fraction(1, 2))))
        if s not in (cur, tgt) and (not out or s != out[-1]):
            out.append(s)
    out.append(tgt)
    return out


def gradual_text(g: dict) -> str:
    """How a resize in small steps is set, in words."""
    a = g["amount"]
    t = {"px": f"in {a:g} px steps", "pct": f"in {a:g}% steps", "steps": f"in {a:g} steps"}[g["by"]]
    return t + ("" if g.get("round", True) else ", rounded once")

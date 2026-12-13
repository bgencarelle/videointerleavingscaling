"""Pass recipes: what a pass does, as plain JSON-able data.

Shape of a pass
---------------
lead_in   steps run once, taking the source frames down to the *loop size*
          (the size after the lead-in). Empty: the loop runs at the source
          size, unchanged.
cycles    A, B, C ... alternate in `pattern` order. The first cycle starts
          at the loop size; each cycle ends wherever its last step ends and
          the next one takes it from there (no automatic resize in between).
          The sizes must settle into a repeating pattern (checked before a
          run). `iterations` counts single cycles.
finish    runs on a *copy* of the frames at every save point (every
          `save_every` cycles and after the last); that copy is what gets
          saved. The loop itself carries on from its frames, untouched.
          You choose the finish steps like any others (in the GUI).
          land_on_source (default true): if the finish doesn't end exactly
          at the source size, an area resize lands it there (an empty finish
          means just that resize). With it off, frames are saved at whatever
          size the finish ends at (an empty finish saves the loop frames).

Step kinds
----------
{"op": "resize", "method": "lanczos", "width": 320}
    plain kernel; optional "antialias": false, "fixed_point": true,
    "phase_bits": 4, "coef_bits": 6
    optional "gradual": {"by": "px", "amount": 10, "round": true}: get there
    in small steps with the same filter (each step 10 px narrower or wider;
    by "pct": that percent of the width each time; by "steps": that many
    resizes), rounding to 8 bits after each one unless round is false
{"op": "resize", "method": "dpid", "width": 54, "lambda": 1.0}
    detail-preserving downscaling (Weber et al. 2016); lambda 0 = box filter
{"op": "model", "model": "<model id>", "width": 160}
    run the model at its fixed factor, then area-resize to `width`
    ("width" may be omitted: keep the model's own output size)
{"op": "xbr", "scale": 2, "width": 160}
    xBR pixel-art upscale (x2/x3/x4), then area-resize to `width` (optional)
{"op": "irn", "direction": "down", "scale": 4, "variant": "standard", "width": 54}
    IRN (Invertible Rescaling Network) learned shrink ("down") or enlarge
    ("up"), then area-resize to `width` (optional). variant "standard"
    (x2/x4/x8), "plus" (IRN+, GAN-trained, x4) or "finetune" (JPEG-robust x2)
{"op": "slice", "lines": "columns", "band": 8, "cut": 1, "of": 2, "keep": "first",
 "shift": 0, "stretch": "lanczos", "seams": "blend"}
    cut and stretch: cut bands out and stretch what's left back to the size
    it was, in one go. Bands of `band` lines (columns, rows or both), in groups
    of `of` bands; `cut` bands of each group go: the last ones (keep "first")
    or the first ones (keep "last"). shift moves the band grid by that many
    lines. stretch: the filter that stretches it back; seams "blend" lets it
    reach across the cuts (soft joins), "clean" stretches each piece on its
    own (hard joins). band, cut and shift can ramp (a sweep over the run).
    Size unchanged, so no width; the colour hold leaves it alone
{"op": "chroma", "mode": "420", "matrix": "601"}
    colour resolution reduced like a video codec (422, 420, 411, 410=YUV9),
    colour back with nearest; size unchanged, so no width
{"op": "compress", "format": "jpeg", "quality": 30, "subsampling": "420"}
    save in memory in a lossy format and read back (see compress.py): jpeg,
    gif (colours, dither), rgb16 (depth), or an old video codec (each frame
    a keyframe; quality where the codec has one). Block grids shift a few
    pixels each cycle ("fixed": true keeps them still, as saving files did);
    the size doesn't change, so no width
{"op": "colour", "mode": "negative"}
    a colour conversion (recolour.py): negative, invert_luma,
    invert_channel ("channel"), swap ("order"), hue ("angle"), yuv, lab, hsv
    (shown as RGB), 601_as_709, 709_as_601. The steps after it work on the
    converted picture; the part (lead-in, cycle, finish) converts it back at
    its end ("undo": false keeps it). The colour hold leaves those steps alone
    and runs once after converting back. Size unchanged, so no width
{"op": "rotate", "angle": 90}
    turn the frames (90, 180 or 270 degrees, counter-clockwise; lossless).
    Any other angle (-359.99 to 359.99, "resample": "bicubic", "bilinear" or
    "nearest") resamples onto a frame big enough for the whole turned
    picture, its edge colour carried on outside it, and is turned back and
    cut to size at the part's end; no step that sets a size can follow it
    in the same part. Its angle can ramp.
    The steps after it work on the turned picture, so anything with a
    direction (fields, squash, pixel-art rules, codec colour, AI) acts the
    other way. A width after a quarter turn is the turned frame's width.
    The lead-in, each cycle and the finish start the way the source stands
    and are turned back at their end if their turns don't add up to 0
{"op": "mirror", "axis": "x"}
    flip the frames left-right ("x") or top-bottom ("y"); lossless. Like
    turns, a part that doesn't flip them back is flipped back at its end

`width` is pixels, or "source" (source width), or "loop" (the loop size;
not allowed in the lead-in, which defines it). The GUI offers only widths
that divide the step's incoming width exactly (or whole multiples of it,
for plain resizes), plus the loop and source sizes; the engine takes any.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

# Bump when pixel output for the same recipe would change.
ENGINE_PIXELS_VERSION = 5

# resizes that overshoot at edges (negative lobes): anti-ringing is offered for these
RINGING = ("bicubic", "lanczos", "lanczos2", "lanczos4", "lanczos8", "mitchell", "magic",
           "ewa_lanczos", "ewa_robidoux", "ewa_robidouxsharp", "dct", "fft", "wavelet97", "fit_bicubic", "fit_lanczos")
BLURRABLE = ("bilinear", "bicubic", "lanczos", "lanczos2", "lanczos4", "lanczos8", "mitchell", "bspline", "hermite", "magic")
# filters the finish can land on the source size with
LAND_METHODS = ("area", "fit_lanczos", "fit_bicubic", "lanczos", "bicubic", "mitchell")
KERNEL_SHORT = {"nearest": "near", "area": "area", "drop": "drop", "gaps": "gap", "bilinear": "bil",
                "bicubic": "bic", "lanczos": "lanc", "dpid": "dpid", "perceptual": "perc",
                "lanczos2": "lanc2", "lanczos4": "lanc4", "lanczos8": "lanc8", "mitchell": "mitch",
                "bspline": "bspl", "hermite": "herm", "gaussian": "gauss", "magic": "mks", "ewa_lanczos": "ewaL",
                "ewa_robidoux": "ewaR", "ewa_robidouxsharp": "ewaRS",
                "dct": "dct", "fft": "fft", "wavelet53": "wav53", "wavelet97": "wav97",
                "fit_bicubic": "fitbic", "fit_lanczos": "fitlanc"}
CONTENT_AWARE = ("perceptual",)
# resize filters dropped as twins of another; a recipe naming one gets its twin.
# Catmull-Rom is Bicubic exactly; the others are within about 0.1-0.3 of 255
# on average (Spline36 ~ Lanczos, Spline16 ~ Bicubic, Spline64 ~ Lanczos 4).
TWINS = {"catrom": "bicubic", "spline16": "bicubic", "spline36": "lanczos", "spline64": "lanczos4",
         "ewa_lanczossharp": "ewa_lanczos"}


# ------------------------------------------------ gaps & holes (op "gaps")
# One step for blanking lines of the picture, in two kinds:
#   in place (no width): the frame keeps its size; of each group of `of`
#     bands of `band` lines, `cut` are blanked where they are (the last ones
#     with keep "first", the first with "last"), the grid moved `shift`
#     lines; columns, rows or both. band, cut and shift can ramp.
#   spread out (a width): each pixel becomes a block with `gap` lines of
#     blank between (lines both, rows or columns; at "end" or "start" of
#     each block): the frame grows to the width.
# The blank is `level` (0-255, a stored value) and, with `transparent` (true
# or a %), see-through, which gives the frames an alpha; level "picture"
# (see-through only) leaves the picture's own colour under it.
# The engine runs it as it ran before (gaps_form): in place as cut & stretch
# with holes (no colour hold after it), or, with "held": true (recipes made
# when it was the resize method gaps), as that resize, held as then; spread
# out as that resize. So old passes keep their pixels, codes and folders.
GAPS_DEFAULTS = {"lines": "both", "band": 1, "cut": 1, "of": 3, "keep": "first", "shift": 0,
                 "level": 0, "transparent": False}
GAPS_IN_PLACE = set(GAPS_DEFAULTS) | {"held"}
GAPS_SPREAD = {"width", "gap", "lines", "at", "level", "transparent", "gradual"}
_GAP_LINES_OLD = {"both": "grid", "rows": "rows", "columns": "columns"}


def gaps_form(s: dict) -> dict:
    """A gaps step as the engine runs it (see above); any other step as it is."""
    if s.get("op") != "gaps":
        return s
    was = dict(s.get("was") or {})   # keys an old resize step carried that gaps never read: kept for its code
    if s.get("width") is not None:
        d = {"op": "resize", "method": "gaps", **was, "width": s["width"]}
        for new, old in (("gap", "gap"), ("level", "gap_level"), ("transparent", "transparent"),
                         ("gradual", "gradual"), ("at", "gap_at")):
            if new in s:
                d[old] = s[new]
        if "lines" in s:
            d["gap_lines"] = _GAP_LINES_OLD.get(s["lines"], s["lines"])
        return d
    g = lambda k: s.get(k, GAPS_DEFAULTS[k])   # noqa: E731
    if s.get("held"):
        d = {"op": "resize", "method": "gaps", **was, "cell": g("band") * g("of"), "gap": g("band") * g("cut")}
        if g("keep") == "last":
            d["gap_at"] = "start"
        if g("lines") != "both":
            d["gap_lines"] = _GAP_LINES_OLD.get(g("lines"), g("lines"))
        for new, old in (("level", "gap_level"), ("transparent", "transparent")):
            if new in s:
                d[old] = s[new]
        return d
    d = {"op": "slice", "fill": "holes", **{k: s[k] for k in ("keep", "shift", "level", "transparent", "ramp") if k in s}}
    for k in ("lines", "band", "cut", "of"):
        d[k] = g(k)
    return d


def gaps_from_old(s: dict) -> dict:
    """Steps made before gaps & holes was a step of its own: the resize
    method gaps, and cut & stretch left as holes, as the gaps step that runs
    the same (gaps_form gives them back)."""
    if s.get("op") == "resize" and s.get("method") == "gaps":
        mine = {"op", "method", "width", "gap", "gap_level", "gap_lines", "gap_at", "transparent", "off"} \
            | ({"gradual"} if s.get("width") is not None else {"cell"})   # (the other one stays: checked as before)
        d = {"op": "gaps"}
        if s.get("width") is not None:
            d["width"] = s["width"]
            for old, new in (("gap", "gap"), ("gap_level", "level"), ("transparent", "transparent"),
                             ("gradual", "gradual"), ("gap_at", "at")):
                if old in s:
                    d[new] = s[old]
            if "gap_lines" in s:
                d["lines"] = {"grid": "both"}.get(s["gap_lines"], s["gap_lines"])
        else:
            d.update({"held": True, "band": 1, "of": s.get("cell", 3), "cut": s.get("gap", 1),
                      "lines": {"grid": "both"}.get(s.get("gap_lines", "grid"), s.get("gap_lines"))})
            if s.get("gap_at") == "start":
                d["keep"] = "last"
            for old, new in (("gap_level", "level"), ("transparent", "transparent")):
                if old in s:
                    d[new] = s[old]
        if s.get("off"):
            d["off"] = True
        was = {k: v for k, v in s.items() if k not in mine}
        if was:
            d["was"] = was
        return d
    if s.get("op") == "slice" and s.get("fill") == "holes":
        d = {"op": "gaps", "lines": s.get("lines", "columns"), "band": s.get("band", 8), "of": s.get("of", 2),
             "cut": s.get("cut", 1)}
        d.update({k: s[k] for k in ("keep", "shift", "level", "transparent", "ramp", "off") if k in s})
        return d
    return s


def gaps_text(s: dict) -> str:
    """A gaps step in words."""
    lv = s.get("level", 0)
    colour = "the picture's colour" if lv == "picture" else {0: "black", 255: "white"}.get(lv, f"level {lv}")
    from .kernels import see_through
    t = see_through(s)
    see = "" if not t else ", see-through" if t >= 1 else f", {round(t * 100)}% see-through"
    lines = {"both": "", "rows": " between rows", "columns": " between columns"}
    if s.get("width") is not None:
        return (f"gaps of {s.get('gap', 1)} px{lines[s.get('lines', 'both')]} between pixels ({colour}{see})"
                + (", gap first" if s.get("at") == "start" else ""))
    g = lambda k: s.get(k, GAPS_DEFAULTS[k])   # noqa: E731
    what = {"columns": "columns", "rows": "rows", "both": "columns and rows"}[g("lines")]
    side = "last" if g("keep") == "first" else "first"
    return (f"holes: {g('cut')} of {g('of')} bands of {g('band')} {what} ({side}"
            + (f", shifted {g('shift')}" if g("shift") else "") + f") of {colour}{see}"
            + (", held (as made before)" if s.get("held") else ""))


def gaps_check(s: dict, where: str) -> None:
    """The gaps step's own keys; the rest is checked on gaps_form(s)."""
    spread = s.get("width") is not None
    keys = (GAPS_SPREAD if spread else GAPS_IN_PLACE) | {"op", "off", "ramp", "was"}
    extra = set(s) - keys
    if extra:
        raise RecipeError(f"{where}: gaps {'spread out (with a width)' if spread else 'in place (no width)'} "
                          f"take no {', '.join(sorted(extra))}")
    if "lines" in s and s["lines"] not in ("both", "rows", "columns"):
        raise RecipeError(f"{where}: gaps go between columns, rows or both")
    if "at" in s and s["at"] not in ("end", "start"):
        raise RecipeError(f"{where}: at is end (after each pixel) or start (before it)")
    if "was" in s and not isinstance(s["was"], dict):
        raise RecipeError(f"{where}: was is what an old resize step carried")
    if s.get("held") is not None and not isinstance(s["held"], bool):
        raise RecipeError(f"{where}: held is true or false")
    if s.get("held") and (s.get("shift", 0) or "ramp" in s):
        raise RecipeError(f"{where}: held (as made before) is for gaps as they were then: no shift, no ramp")
    if s.get("held") and s.get("band", 1) * s.get("of", 3) > 64:
        raise RecipeError(f"{where}: held (as made before) is for gaps as they were then: groups of at most 64 lines")
    if spread and "ramp" in s:
        raise RecipeError(f"{where}: gaps spread out don't ramp")


def drop_off(steps) -> list[dict]:
    """Steps turned off ("off": true, from the Build tab's off button, for
    trying a recipe without them) don't run: the recipe is the one without
    them, code and folder name included."""
    return [st for st in steps or [] if not st.get("off")]


def use_twins(steps) -> list[dict]:
    out = []
    for st in steps or []:
        st = dict(st)
        for key in ("method", "down", "up"):
            if st.get(key) in TWINS:
                st[key] = TWINS[st[key]]
        out.append(st)
    return out
HOLD_METHODS = ("source", "classic", "curves", "grey", "grayworld", "off")
# the source and old-style holds (engine.hold_colour) also take:
HOLD_SPACES = ("rgb", "colour", "lightness")   # what is held: all of it, the colour only (OKLab a, b), the lightness only (OKLab L)
HOLD_BLACK_MAX = 32   # hold_black: source pixels with every channel below this level are left out of the hold
HOLD_BLOCKS = (4, 8, 16, 32)                    # block size, in pixels at the smaller size the step meets: smaller holds finer
SOFT_CLIP_MAX = 16
HOLD_DEFAULTS = {"hold_space": "rgb", "hold_strength": 100, "hold_block": 8, "hold_detail": 0, "hold_ramp": None,
                 "hold_detail_mode": "amount", "hold_alpha": 0, "hold_black": 0}   # hold_detail(_mode): the source hold only
DETAIL_MODES = ("amount", "copy")   # the detail hold: turn the frame's own fine detail up or down to the
                                    # source's amount, or move it toward the source's own fine detail


def _hold_as_saved(d: dict) -> tuple[str, object]:
    """(hold_method, colour_hold levels) from a recipe as saved. Without a
    hold_method: true is the old-style hold it then meant, a number the
    curves window it then meant, false or 0 off."""
    v = d.get("colour_hold", 3)
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if "hold_method" in d:
        return d["hold_method"], (v if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else 3)
    if v is True or "colour_hold" not in d:
        return "classic", 3
    if v is False or v == 0:
        return "off", 3
    return "curves", v


def _odd_size(sigma: float) -> int:
    """ffmpeg unsharp's matrix size for a Gaussian of this sigma: the filter
    blurs with (size // 2) passes of [1 2 1] / 4, variance 1/2 each."""
    return 2 * max(1, int(2 * sigma * sigma + 0.5)) + 1


def to_existing_tools(steps) -> list[dict]:
    """Steps that were taken out (written here rather than existing tools)
    become their nearest existing-tool match, or go if there is none:
    edge, unsharp and soften enhance -> ffmpeg's unsharp / gblur, sized from
    the old radius and direction; CAS's amount -> ffmpeg cas strength; the
    old palette dithers -> paletteuse's; the 16-bit ordered dither -> ffmpeg's
    own (it always dithers); levels, composite and the camera sensor -> gone.
    The page does the same (index.html, toTools)."""
    out = []
    for st in steps or []:
        st = dict(st)
        op = st.get("op")
        if op in ("levels", "composite", "sensor", "face"):
            continue
        if op == "enhance":
            mode = st.get("mode", "unsharp")
            old = mode != "grain" and (mode in ("edge", "soften")
                                       or bool({"amount", "radius", "threshold", "axis", "channels"} & set(st)))
            if old:
                edge = mode == "edge"
                amount = float(st.get("amount", {"edge": 1.0, "soften": 1.0, "cas": 0.5}.get(mode, 0.5)))
                radius = float(st.get("radius", 1.5 if edge else 1.0))
                axis = st.get("axis", "x" if edge else "both")
                rgb = st.get("channels", "luma" if edge else "rgb") == "rgb"
                if mode == "cas":
                    st = {"op": "enhance", "mode": "cas"} | ({"strength": amount} if amount != 0.5 else {})
                elif mode == "soften":
                    sig = round(radius * max(0.0, amount) ** 0.5, 2)
                    st = {"op": "enhance", "mode": "gblur", "sigma": 0.0 if axis == "y" else sig}
                    if axis != "both":
                        st["sigmaV"] = sig if axis == "y" else 0.0
                else:
                    n = min(13 if axis == "both" else 23, _odd_size(radius))
                    lx, ly = (n, 3) if axis == "x" else (3, n) if axis == "y" else (n, n)
                    la = max(-2.0, min(5.0, amount))
                    new = {"lx": lx, "ly": ly, "la": la} | ({"cx": lx, "cy": ly, "ca": la} if rgb else {})
                    dflt = {"lx": 5, "ly": 5, "la": 1.0, "cx": 5, "cy": 5, "ca": 0.0}
                    st = {"op": "enhance", "mode": "unsharp"} | {k: v for k, v in new.items() if v != dflt[k]}
        if op == "compress" and st.get("format") == "palette":
            d = {"fs": None, "ordered": "bayer", "none": "none"}
            if st.get("dither") in d:
                if d[st["dither"]] is None:
                    del st["dither"]
                else:
                    st["dither"] = d[st["dither"]]
        if op == "compress" and st.get("format") == "rgb16":
            st.pop("dither", None)
        out.append(st)
    return out


# removed for being disproportionately slow; a recipe naming one gets this advice
REMOVED = {"kopf": "Kopf was removed (thousands of times slower than the rest); use perceptual or dpid",
           "eedi3": "EEDI3 was removed (10-30x slower than the other edge methods); use nnedi3, eedi2 or dcci",
           "swinir-classical-x2": "SwinIR was removed (about 35x slower than the other models); "
                                  "try realesrnet-x4 or w2x-photo",
           "swinir-classical-x4": "SwinIR was removed (about 35x slower than the other models); "
                                  "try realesrnet-x4 or w2x-photo"}



# models with a denoise-strength slider ("dn" on the step, 0..1): the
# official Real-ESRGAN tool blends the two networks' weights (dn 1 = the
# model itself, 0 = its weak-denoise twin)
BLENDS = {"realesr-general-x4v3": "realesr-general-wdn-x4v3"}


def turn_whole_pass(d: dict) -> dict:
    """Recipes from when turning was a setting for the whole pass ("rotate")
    get a turn step at the start of each part instead (each part turns the
    frames back at its end by itself)."""
    a = int(d.get("rotate", 0) or 0) % 360
    d = {k: v for k, v in d.items() if k != "rotate"}
    if not a:
        return d
    turn = {"op": "rotate", "angle": a}

    def add(steps):
        return [dict(turn)] + list(steps) if steps else steps
    for k in ("lead_in", "finish"):
        if k in d:
            d[k] = add(d[k])
    if "cycles" in d:
        d["cycles"] = {k: add(v) for k, v in d["cycles"].items()}
    return d


class RecipeError(ValueError):
    pass


PATTERN_MAX = 100_000   # cycles in one round of a pattern

_RUN = re.compile(r"[\s,;\-–—+]*(?:(\d+)\s*[×*]?\s*)?([A-Za-z_]\w*)")
_SEPARATORS = " \t\n,;-–—+"


def parse_pattern(text: str) -> list[str]:
    """A pattern as typed: runs of a cycle with an optional count, e.g.
    "25A - 3B - 34A - B - 12C" (or "25 A", "25×A"; separated by -, commas or
    spaces; "A, A, B" as before) -> the cycle names in order, one per cycle."""
    out, pos, text = [], 0, text.strip()
    while pos < len(text):
        if not text[pos:].strip(_SEPARATORS):
            break
        m = _RUN.match(text, pos)
        if not m:
            raise RecipeError(f"pattern: can't read {text[pos:].strip(_SEPARATORS)[:20]!r} "
                              "(runs like 25A - 3B - B: a count, then a cycle's name)")
        n = int(m.group(1) or 1)
        if n < 1:
            raise RecipeError(f"pattern: {m.group(0).strip(_SEPARATORS)} runs a cycle 0 times")
        out += [m.group(2)] * n
        if len(out) > PATTERN_MAX:
            raise RecipeError(f"pattern: over {PATTERN_MAX:,} cycles in one round")
        pos = m.end()
    return out


def pattern_text(pattern: list[str]) -> str:
    """The cycle names in order as runs: ["A"]*25 + ["B"] -> "25A - B"."""
    runs = []
    for name in pattern:
        if runs and runs[-1][0] == name:
            runs[-1][1] += 1
        else:
            runs.append([name, 1])
    return " - ".join(f"{n}{name}" if n > 1 else name for name, n in runs)


@dataclass
class Recipe:
    lead_in: list[dict[str, Any]]
    cycles: dict[str, list[dict[str, Any]]]
    pattern: list[str]
    iterations: int
    save_every: int
    finish: list[dict[str, Any]] = field(default_factory=list)
    rounding: str = "srgb"          # "srgb" | "linear"
    light: str = "linear"           # kernel steps: "linear" | "encoded"
    precision: str = "fp16"         # AI models: "fp16" (half, the fastest: GPU and Neural Engine; bf16 or
                                    # float32 where a model needs it) | "fp32" (full)
    output: dict[str, Any] = field(default_factory=lambda: {
        "format": "webp", "quality": 95, "sharp_yuv": True})
    name: str = ""                  # optional label, shown in the slug
    land_on_source: bool = True     # finish ends with a resize to the source size (if not there already)
    land_method: str = "area"       # ... with this filter (LAND_METHODS)
    colour_hold: int = 3            # curves: levels each cycle's tones may be pulled back toward where the loop starts (hold.py)
    hold_method: str = "source"     # the colour hold: source | classic | curves | grey | grayworld | off (engine.py, hold.py)
    hold_space: str = "rgb"         # source / old-style hold: what it holds (HOLD_SPACES)
    hold_strength: int = 100        # source / old-style hold: how much of the drift it takes back, %
    hold_block: int = 8             # source / old-style hold: block size, pixels at the smaller size a step meets
    hold_detail: int = 0            # source hold: % of each block's detail put back toward the source's (0: off)
    hold_detail_mode: str = "amount"   # "amount": the frame's own detail scaled to the source's amount; "copy": toward the source's own detail
    hold_alpha: int = 0             # source / old-style hold: source pixels less visible than this % are left out (0: off)
    hold_black: int = 0             # source / old-style hold: source pixels with every channel below this level are left out (0: off; 1: pure black)
    alpha: str = "keep"             # sources with an alpha channel: "keep" it through the pass (engine.follow_alpha) | "drop" it
    alpha_kept: bool = False        # set for a pass whose sources have an alpha it keeps: part of the code, never saved
    hold_ramp: dict | None = None   # source / old-style hold: {"to": %, "cycles": n}, the strength reaching that by cycle n
    soft_clip: int = 0              # resizes: overshoot past black and white rolled off over this many levels (0: cut flat)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d: dict, migrate: bool = True) -> "Recipe":
        """Recipes from before steps lost their built-in landing size (a model
        etc. step with a "width") are converted: that step, then an area
        resize to that width (what the landing was)."""
        tools = to_existing_tools if migrate else (lambda steps: steps)   # what a saved pass really ran: as it was
        d = {**d, **{k: drop_off([gaps_from_old(st) for st in d[k] or []]) for k in ("lead_in", "finish") if k in d}}
        if isinstance(d.get("cycles"), dict):
            d["cycles"] = {k: drop_off([gaps_from_old(st) for st in v or []]) for k, v in d["cycles"].items()}
        d = {**d, **{k: tools(use_twins(split_landing(d[k]))) for k in ("lead_in", "finish") if k in d}}
        d = turn_whole_pass(d)
        if "cycles" in d:
            d["cycles"] = {k: tools(use_twins(split_landing(v))) for k, v in d["cycles"].items()}
        known = {"lead_in", "cycles", "pattern", "iterations", "save_every", "finish",
                 "rounding", "light", "precision", "output", "name", "land_on_source", "land_method",
                 "colour_hold", "hold_method", "soft_clip", "alpha", *HOLD_DEFAULTS}
        extra = set(d) - known - {"version", "code", "slug", "engine", "source"}
        if extra:
            raise RecipeError(f"unknown recipe keys: {sorted(extra)}")
        if "lead_in" not in d:
            raise RecipeError("recipe needs a lead_in (steps from the source down to the loop size)")
        if "finish" not in d:
            raise RecipeError("recipe needs a finish (steps run on a copy at each save; [] = none)")
        r = cls(
            lead_in=[dict(s) for s in d["lead_in"]],
            cycles={k: [dict(s) for s in v] for k, v in d["cycles"].items()},
            pattern=parse_pattern(d["pattern"]) if isinstance(d["pattern"], str) else list(d["pattern"]),
            iterations=int(d["iterations"]),
            save_every=int(d["save_every"]),
            finish=[dict(s) for s in d["finish"]],
            rounding=d.get("rounding", "srgb"),
            light=d.get("light", "linear"),
            precision=d.get("precision", "fp16"),
            output=dict(d.get("output") or {"format": "webp", "quality": 95, "sharp_yuv": True}),
            name=d.get("name", ""),
            land_on_source=bool(d.get("land_on_source", True)),
            land_method=d.get("land_method", "area"),
            soft_clip=d.get("soft_clip", 0),
            alpha=d.get("alpha", "keep"),
        )
        r.hold_method, r.colour_hold = _hold_as_saved(d)
        for k, v in HOLD_DEFAULTS.items():
            setattr(r, k, d.get(k, v))
        r.validate()
        return r

    @classmethod
    def load(cls, path) -> "Recipe":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        return {
            "version": ENGINE_PIXELS_VERSION,
            "name": self.name,
            "lead_in": copy.deepcopy(self.lead_in),
            "cycles": copy.deepcopy(self.cycles),
            "pattern": list(self.pattern),
            "iterations": self.iterations,
            "save_every": self.save_every,
            "finish": copy.deepcopy(self.finish),
            "land_on_source": self.land_on_source,
            **({"land_method": self.land_method} if self.land_method != "area" else {}),
            "hold_method": self.hold_method,
            "colour_hold": self.colour_hold,
            **{k: getattr(self, k) for k in HOLD_DEFAULTS},
            "soft_clip": self.soft_clip,
            "alpha": self.alpha,
            "rounding": self.rounding,
            "light": self.light,
            "precision": self.precision,
            "output": dict(self.output),
            "code": self.code(),
            "slug": self.slug(),
        }

    # ------------------------------------------------------------ checks
    def all_steps(self):
        """(where, step) for every step the recipe can run."""
        for i, s in enumerate(self.lead_in):
            yield f"lead-in step {i + 1}", s
        for name in dict.fromkeys(self.pattern):
            for i, s in enumerate(self.cycles.get(name, [])):
                yield f"cycle {name} step {i + 1}", s
                if s.get("op") == "preset":   # its own steps, as they run
                    try:
                        sub = preset_recipe(s)
                    except RecipeError:
                        continue   # validate says why
                    for w, st in sub.all_steps():
                        yield f"cycle {name} (preset {s.get('name') or sub.name}) {w}", st
        for i, s in enumerate(self.finish):
            yield f"finish step {i + 1}", s

    def model_ids(self) -> set[str]:
        ids = {s["model"] for _, s in self.all_steps() if s.get("op") == "model"}
        ids |= {BLENDS[s["model"]] for _, s in self.all_steps()
                if s.get("op") == "model" and s.get("dn", 1) < 1 and s["model"] in BLENDS}
        ids |= {s.get("model", VSR_DEFAULT) for _, s in self.all_steps() if s.get("op") == "vsr"}
        return ids | {irn_id(s) for _, s in self.all_steps() if s.get("op") == "irn"}

    def models_loaded(self) -> int:
        """How many models a pass holds loaded at once (a blend's strengths
        are separate copies)."""
        keys = {(s["model"], s.get("dn")) for _, s in self.all_steps() if s.get("op") == "model"}
        keys |= {BLENDS[s["model"]] for _, s in self.all_steps()
                 if s.get("op") == "model" and s.get("dn", 1) < 1 and s["model"] in BLENDS}
        keys |= {s.get("model", VSR_DEFAULT) for _, s in self.all_steps() if s.get("op") == "vsr"}
        return len(keys | {irn_id(s) for _, s in self.all_steps() if s.get("op") == "irn"})

    def validate(self, known_models: set[str] | None = None) -> None:
        if not self.pattern:
            raise RecipeError("pattern is empty")
        if self.land_method not in LAND_METHODS:
            raise RecipeError(f"land_method is one of {', '.join(LAND_METHODS)}")
        for c in self.pattern:
            if c not in self.cycles:
                raise RecipeError(f"pattern uses cycle {c!r}, which is not defined")
        if self.iterations < 1:
            raise RecipeError("iterations must be >= 1")
        for where, part in [("the lead-in", self.lead_in), ("the finish", self.finish),
                            *((f"cycle {k}", v) for k, v in self.cycles.items())]:
            if any(st.get("op") == "preset" for st in part) and (len(part) > 1 or not where.startswith("cycle")):
                raise RecipeError(f"{where}: a preset runs as a cycle of its own, alone in it"
                                  + ("" if where.startswith("cycle") else ", not in " + where))
        for where, st in self.all_steps():
            if st.get("op") in OWN_SIZE_OPS and st.get("width") is not None:
                raise RecipeError(f"{where}: a {st['op']} step makes its own size; "
                                  "add a resize step after it to change the size")
        if self.save_every < 1:
            raise RecipeError("save_every must be >= 1")
        if self.rounding not in ("srgb", "linear"):
            raise RecipeError("rounding must be 'srgb' or 'linear'")
        if self.light not in ("linear", "encoded"):
            raise RecipeError("light must be 'linear' or 'encoded'")
        if self.precision not in ("fp32", "fp16"):
            raise RecipeError("precision must be 'fp32' or 'fp16'")
        from .hold import WINDOW_MAX
        if self.hold_method not in HOLD_METHODS:
            raise RecipeError(f"hold_method must be one of {', '.join(HOLD_METHODS)}")
        if self.hold_space not in HOLD_SPACES:
            raise RecipeError(f"hold_space must be one of {', '.join(HOLD_SPACES)}")
        if not isinstance(self.hold_strength, int) or isinstance(self.hold_strength, bool) or not 0 <= self.hold_strength <= 100:
            raise RecipeError("hold_strength is how much of the drift the hold takes back: 0 to 100 (%)")
        if not isinstance(self.hold_detail, int) or isinstance(self.hold_detail, bool) or not 0 <= self.hold_detail <= 100:
            raise RecipeError("hold_detail is how much of each block's detail is put back toward the source's: 0 (off) to 100 (%)")
        if not isinstance(self.soft_clip, int) or isinstance(self.soft_clip, bool) or not 0 <= self.soft_clip <= SOFT_CLIP_MAX:
            raise RecipeError(f"soft_clip is how many levels from black and white overshoot is rolled off over: "
                              f"0 (cut flat) to {SOFT_CLIP_MAX}")
        if self.hold_ramp is not None:
            from .ramp import check_hold
            check_hold(self.hold_ramp)
        if self.hold_detail_mode not in DETAIL_MODES:
            raise RecipeError(f"hold_detail_mode must be one of {', '.join(DETAIL_MODES)}")
        if not isinstance(self.hold_alpha, int) or isinstance(self.hold_alpha, bool) or not 0 <= self.hold_alpha <= 100:
            raise RecipeError("hold_alpha: source pixels less visible than this are left out of the hold: 0 (off) to 100 (%)")
        if not isinstance(self.hold_black, int) or isinstance(self.hold_black, bool) or not 0 <= self.hold_black <= HOLD_BLACK_MAX:
            raise RecipeError(f"hold_black: source pixels with every channel below this level are left out of the hold: "
                              f"0 (off), 1 (pure black) to {HOLD_BLACK_MAX}")
        if self.alpha not in ("keep", "drop"):
            raise RecipeError("alpha is keep (sources with an alpha channel keep it through the pass) or drop")
        if self.hold_block not in HOLD_BLOCKS:
            raise RecipeError(f"hold_block must be one of {', '.join(map(str, HOLD_BLOCKS))}")
        if not isinstance(self.colour_hold, int) or isinstance(self.colour_hold, bool) or not 1 <= self.colour_hold <= WINDOW_MAX:
            raise RecipeError(f"colour_hold is the levels the curves hold may pull a cycle back: 1 to {WINDOW_MAX}")
        if not isinstance(self.finish, list):
            raise RecipeError("finish must be a list of steps")
        fmt = self.output.get("format", "webp")
        if fmt not in ("webp", "png"):
            raise RecipeError("output format must be 'webp' or 'png'")
        if fmt == "webp":
            oq = self.output.get("quality", 95)
            if not isinstance(oq, (int, float)) or isinstance(oq, bool) or not 0 <= oq <= 100:
                raise RecipeError("output WebP quality must be 0 to 100")
            if not isinstance(self.output.get("sharp_yuv", True), bool):
                raise RecipeError("output sharp_yuv is true or false")
        from .kernels import DROP_LINES, GAP_LINES, METHODS
        from .ramp import check as ramp_check, ends as ramp_ends
        checks = []
        for where, s in self.all_steps():
            if "ramp" in s:
                ramp_check(s, where)
                checks += [(where + (" (at the ramp's end)" if k else ""), e) for k, e in enumerate(ramp_ends(s))]
            else:
                checks.append((where, s))
        from .engine import free_angle
        for part in [self.lead_in, self.finish, *self.cycles.values()]:
            turned = None
            for st in part:
                if st.get("op") == "rotate" and isinstance(st.get("angle"), (int, float)) and free_angle(st):
                    turned = turned or st
                elif turned is not None and st.get("width") is not None:
                    raise RecipeError(f"a step that sets a size can't come after a turn by {turned['angle']:g}° in the "
                                      "same part (it would size the bigger, turned frame); put it before the turn or "
                                      "in the next part (the turn is undone at the part's end)")
        for where, s in checks:
            if s.get("op") == "gaps":   # its own keys, then as the engine runs it
                gaps_check(s, where)
                s = gaps_form(s)
            for key in ("method", "model", "down"):
                if s.get(key) in REMOVED:
                    raise RecipeError(f"{where}: {REMOVED[s[key]]}")
            op = s.get("op")
            w = s.get("width")
            if w is not None and w not in ("source", "loop") and (not isinstance(w, int) or w < 1):
                raise RecipeError(f"{where}: width must be a positive integer, 'source' or 'loop'")
            if w == "loop" and where.startswith("lead-in"):
                raise RecipeError(f"{where}: the lead-in defines the loop size, so it can't use 'loop'")
            if op == "resize":
                if s.get("method") not in METHODS + ("dpid",) + CONTENT_AWARE:
                    raise RecipeError(f"{where}: unknown kernel {s.get('method')!r}")
                if s.get("method") == "gaussian":
                    sg = s.get("sigma", 0.5)
                    if not isinstance(sg, (int, float)) or not (0.2 <= sg <= 3.0):
                        raise RecipeError(f"{where}: gaussian sigma must be 0.2 to 3")
                elif "sigma" in s:
                    raise RecipeError(f"{where}: sigma is only for the gaussian kernel")
                if s.get("method", "").startswith("ewa_") and s.get("fixed_point"):
                    raise RecipeError(f"{where}: fixed-point isn't available for EWA filters")
                if s.get("method") in ("dct", "fft", "wavelet53", "wavelet97") and s.get("fixed_point"):
                    raise RecipeError(f"{where}: fixed-point isn't available for the frequency methods")
                if s.get("method", "").startswith("fit_") and (s.get("fixed_point") or s.get("antialias") is False):
                    raise RecipeError(f"{where}: the fitted shrinks take no fixed-point or antialias setting")
                for k, lo, hi in (("phase_bits", 1, 8), ("coef_bits", 2, 12)):
                    if k in s:
                        v = s[k]
                        if not s.get("fixed_point"):
                            raise RecipeError(f"{where}: {k} is only for fixed-point")
                        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                            raise RecipeError(f"{where}: {k} must be {lo} to {hi}")
                if "blur" in s:
                    b = s["blur"]
                    if s.get("method") not in BLURRABLE:
                        raise RecipeError(f"{where}: sharper/softer (blur) is only for {', '.join(BLURRABLE)}")
                    if not isinstance(b, (int, float)) or isinstance(b, bool) or not 0.5 <= b <= 2.0:
                        raise RecipeError(f"{where}: blur must be 0.5 (sharper) to 2 (softer)")
                if "antiring" in s:
                    a = s["antiring"]
                    if s.get("method") not in RINGING:
                        raise RecipeError(f"{where}: anti-ringing is only for {', '.join(RINGING)}")
                    if not isinstance(a, (int, float)) or isinstance(a, bool) or not 0 <= a <= 1:
                        raise RecipeError(f"{where}: antiring must be 0 (off) to 1 (full)")
                if "keep" in s and (s.get("method") != "drop" or s["keep"] not in ("first", "last")):
                    raise RecipeError(f"{where}: keep is only for drop: \"first\" or \"last\" pixel of each group")
                if "band" in s:
                    if s.get("method") != "drop":
                        raise RecipeError(f"{where}: band is only for drop")
                    if not (isinstance(s["band"], int) and not isinstance(s["band"], bool) and 1 <= s["band"] <= 64):
                        raise RecipeError(f"{where}: band must be 1 to 64 pixels")
                if "drop_lines" in s:
                    if s.get("method") != "drop":
                        raise RecipeError(f"{where}: drop_lines is only for drop")
                    if s["drop_lines"] not in DROP_LINES:
                        raise RecipeError(f"{where}: drop_lines must be one of {', '.join(DROP_LINES)}")
                if "gap_at" in s:
                    if s.get("method") != "gaps":
                        raise RecipeError(f"{where}: gap_at is only for the gaps method")
                    if s["gap_at"] not in ("end", "start"):
                        raise RecipeError(f"{where}: gap_at must be end (after each pixel) or start (before it)")
                if "transparent" in s:
                    tr = s["transparent"]
                    if s.get("method") != "gaps" or not (isinstance(tr, bool) or (isinstance(tr, int) and 0 <= tr <= 100)):
                        raise RecipeError(f"{where}: transparent (true, false, or how see-through the gaps are: "
                                          "0 to 100 %) is only for gaps")
                    if s["transparent"] and s.get("gradual"):
                        raise RecipeError(f"{where}: transparent gaps are done in one go (no gradual)")
                if s.get("gap_level") == "picture" and not s.get("transparent"):
                    raise RecipeError(f"{where}: gaps in the picture's own colour only show when they're see-through "
                                      "(transparent): solid, they'd be no gaps at all")
                if w is None and s.get("method") != "gaps":
                    raise RecipeError(f"{where}: a resize needs a width ('source', 'loop' or pixels)")
                if "cell" in s and (s.get("method") != "gaps" or w is not None):
                    raise RecipeError(f"{where}: cell is only for gaps that keep the size (no width)")
                if "cell" in s and not (isinstance(s["cell"], int) and not isinstance(s["cell"], bool) and 2 <= s["cell"] <= 64):
                    raise RecipeError(f"{where}: cell must be 2 to 64 pixels")
                if w is None and s.get("method") == "gaps" and s.get("gap", 1) >= s.get("cell", 3):
                    raise RecipeError(f"{where}: the gap must be smaller than the cell, or nothing of the picture is left")
                for k, ok in (("gap", lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 16),
                              ("gap_level", lambda v: v == "picture" or (isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255)),
                              ("gap_lines", lambda v: v in GAP_LINES)):
                    if k in s:
                        if s.get("method") != "gaps":
                            raise RecipeError(f"{where}: {k} is only for the gaps method")
                        if not ok(s[k]):
                            raise RecipeError(f"{where}: " + {"gap": "gap must be 1 to 16 pixels",
                                                              "gap_level": "gap_level must be 0 (black) to 255 (white), or \"picture\" (the picture's own colour)",
                                                              "gap_lines": f"gap_lines must be one of {', '.join(GAP_LINES)}"}[k])
                if s.get("method") == "perceptual" and s.get("patch", 2) not in (2, 3, 4):
                    raise RecipeError(f"{where}: perceptual patch must be 2, 3 or 4")
                if s.get("method") == "dpid":
                    lam = s.get("lambda", 1.0)
                    if not isinstance(lam, (int, float)) or not (0 <= lam <= 10):
                        raise RecipeError(f"{where}: DPID lambda must be a number from 0 to 10")
                g = s.get("gradual")
                if g is not None and w is None:
                    raise RecipeError(f"{where}: gaps that keep the size do it in one go (no gradual)")
                if g is not None:
                    from .sizes import GRADUAL_BY
                    a = g.get("amount") if isinstance(g, dict) else None
                    if not isinstance(g, dict) or g.get("by") not in GRADUAL_BY or set(g) - {"by", "amount", "round"}:
                        raise RecipeError(f"{where}: gradual needs by (px, pct or steps) and an amount")
                    if not isinstance(a, (int, float)) or isinstance(a, bool):
                        raise RecipeError(f"{where}: gradual amount must be a number")
                    if g["by"] == "px" and not (isinstance(a, int) and a >= 1):
                        raise RecipeError(f"{where}: gradual px steps must be a whole number of pixels, 1 or more")
                    if g["by"] == "pct" and not 0.5 <= a <= 50:
                        raise RecipeError(f"{where}: gradual percent steps must be 0.5 to 50")
                    if g["by"] == "steps" and not (isinstance(a, int) and 2 <= a <= 1000):
                        raise RecipeError(f"{where}: gradual steps must be a whole number from 2 to 1000")
                    if not isinstance(g.get("round", True), bool):
                        raise RecipeError(f"{where}: gradual round is true or false")
            elif op == "model":
                m = s.get("model")
                if not m:
                    raise RecipeError(f"{where}: model step needs a model id")
                if known_models is not None and m not in known_models:
                    raise RecipeError(f"{where}: unknown model {m!r}")
                if "dn" in s:
                    dn = s["dn"]
                    if m not in BLENDS:
                        raise RecipeError(f"{where}: {m} has no denoise strength")
                    if not isinstance(dn, (int, float)) or isinstance(dn, bool) or not 0 <= dn <= 1:
                        raise RecipeError(f"{where}: denoise strength is 0 to 1")
            elif op == "vsr":
                m = s.get("model", VSR_DEFAULT)
                if known_models is not None and m not in known_models:
                    raise RecipeError(f"{where}: unknown video model {m!r}")
                if not m.startswith("basicvsr"):
                    raise RecipeError(f"{where}: {m!r} isn't a video model")
                mem = s.get("memory", 1)
                if not isinstance(mem, int) or isinstance(mem, bool) or not 1 <= mem <= 100:
                    raise RecipeError(f"{where}: memory must be a whole number of frames, 1 to 100")
                if s.get("direction", "both") not in ("both", "forward", "backward"):
                    raise RecipeError(f"{where}: direction must be both, forward or backward")
                if s.get("order", "normal") not in ("normal", "reverse", "shuffle"):
                    raise RecipeError(f"{where}: order must be normal, reverse or shuffle")
                fl = s.get("flow", 1.0)
                if not isinstance(fl, (int, float)) or isinstance(fl, bool) or not 0 <= fl <= 3:
                    raise RecipeError(f"{where}: flow strength must be between 0 and 3")
            elif op == "xbr":
                if s.get("scale") not in (2, 3, 4):
                    raise RecipeError(f"{where}: xBR scale must be 2, 3 or 4")
            elif op == "edi":
                from .edi import METHODS as EDI_METHODS, SCALES as EDI_SCALES
                if s.get("method") not in EDI_METHODS:
                    raise RecipeError(f"{where}: unknown 2x method {s.get('method')!r}")
                ok = EDI_SCALES[s["method"]]
                if s.get("scale") not in ok:
                    raise RecipeError(f"{where}: {s['method']} scale must be "
                                      + (f"{', '.join(map(str, ok[:-1]))} or {ok[-1]}" if len(ok) > 1 else str(ok[0])))
                if s.get("method") == "nnedi3" and s.get("quality", "fast") not in ("fast", "best"):
                    raise RecipeError(f"{where}: nnedi3 quality must be 'fast' or 'best'")
            elif op == "irn":
                v = s.get("variant", "standard")
                ok = {"standard": (2, 4, 8), "plus": (4,), "finetune": (2,), "sain": (2, 4), "sain-webp": (2,)}
                if v not in ok:
                    raise RecipeError(f"{where}: IRN variant must be standard, plus, finetune, sain or sain-webp")
                if s.get("scale") not in ok[v]:
                    raise RecipeError(f"{where}: IRN {v} comes in x{', x'.join(map(str, ok[v]))}")
                if s.get("direction") not in ("down", "up"):
                    raise RecipeError(f"{where}: IRN direction must be 'down' or 'up'")
                if known_models is not None and irn_id(s) not in known_models:
                    raise RecipeError(f"{where}: {irn_id(s)} isn't available")
            elif op == "video":
                from .video import AXES, FIELDS, REBUILD
                from .kernels import METHODS as KMETHODS
                mode = s.get("mode")
                if w is not None:
                    raise RecipeError(f"{where}: a video step keeps the size, so it takes no width")
                if mode == "fields":
                    if s.get("field", "alternate") not in FIELDS:
                        raise RecipeError(f"{where}: field must be top, bottom or alternate")
                    if s.get("rebuild", "linear") not in REBUILD:
                        raise RecipeError(f"{where}: rebuild must be double, linear or cubic")
                elif mode == "squash":
                    if s.get("axis", "x") not in AXES:
                        raise RecipeError(f"{where}: squash axis must be x or y")
                    f = s.get("factor")
                    if not isinstance(f, (int, float)) or not 0.05 <= f <= 0.99:
                        raise RecipeError(f"{where}: squash factor must be between 0.05 and 0.99")
                    if s.get("down", "area") not in KMETHODS + ("dpid",):
                        raise RecipeError(f"{where}: unknown squash method {s.get('down')!r}")
                    if s.get("up", "bicubic") not in KMETHODS:
                        raise RecipeError(f"{where}: unknown stretch method {s.get('up')!r}")
                else:
                    raise RecipeError(f"{where}: video mode must be fields or squash")
            elif op == "compress":
                from .compress import validate as compress_validate
                compress_validate(s, where)
            elif op == "enhance":
                from .enhance import validate as enhance_validate
                enhance_validate(s, where)
            elif op == "mirror":
                if s.get("axis", "x") not in ("x", "y") or set(s) - {"op", "axis"}:
                    raise RecipeError(f"{where}: a mirror takes only an axis: x (left-right) or y (top-bottom)")
            elif op == "rotate":
                a = s.get("angle")
                if not isinstance(a, (int, float)) or isinstance(a, bool) or not 0 < abs(a) < 360:
                    raise RecipeError(f"{where}: a turn is an angle in degrees, above 0 and below 360 (either way)")
                if a % 90 == 0 and a not in (90, 180, 270):
                    raise RecipeError(f"{where}: a quarter turn is 90, 180 or 270 degrees")
                if round(a, 2) != a:
                    raise RecipeError(f"{where}: a turn is to a hundredth of a degree at most")
                from .engine import FREE_RESAMPLE
                if s.get("resample", "bicubic") not in FREE_RESAMPLE:
                    raise RecipeError(f"{where}: a turn resamples with {', '.join(FREE_RESAMPLE)}")
                if w is not None:
                    raise RecipeError(f"{where}: a turn keeps the picture, so it takes no width")
            elif op == "colour":
                from .recolour import validate as colour_validate
                colour_validate(s, where)
                if w is not None:
                    raise RecipeError(f"{where}: a colour step keeps the size, so it takes no width")
            elif op == "slice":
                slice_check(s, where)
            elif op == "preset":
                preset_check(s, where)
            elif op == "chroma":
                from .chroma import MATRICES, MODES, UPS
                if s.get("mode", "420") not in MODES:
                    raise RecipeError(f"{where}: chroma mode must be one of {sorted(MODES)}")
                if s.get("matrix", "601") not in MATRICES:
                    raise RecipeError(f"{where}: chroma matrix must be one of {sorted(MATRICES)}")
                if s.get("up", "nearest") not in UPS:
                    raise RecipeError(f"{where}: chroma up must be one of {', '.join(UPS)}")
                if w is not None:
                    raise RecipeError(f"{where}: a chroma step keeps the size, so it takes no width")
            else:
                raise RecipeError(f"{where}: unknown op {op!r}")

    # ------------------------------------------------------- identity
    def pixel_identity(self) -> dict:
        """Everything that decides the saved pixels (not how many/when)."""
        used = {k: [_ident_step(st) for st in self.cycles[k]] for k in sorted(set(self.pattern))}
        return {
            "v": ENGINE_PIXELS_VERSION,
            "lead_in": [_ident_step(st) for st in self.lead_in],
            "cycles": used,
            "pattern": self.pattern,
            "finish": [_ident_step(st) for st in self.finish],
            "rounding": self.rounding,
            "light": self.light,
            "output": self.output,
            # absent when on (the default) so old codes stay
            **({} if self.land_on_source else {"land_on_source": False}),
            **({"land_method": self.land_method} if self.land_on_source and self.land_method != "area" else {}),
            # only matters when a model is used; absent for fp32 so old codes stay
            **({"precision": self.precision} if self.model_ids() else {}),
            # only matters with AI steps; recipes without any keep their old codes
            **({"colour_hold": self._hold_ident()} if self.holds_colour() else {}),
            # absent when off (the default) so old codes stay
            **({"soft_clip": self.soft_clip} if self.soft_clip else {}),
            # only a pass that keeps its sources' alpha: the same pass without it keeps its code
            **({"alpha": "kept"} if self.alpha_kept else {}),
        }

    def hold_strength_at(self, cycle: int) -> int:
        """The hold strength in that cycle (hold_ramp moves it; 0: the lead-in)."""
        if not self.hold_ramp:
            return self.hold_strength
        from .ramp import at
        return int(round(at(self.hold_strength, self.hold_ramp["to"], self.hold_ramp["cycles"], cycle)))

    def uses_ai(self) -> bool:
        """Any AI model, IRN or video AI step."""
        return any(st.get("op") in ("model", "irn", "vsr") for _, st in self.all_steps())

    def _hold_ident(self):
        """The colour hold as it counts for the folder code. The old-style hold
        keeps the value it always had (true), so its passes keep their codes."""
        base = {"classic": True, "off": False, "source": "every step toward the source, scaled, rounded", "curves": f"per cycle toward lead-in, {self.colour_hold}",
                "grey": "grey balance per cycle toward lead-in", "grayworld": "ffmpeg grayworld per cycle"}[self.hold_method]
        extra = self._hold_extras()
        return {"method": base, **extra} if extra else base   # only what differs: old codes stay

    def _hold_extras(self) -> dict:
        """The source / old-style hold's settings that differ from the defaults."""
        if self.hold_method not in ("source", "classic"):
            return {}
        return {k: getattr(self, k) for k, v in HOLD_DEFAULTS.items()
                if getattr(self, k) != v and (k != "hold_detail" or self.hold_method == "source")
                and (k != "hold_detail_mode" or (self.hold_method == "source" and self.hold_detail))}

    def makes_alpha(self) -> bool:
        """A step gives the frames see-through parts (transparent gaps)."""
        from .engine import makes_alpha
        return any(makes_alpha(s) for _, s in self.all_steps())

    def holds_colour(self) -> bool:
        """Any step or cycle the colour hold runs on: the old-style hold runs
        after every step in the cycles (turns, mirrors and the colour steps
        excepted); the others once at the end of a cycle (engine.cycle_held)."""
        if self.hold_method == "classic":
            return any(st.get("op") not in ("rotate", "mirror") and not unheld(st)
                       for steps in self.cycles.values() for st in steps)
        if self.hold_method == "source":   # every step, lead-in and finish too
            return any(st.get("op") not in ("rotate", "mirror") and not unheld(st)
                       for steps in [self.lead_in, self.finish, *self.cycles.values()] for st in steps)
        from .engine import cycle_held
        return any(cycle_held(steps) for steps in self.cycles.values())

    def ident(self) -> str:
        """The full hash of pixel_identity: two recipes with the same one make
        the same pixels (whatever their names, cycle counts and saves)."""
        blob = json.dumps(self.pixel_identity(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    def code(self) -> str:
        return self.ident()[:4]

    def uses_gan(self, gan_models: set[str]) -> bool:
        return any(m in gan_models for m in self.model_ids())

    def slug(self, gan_models: set[str] | None = None, max_len: int = 80) -> str:
        lead = "-".join(_step_slug(s) for s in self.lead_in) or "src"   # no lead-in: loop at the source size
        cyc = "+".join("-".join(_step_slug(s) for s in self.cycles[k]) or "same" for k in _unique(self.pattern))   # same: an empty cycle
        fin = "-".join(_step_slug(s) for s in self.finish)
        if self.land_on_source and self.land_method != "area":
            fin = (fin + "-" if fin else "") + "to" + KERNEL_SHORT.get(self.land_method, self.land_method)
        elif self.land_on_source:
            fin = fin or "area"
        else:
            fin = (fin + "-free") if fin else "free"
        flags = []
        if gan_models and self.uses_gan(gan_models):
            flags.append("GAN")
        if self.rounding == "linear":
            flags.append("rlin")
        if self.light == "encoded":
            flags.append("enc")
        if self.alpha_kept:
            flags.append("rgba")
        if self.precision == "fp32" and self.model_ids():   # half precision is the default
            flags.append("f32")
        if self.holds_colour():
            flags += {"off": ["drift"], "classic": [], "source": ["src"], "grey": ["grey"], "grayworld": ["grayworld"],
                      "curves": [f"curves{self.colour_hold}"]}[self.hold_method]
            ex = self._hold_extras()
            flags += ([{"colour": "holdC", "lightness": "holdL"}[ex["hold_space"]]] if "hold_space" in ex else []) \
                + ([f"h{ex['hold_strength']}"] if "hold_strength" in ex else []) + ([f"b{ex['hold_block']}"] if "hold_block" in ex else []) \
                + ([f"d{'copy' if 'hold_detail_mode' in ex else ''}{ex['hold_detail']}"] if "hold_detail" in ex else []) \
                + ([f"h{ex['hold_ramp']['to']}by{ex['hold_ramp']['cycles']}"] if "hold_ramp" in ex else []) \
                + ([f"a{ex['hold_alpha']}"] if "hold_alpha" in ex else []) + ([f"k{ex['hold_black']}"] if "hold_black" in ex else [])
        if self.soft_clip:
            flags.append(f"sc{self.soft_clip}")
        prefix = _clean(self.name) + "_" if self.name else ""
        tail = ("_" + "_".join(flags)) if flags else ""
        fixed = len(prefix) + len(lead) + len(fin) + len(tail) + 2
        room = max(8, max_len - fixed)
        if len(cyc) > room:
            cyc = cyc[:room - 1] + "~"
        return f"{prefix}{lead}_{cyc}_{fin}{tail}"

    def short_label(self) -> str:
        """The recipe in a few characters, for a saved loop's name when the
        recipe has no name: its lead-in and cycles, e.g. area162-near54-bicL."""
        lead = "-".join(_step_slug(s) for s in self.lead_in) or "src"
        cyc = "-".join("-".join(_step_slug(s) for s in self.cycles[k]) for k in _unique(self.pattern))
        return _clean(f"{lead}-{cyc}")

    def folder_name(self, gan_models: set[str] | None = None) -> str:
        return f"{self.slug(gan_models)}_{self.code()}"

    def runs(self, name: str, index: int) -> bool:
        """Whether cycle `name` runs at 1-based cycle index (a preset cycle
        set to run once runs only the first time the pattern gets to it)."""
        steps = self.cycles.get(name) or []
        if steps and steps[0].get("op") == "preset" and steps[0].get("once"):
            return index == self.pattern.index(name) + 1
        return True

    def cycle_at(self, index: int) -> str:
        """Cycle name for 1-based cycle index."""
        return self.pattern[(index - 1) % len(self.pattern)]

    def save_points(self) -> list[int]:
        pts = list(range(self.save_every, self.iterations + 1, self.save_every))
        if not pts or pts[-1] != self.iterations:
            pts.append(self.iterations)
        return pts


def _unique(seq):
    seen = []
    for x in seq:
        if x not in seen:
            seen.append(x)
    return seen


def _clean(s: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in "-." else "-" for ch in s.strip())
    return out.strip("-")[:30]


def _width_slug(w) -> str:
    return {"source": "S", "loop": "L", None: ""}.get(w, str(w))


UNHELD_FORMATS = ("gif", "rgb16", "palette", "fax")


def _whole(v, lo: int, hi: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


SLICE_DEFAULTS = {"lines": "columns", "band": 8, "cut": 1, "of": 2, "keep": "first", "shift": 0,
                  "stretch": "lanczos", "seams": "blend", "fill": "stretch", "level": 0, "transparent": False}
SLICE_HOLES_ONLY = ("level", "transparent")   # fill "holes" only
SLICE_STRETCH_ONLY = ("stretch", "seams")     # fill "stretch" only


def slice_check(s: dict, where: str) -> None:
    from .kernels import SLICE_FILL, SLICE_LINES, SLICE_SEAMS, SLICE_STRETCH
    extra = set(s) - set(SLICE_DEFAULTS) - {"op", "ramp", "off"}
    if extra:
        raise RecipeError(f"{where}: a cut-and-stretch step takes no {', '.join(sorted(extra))}")
    g = lambda k: s.get(k, SLICE_DEFAULTS[k])   # noqa: E731
    if g("lines") not in SLICE_LINES:
        raise RecipeError(f"{where}: cut columns, rows or both")
    if not _whole(g("band"), 1, 4096):
        raise RecipeError(f"{where}: bands are 1 to 4096 lines")
    if not _whole(g("of"), 2, 64):
        raise RecipeError(f"{where}: groups are 2 to 64 bands")
    if not _whole(g("cut"), 1, g("of") - 1):
        raise RecipeError(f"{where}: cut 1 to {g('of') - 1} bands of each {g('of')} (at least one stays)")
    if g("keep") not in ("first", "last"):
        raise RecipeError(f"{where}: keep the first or the last bands of each group")
    if not _whole(g("shift"), 0, 1 << 20):
        raise RecipeError(f"{where}: shift is a whole number of lines, 0 or more")
    if g("stretch") not in SLICE_STRETCH:
        raise RecipeError(f"{where}: stretch with one of {', '.join(SLICE_STRETCH)}")
    if g("seams") not in SLICE_SEAMS:
        raise RecipeError(f"{where}: seams blend or clean")
    if g("fill") not in SLICE_FILL:
        raise RecipeError(f"{where}: what's cut is stretched over (fill \"stretch\") or left as holes (\"holes\")")
    if g("fill") == "holes":
        lv, tr = g("level"), g("transparent")
        if not (lv == "picture" or _whole(lv, 0, 255)):
            raise RecipeError(f"{where}: the holes' level is 0 (black) to 255 (white), or \"picture\" (the picture's own colour)")
        if not (isinstance(tr, bool) or _whole(tr, 0, 100)):
            raise RecipeError(f"{where}: transparent is true, false, or how see-through the holes are (0-100 %)")
        if lv == "picture" and tr in (False, 0):
            raise RecipeError(f"{where}: holes in the picture's own colour need to be see-through "
                              "(transparent): solid, they'd be no holes at all")
    elif any(k in s for k in SLICE_HOLES_ONLY):
        raise RecipeError(f"{where}: level and transparent are for holes (fill \"holes\")")


def slice_text(s: dict) -> str:
    """A cut-and-stretch step in words."""
    g = lambda k: s.get(k, SLICE_DEFAULTS[k])   # noqa: E731
    what = {"columns": "columns", "rows": "rows", "both": "columns and rows"}[g("lines")]
    side = "last" if g("keep") == "first" else "first"
    head = f"cut {g('cut')} of {g('of')} bands of {g('band')} {what} ({side}" + (f", shifted {g('shift')}" if g("shift") else "")
    if g("fill") == "holes":
        from .kernels import see_through
        t = see_through(s)
        lv = g("level")
        colour = "the picture's colour" if lv == "picture" else {0: "black", 255: "white"}.get(lv, f"level {lv}")
        return (head + f"), left as holes of {colour}"
                + ("" if not t else ", see-through" if t >= 1 else f", {round(t * 100)}% see-through"))
    return (head + f"), stretched back with {g('stretch')}"
            + (", clean seams" if g("seams") == "clean" else ""))


# ------------------------------------------------- a preset as a cycle
# {"op": "preset", "name": "…", "recipe": {…}, "cycles": n, "once": false}: a
# cycle that runs a whole recipe (its lead-in, n of its cycles in its pattern,
# its finish) on the frames as they come, and hands on wherever its finish
# ends. Alone in its cycle. The settings for the whole pass (colour hold,
# rounding, light, past black and white, alpha, output) are the pass's own.
PRESET_KEYS = {"op", "name", "recipe", "cycles", "once"}
PASS_SETTINGS = ("rounding", "light", "hold_method", "colour_hold", *HOLD_DEFAULTS, "soft_clip", "alpha")
_SUB: dict = {}


def preset_recipe(s: dict) -> "Recipe":
    """The recipe a preset cycle runs (parsed once)."""
    blob = json.dumps(s.get("recipe"), sort_keys=True, separators=(",", ":"))
    r = _SUB.get(blob)
    if r is None:
        if not isinstance(s.get("recipe"), dict):
            raise RecipeError("a preset cycle needs the preset's recipe")
        r = Recipe.from_dict(s["recipe"])
        if len(_SUB) > 64:
            _SUB.clear()
        _SUB[blob] = r
    return r


def preset_check(s: dict, where: str) -> None:
    extra = set(s) - PRESET_KEYS
    if extra:
        raise RecipeError(f"{where}: a preset cycle takes no {', '.join(sorted(extra))}")
    try:
        sub = preset_recipe(s)
    except RecipeError as e:
        raise RecipeError(f"{where}: its preset: {e}") from None
    if any(st.get("op") == "preset" for _, st in sub.all_steps()):
        raise RecipeError(f"{where}: a preset run as a cycle can't have a preset cycle of its own")
    n = s.get("cycles")
    if not isinstance(n, int) or isinstance(n, bool) or not len(sub.pattern) <= n <= PATTERN_MAX:
        raise RecipeError(f"{where}: a preset cycle runs at least one round of its pattern "
                          f"({len(sub.pattern)} cycle{'s' if len(sub.pattern) > 1 else ''}), at most {PATTERN_MAX:,}")
    if not isinstance(s.get("once", False), bool):
        raise RecipeError(f"{where}: once is true (only the first time the pattern gets to it) or false (every time)")


def preset_differs(s: dict, outer: "Recipe") -> list[str]:
    """The preset's own settings for a whole pass that differ from the pass
    it runs in (those are the pass's: the preset's are not used)."""
    sub = preset_recipe(s)
    return [_FIELD_LABEL.get(k, k.replace("_", " ")) for k in PASS_SETTINGS if getattr(sub, k) != getattr(outer, k)]


def preset_ident(s: dict) -> dict:
    """What a preset cycle makes: its steps, pattern, cycles and landing (not
    its name, its own cycles total and saves, or its settings for a whole pass,
    which aren't used)."""
    sub = preset_recipe(s)
    pid = sub.pixel_identity()
    return {"op": "preset", "n": s["cycles"], **({"once": True} if s.get("once") else {}),
            **{k: pid[k] for k in ("lead_in", "cycles", "pattern", "finish") if k in pid},
            "land": [sub.land_on_source, sub.land_method if sub.land_on_source else None]}


def preset_text(s: dict) -> str:
    sub = preset_recipe(s)
    return (f"the preset {s.get('name') or sub.name or 'with no name'}, whole: its lead-in, {s['cycles']} of its cycles"
            f" ({pattern_text(sub.pattern)}), its finish" + (", once only" if s.get("once") else ""))


def unheld(s: dict) -> bool:
    if s.get("op") == "gaps":
        return _unheld(gaps_form(s))
    return _unheld(s)


def _unheld(s: dict) -> bool:
    """Steps the colour hold leaves alone: changing the colours is what they
    are for. Palettes and fax are made of a few exact colours, which the
    hold's correction would fill back in with thousands of others. A cut and
    stretch moves the picture: held, its colour would be pulled back to where
    things were (and its stretch blends no colour in: its weights sum to 1)."""
    if s.get("op") == "slice":
        return True
    if s.get("op") == "colour":   # kept: what it did is the point; converted back, held after (engine._uncolour)
        return not s.get("undo", True)
    return s.get("op") == "compress" and s.get("format") in UNHELD_FORMATS


def _ident_step(s: dict) -> dict:
    if s.get("op") == "preset":
        return preset_ident(s)
    if s.get("op") == "gaps":   # as the engine runs it: old passes keep their codes
        return _ident_old(gaps_form(s))
    return _ident_old(s)


def _ident_old(s: dict) -> dict:
    """A step as it counts for the folder code. Steps whose pixels changed
    carry a version, so passes made before and after don't share a folder:
    compression 2 (the grid no longer walks, the picture turns every other
    cycle), video codecs 3 (colour converted by ffmpeg again), GIF and fax 3
    (no colour hold), fixed palettes and 16-bit colour 4 (no colour hold, then
    ffmpeg's paletteuse and swscale), enhance 2 (ffmpeg's filters). Every
    other step is as written."""
    if s.get("op") == "compress":
        from .compress import VIDEO
        f = s.get("format")
        v = 4 if f in ("palette", "rgb16") else 3 if f in ("gif", "fax") or f in VIDEO else 2
        return {**s, "_v": v}
    if s.get("op") == "enhance":
        return {**s, "_v": 2}
    if s.get("op") == "slice":   # defaults written out or not, or ones its fill doesn't use: the same pixels
        holes = s.get("fill") == "holes"
        tr = s.get("transparent")
        if isinstance(tr, int) and not isinstance(tr, bool):
            s = {**s, "transparent": {0: False, 100: True}.get(tr, tr)}
        return {k: v for k, v in s.items() if SLICE_DEFAULTS.get(k, object()) != v
                and k not in (SLICE_STRETCH_ONLY if holes else SLICE_HOLES_ONLY)}
    if s.get("op") == "chroma" and s.get("up") == "nearest":   # the default, as before there was a choice
        return {k: v for k, v in s.items() if k != "up"}
    if s.get("op") == "resize" and s.get("method") in ("drop", "gaps"):   # defaults written out or not: the same pixels
        dflt = {"keep": "first", "gap": 1, "gap_level": 0, "gap_lines": "grid", "cell": 3, "transparent": False,
                "band": 1, "drop_lines": "both", "gap_at": "end"}
        tr = s.get("transparent")
        if isinstance(tr, int) and not isinstance(tr, bool):   # 0 and 100 % are false and true
            s = {**s, "transparent": {0: False, 100: True}.get(tr, tr)}
        return {k: v for k, v in s.items() if dflt.get(k, object()) != v}
    return s


def _see_slug(t) -> str:
    """Gaps' see-through in a slug: t (clear), t50 (half), nothing (solid)."""
    if isinstance(t, bool) or t in (None, 0, 100):
        return "t" if t in (True, 100) else ""
    return f"t{t}"


def _step_slug(s: dict) -> str:
    if s.get("op") == "preset":   # its name (or its own cycles), how many, and once: soft x40, softx40once
        sub = preset_recipe(s)
        nm = _clean(s.get("name") or sub.name or "")[:24] or "-".join(
            "-".join(_step_slug(x) for x in sub.cycles[k]) for k in _unique(sub.pattern))[:24]
        return f"{nm}x{s['cycles']}" + ("once" if s.get("once") else "")
    if s.get("op") == "gaps":   # as the engine runs it: old passes keep their folder names
        return _slug_old(gaps_form(s))
    return _slug_old(s)


def _slug_old(s: dict) -> str:
    from .ramp import slug as ramp_slug
    return _plain_step_slug(s) + ramp_slug(s)


def _plain_step_slug(s: dict) -> str:
    ws = _width_slug(s.get("width"))
    if s.get("op") == "resize":
        m = KERNEL_SHORT.get(s["method"], s["method"])
        if s["method"] == "dpid" and s.get("lambda", 1.0) != 1.0:
            m += f"{s['lambda']:g}"
        if s["method"] == "gaussian" and s.get("sigma", 0.5) != 0.5:
            m += f"{s['sigma']:g}"
        if s["method"] == "drop":
            m += ("L" if s.get("keep") == "last" else "") + ("" if s.get("band", 1) == 1 else f"{s['band']}b") \
                + {"both": "", "rows": "r", "columns": "c"}[s.get("drop_lines", "both")]
        if s["method"] == "gaps":
            m += ("" if s.get("width") is not None else f"c{s.get('cell', 3)}x") + f"{s.get('gap', 1)}" + _see_slug(s.get("transparent")) + ("" if not s.get("gap_level") else "vP" if s["gap_level"] == "picture" else f"v{s['gap_level']}") \
                + {"grid": "", "rows": "r", "columns": "c"}[s.get("gap_lines", "grid")] + ("s" if s.get("gap_at") == "start" else "")
        if s["method"] == "perceptual" and s.get("patch", 2) != 2:
            m += f"p{s['patch']}"
        if s.get("blur", 1.0) != 1.0:
            m += f"b{s['blur']:g}".replace(".", "p")
        if s.get("antiring"):
            m += f"ar{s['antiring']:g}".replace(".", "p")
        if s.get("antialias") is False:
            m += "NA"
        if s.get("fixed_point"):
            m += "FP"
            if s.get("phase_bits", 4) != 4 or s.get("coef_bits", 6) != 6:
                m += f"{s.get('phase_bits', 4)}.{s.get('coef_bits', 6)}"
        if s.get("gradual"):
            g = s["gradual"]
            m += "inc" + f"{g['amount']:g}".replace(".", "p") + {"px": "px", "pct": "pc", "steps": "st"}[g["by"]]
            m += "" if g.get("round", True) else "f"
        return f"{m}{ws}"
    if s.get("op") == "model":
        m = model_short(s["model"]) + (f"dn{s['dn']:g}".replace(".", "p") if "dn" in s else "")
        return f"{m}@{ws}" if ws else m
    if s.get("op") == "xbr":
        return f"xbr{s['scale']}@{ws}" if ws else f"xbr{s['scale']}"
    if s.get("op") == "edi":
        from .edi import CENTRABLE
        short = {"2xsai": "sai", "super2xsai": "ssai", "supereagle": "seagle", "superxbr": "sxbr",
                 "scale2x": "sc2x", "scale3x": "sc3x", "hqx": "hq", "scalefx": "sfx",
                 "vt-fast": "vtf", "vt-best": "vtb", "metalfx": "mfx"}.get(s["method"], s["method"])
        tag = (f"{short}{s['scale']}" + ("q" if s.get("quality") == "best" else "")
               + ("raw" if s.get("center") is False and s["method"] in CENTRABLE else ""))
        return f"{tag}@{ws}" if ws else tag
    if s.get("op") == "irn":
        v = {"plus": "P", "finetune": "F", "sain": "S", "sain-webp": "SW"}.get(s.get("variant", "standard"), "")
        tag = f"irn{v}{'D' if s['direction'] == 'down' else 'U'}{s['scale']}"
        return f"{tag}@{ws}" if ws else tag
    if s.get("op") == "vsr":
        m = s.get("model", VSR_DEFAULT).replace("basicvsr-", "bvsr")
        mem = s.get("memory", 1)
        if mem == 1:
            return m
        extra = {"forward": "f", "backward": "b"}.get(s.get("direction", "both"), "")
        extra += {"reverse": "rev", "shuffle": "shuf"}.get(s.get("order", "normal"), "")
        fl = s.get("flow", 1.0)
        return f"{m}m{mem}{extra}" + ("" if fl == 1 else f"fl{round(fl * 100)}")
    if s.get("op") == "video":
        if s["mode"] == "fields":
            return f"fld{s.get('field', 'alternate')[0]}{s.get('rebuild', 'linear')[0]}"
        d, u = s.get("down", "area"), s.get("up", "bicubic")
        return (f"sq{s.get('axis', 'x')}{round(s['factor'] * 100)}"
                f"{KERNEL_SHORT.get(d, d)}{KERNEL_SHORT.get(u, u)}")
    if s.get("op") == "rotate":
        return (f"t{s['angle']:g}".replace(".", "p").replace("-", "m")
                + {"bicubic": "", "bilinear": "bl", "nearest": "nn"}[s.get("resample", "bicubic")])
    if s.get("op") == "mirror":
        return f"m{s.get('axis', 'x')}"
    if s.get("op") == "compress":
        from .compress import slug as compress_slug
        return compress_slug(s)
    if s.get("op") == "enhance":
        from .enhance import slug as enhance_slug
        return enhance_slug(s)
    if s.get("op") == "colour":
        from .recolour import slug as colour_slug
        return colour_slug(s)
    if s.get("op") == "slice":
        g = lambda k: s.get(k, SLICE_DEFAULTS[k])   # noqa: E731
        st = g("stretch")
        holes = g("fill") == "holes"
        lv = g("level")
        return (f"cut{g('band')}{'c' if g('lines') == 'columns' else 'r' if g('lines') == 'rows' else 'b'}"
                + ("" if (g("cut"), g("of")) == (1, 2) else f"{g('cut')}o{g('of')}")
                + ("L" if g("keep") == "last" else "") + (f"s{g('shift')}" if g("shift") else "")
                + (("H" + ("" if not lv else "vP" if lv == "picture" else f"v{lv}") + _see_slug(g("transparent"))) if holes else
                   ("" if st == "lanczos" else KERNEL_SHORT.get(st, st)) + ("C" if g("seams") == "clean" else "")))
    if s.get("op") == "chroma":
        mx = "" if s.get("matrix", "601") == "601" else s["matrix"]
        upm = {"nearest": "", "bilinear": "bl", "cosited": "cs"}.get(s.get("up", "nearest"), "")
        return f"c{s.get('mode', '420')}{mx}{upm}"
    return f"{s.get('op')}{ws}"


_SHORT = [("realesrgan-x4plus-anime", "esrAnime4"), ("realesrgan-x4plus", "esrgan4"),
          ("realesrgan-x2plus", "esrgan2"), ("realesrnet-x4", "esrnet4"),
          ("realesr-animevideov3", "avv3"), ("realesr-general-wdn-x4v3", "genwdn4"),
          ("realesr-general-x4v3", "gen4"),
          ("w2x-cunet-denoise-", "w2xdn"), ("w2x-", "w2x"), ("rcugan-", "cug"), ("dropin-", "d")]


VSR_DEFAULT = "basicvsr-reds4"

# Steps that make their own size (a model's x4, xBR's x2...). Changing the
# size is always a resize step of its own, with its method named.
OWN_SIZE_OPS = ("model", "xbr", "edi", "irn", "vsr")


def split_landing(steps) -> list[dict]:
    out = []
    for st in steps or []:
        st = dict(st)
        if st.get("op") in OWN_SIZE_OPS and "width" in st:
            w = st.pop("width")
            out.append(st)
            if w is not None:
                out.append({"op": "resize", "method": "area", "width": w})
        else:
            out.append(st)
    return out


def irn_id(step: dict) -> str:
    """Model id for an IRN step: irn-x4, irnplus-x4, irn-x2-finetune ..."""
    v = step.get("variant", "standard")
    if v == "sain":
        return f"sain-x{step['scale']}-jpeg"
    if v == "sain-webp":
        return f"sain-x{step['scale']}-webp"
    if v == "plus":
        return f"irnplus-x{step['scale']}"
    if v == "finetune":
        return f"irn-x{step['scale']}-finetune"
    return f"irn-x{step['scale']}"


def model_short(mid: str) -> str:
    """Short readable model code for folder names, e.g. w2xcunetn1, avv3, cugx2dn3."""
    for pre, short in _SHORT:
        if mid.startswith(pre):
            rest = mid[len(pre):]
            return (short + "".join(ch for ch in rest if ch.isalnum()))[:14]
    return "".join(ch for ch in mid if ch.isalnum())[:14]


# ------------------------------------------------------- comparing recipes
_FIELD_LABEL = {"name": "name", "iterations": "cycles total", "save_every": "save every", "pattern": "pattern",
                "land_on_source": "ends at the source size", "land_method": "lands on the source size with", "hold_method": "colour hold",
                "colour_hold": "curves hold levels", "hold_space": "what the hold holds", "hold_strength": "hold strength",
                "hold_block": "hold block size", "hold_detail": "detail hold", "hold_detail_mode": "detail hold mode", "hold_ramp": "hold strength ramp",
                "alpha": "the sources' alpha", "hold_alpha": "hold leaves out source pixels less visible than (%)", "hold_black": "hold leaves out source pixels darker than level", "soft_clip": "soft clip", "rounding": "rounding", "light": "plain resizes",
                "precision": "AI models", "output": "saved as"}
_NO_PIXELS = {"name", "iterations", "save_every"}   # change how long and how often, not what a cycle makes


def _step_text(st: dict) -> str:
    if st.get("op") == "preset":
        try:
            return preset_text(st) + f" (code {Recipe.from_dict(st['recipe']).code()})"
        except RecipeError:
            return "a preset cycle"
    rest = ", ".join(f"{k} {json.dumps(v) if isinstance(v, (dict, list)) else v}" for k, v in st.items() if k != "op")
    return f"{st.get('op')} ({rest})" if rest else str(st.get("op"))


def _steps_diff(where: str, a: list, b: list) -> list[str]:
    import difflib
    ka, kb = [json.dumps(s, sort_keys=True) for s in a], [json.dumps(s, sort_keys=True) for s in b]
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ka, kb, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":   # changed steps side by side, then what's left over on either side
            m = min(i2 - i1, j2 - j1)
            for k in range(m):
                sa, sb = a[i1 + k], b[j1 + k]
                if sa.get("op") == sb.get("op"):
                    ch = [f"{f} {sa.get(f, '–')} → {sb.get(f, '–')}" for f in sorted(set(sa) | set(sb))
                          if f != "op" and sa.get(f) != sb.get(f)]
                    out.append(f"{where}, step {i1 + k + 1} ({sa.get('op')}): " + "; ".join(ch))
                else:
                    out.append(f"{where}, step {i1 + k + 1}: {_step_text(sa)} → {_step_text(sb)}")
            i1, j1 = i1 + m, j1 + m
        for k in range(i1, i2):
            out.append(f"{where}, step {k + 1}: only in the first: {_step_text(a[k])}")
        for k in range(j1, j2):
            out.append(f"{where}, step {k + 1}: only in the second: {_step_text(b[k])}")
    return out


def recipe_differences(a: dict, b: dict) -> list[dict]:
    """What differs between two recipes, read the way they run (older
    recipes migrated first): [{"what", "pixels"}], "pixels" False for what
    only changes how many cycles run and when they're saved."""
    ra, rb = Recipe.from_dict(a).to_dict(), Recipe.from_dict(b).to_dict()
    out = []

    def add(texts, pixels=True):
        out.extend({"what": t, "pixels": pixels} for t in texts)
    add(_steps_diff("lead-in", ra["lead_in"], rb["lead_in"]))
    for k in sorted(set(ra["cycles"]) | set(rb["cycles"])):
        if k not in rb["cycles"]:
            add([f"cycle {k}: only in the first"])
        elif k not in ra["cycles"]:
            add([f"cycle {k}: only in the second"])
        else:
            add(_steps_diff(f"cycle {k}", ra["cycles"][k], rb["cycles"][k]))
    add(_steps_diff("finish", ra["finish"], rb["finish"]))
    curves = "curves" in (ra["hold_method"], rb["hold_method"])
    for f, label in _FIELD_LABEL.items():
        if f == "colour_hold" and not curves:
            continue
        if f in HOLD_DEFAULTS and not {ra["hold_method"], rb["hold_method"]} & {"source", "classic"}:
            continue
        va, vb = (ra.get(f, "area"), rb.get(f, "area")) if f == "land_method" else (ra[f], rb[f])
        if f == "pattern":
            va, vb = pattern_text(va), pattern_text(vb)
        elif f == "output":
            va, vb = json.dumps(va, sort_keys=True), json.dumps(vb, sort_keys=True)
        if va != vb:
            add([f"{label}: {va if va != '' else '–'} → {vb if vb != '' else '–'}"], f not in _NO_PIXELS)
    return out


CHANGE_TAG_MAX = 2   # changes named in a "what changed" tag; the rest: -more


def change_tag(a: dict, b: dict) -> str:
    """What changes the pixels from recipe a to recipe b, in a few words for
    a name: a changed or added step by its short name (near40, jpg30420), a
    step taken out as no + its name (nonear80), a cycle added by its first
    step, taken out as noB, the pattern as pat2A-B, a setting for the whole
    pass by its folder-name flag (h60, curves4, rlin, png ...). The first
    CHANGE_TAG_MAX, joined with '-', then -more. '' when nothing that makes
    the pixels changed."""
    ra, rb = Recipe.from_dict(a), Recipe.from_dict(b)
    da, db = ra.to_dict(), rb.to_dict()
    tok: list[str] = []
    same = lambda x, y: json.dumps(_ident_step(x), sort_keys=True) == json.dumps(_ident_step(y), sort_keys=True)  # noqa: E731
    word = lambda s: _clean(_step_slug(s)).replace("_", "-")  # noqa: E731

    def steps(x, y):
        for i in range(max(len(x), len(y))):
            if i >= len(y):
                tok.append("no" + word(x[i]))
            elif i >= len(x) or not same(x[i], y[i]):
                tok.append(word(y[i]))
    steps(da["lead_in"], db["lead_in"])
    for k in sorted(set(da["cycles"]) | set(db["cycles"])):
        if k not in db["cycles"]:
            tok.append(f"no{k}")
        elif k not in da["cycles"]:
            tok.append(word(db["cycles"][k][0]) if db["cycles"][k] else f"empty{k}")
        else:
            steps(da["cycles"][k], db["cycles"][k])
    steps(da["finish"], db["finish"])
    if da["pattern"] != db["pattern"]:
        tok.append("pat" + re.sub(r"\s*-\s*", "-", pattern_text(db["pattern"])).replace(" ", ""))
    flag = {"rounding": lambda v: "rlin" if v == "linear" else "rsrgb", "light": lambda v: "enc" if v == "encoded" else "lin",
            "hold_method": lambda v: {"off": "drift"}.get(v, v), "colour_hold": lambda v: f"curves{v}",
            "hold_space": lambda v: {"colour": "holdC", "lightness": "holdL"}.get(v, "holdAll"),
            "hold_strength": lambda v: f"h{v}", "hold_block": lambda v: f"b{v}", "hold_detail": lambda v: f"d{v}",
            "hold_detail_mode": lambda v: f"d{v}", "hold_alpha": lambda v: f"a{v}", "hold_black": lambda v: f"k{v}",
            "hold_ramp": lambda v: f"h{v['to']}by{v['cycles']}" if v else "noramp", "soft_clip": lambda v: f"sc{v}",
            "alpha": lambda v: "alpha" + v, "land_on_source": lambda v: "tosrc" if v else "free",
            "land_method": lambda v: "to" + KERNEL_SHORT.get(v, v)}
    classic = {ra.hold_method, rb.hold_method} & {"source", "classic"}
    for k, f in flag.items():
        if k in HOLD_DEFAULTS and not classic or k == "colour_hold" and "curves" not in (ra.hold_method, rb.hold_method):
            continue
        va, vb = da.get(k, "area" if k == "land_method" else None), db.get(k, "area" if k == "land_method" else None)
        if va != vb:
            tok.append(f(vb))
    oa, ob = da["output"], db["output"]
    if oa.get("format") != ob.get("format"):
        tok.append(ob.get("format", "webp"))
    elif ob.get("format", "webp") == "webp":
        if oa.get("quality", 95) != ob.get("quality", 95):
            tok.append(f"q{ob.get('quality', 95):g}")
        if oa.get("sharp_yuv", True) != ob.get("sharp_yuv", True):
            tok.append("sharp" if ob.get("sharp_yuv", True) else "nosharp")
    tok = list(dict.fromkeys(tok))
    return "-".join(tok[:CHANGE_TAG_MAX] + (["more"] if len(tok) > CHANGE_TAG_MAX else []))

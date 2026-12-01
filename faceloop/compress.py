"""Lossy compression as a step: each frame is saved in memory in an old (or
not so old) format and read back, the way a real file would be. Every frame
is done on its own (video codecs make every frame a keyframe), so a batch
gives the same result however it is split.

The picture never moves: frames are padded (edge pixels repeated) to the
size a format needs and cropped back. With the grid shifting, the padding
at the top left changes from cycle to cycle, so the block edges fall on
other lines each cycle instead of digging into the same ones.

Formats
  jpeg            quality 1-100, colour 444 / 422 / 420
  webp            lossy WebP, quality 0-100 (Pillow's default 80)
  gif             a palette of 2-256 colours (median cut, max coverage or
                  fast octree), dithered or not (not by default: before the
                  dither could be switched on, it never was, whatever the box said)
  rgb16           16-bit colour: 555 (Mac "thousands") or 565, optionally
                  with an ordered (Bayer 4x4) dither
  video codecs    (need PyAV) mpeg1 (Video CD), h261, h263 (video calls),
                  flv (Sorenson Spark, early Flash), rv10 / rv20 (RealVideo),
                  with a quality 1-100; cinepak, roq (id RoQ), svq1
                  (Sorenson Video, QuickTime) with an optional quality (left
                  out: the encoder's own default, as before); cinepak also
                  strips per frame; msvideo1 (no settings at all in ffmpeg);
                  dv_pal (4:2:0), dv_ntsc (4:1:1): a fixed rate, but a dead
                  zone (how much fine detail is dropped, ffmpeg's 7 by default)

Any format can also run at a size ("at": fit inside a width and/or height,
the way these codecs ran at 352x240 or 176x144): the engine shrinks the
frames there, compresses, and enlarges them back to where they were.
"""
from __future__ import annotations

import io
import os
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import torch

# format -> (ffmpeg encoder, pixel multiple, tile size or None, container for muxing or None, quality)
# quality: "q" a fixed quantiser (qmin = qmax), "frame" the frame's own quality
# (what ffmpeg's -q:v sets; these encoders read only that), None none at all
VIDEO = {
    "mpeg1": ("mpeg1video", 16, None, None, "q"),
    "h261": ("h261", 16, (176, 144), None, "q"),
    "h263": ("h263", 16, (176, 144), None, "q"),
    "flv": ("flv", 16, None, None, "q"),
    "rv10": ("rv10", 16, None, "rm", "q"),
    "rv20": ("rv20", 16, None, "rm", "q"),
    "cinepak": ("cinepak", 4, None, None, "frame"),
    "msvideo1": ("msvideo1", 4, None, None, None),
    "roq": ("roqvideo", 16, None, None, "frame"),
    "svq1": ("svq1", 16, None, None, "frame"),
    "dv_pal": ("dvvideo", 16, (720, 576), None, None),
    "dv_ntsc": ("dvvideo", 16, (720, 480), None, None),
}
STRIPS = (1, 2, 3, 4, 8, 16, 32)   # Cinepak strips per frame (1-3 is what 90s players took)
FF_QP2LAMBDA = 118
FORMATS = ("jpeg", "webp", "gif", "rgb16") + tuple(VIDEO)
PALETTES = ("mediancut", "maxcoverage", "octree")
SUBSAMPLING = {"444": 0, "422": 1, "420": 2}
GRID_SHIFT = ("jpeg", "webp") + tuple(VIDEO)


def takes_quality(fmt: str) -> bool:
    """Whether the quality setting does anything here (frame-quality codecs
    only where PyAV lets faceloop set it: see frame_quality_ok)."""
    if fmt in ("jpeg", "webp"):
        return True
    if fmt not in VIDEO:
        return False
    kind = VIDEO[fmt][4]
    return kind == "q" or (kind == "frame" and frame_quality_ok())


_FQ_OFFSET: int | None | bool = False   # False: not looked for yet


def _frame_quality_offset() -> int | None:
    """Where AVFrame.quality is, found on a fresh frame by its neighbours: PyAV
    has no way to set it, and Cinepak, RoQ and SVQ1 read their quality only
    from there. Checked against what's around it (width and height, pts,
    pkt_dts unset, time base 0/1, quality 0); None if anything doesn't match."""
    global _FQ_OFFSET
    if _FQ_OFFSET is not False:
        return _FQ_OFFSET
    _FQ_OFFSET = None
    try:
        import ctypes
        import av
        f = av.VideoFrame(48, 32, "yuv420p")
        addr = ctypes.c_void_p.from_address(id(f) + 24).value   # PyObject head, vtable, then AVFrame *ptr
        if not addr:
            return None
        i32 = lambda o: ctypes.c_int32.from_address(addr + o).value   # noqa: E731
        i64 = lambda o: ctypes.c_int64.from_address(addr + o).value   # noqa: E731
        if (i32(104), i32(108)) != (48, 32):
            return None
        mark = 0x1F2E3D4C5B6A
        f.pts = mark
        for o in range(112, 400, 8):
            if i64(o) == mark and i64(o + 8) == -0x8000000000000000 and (i32(o + 16), i32(o + 20)) == (0, 1):
                q = o + 24 + (8 if av.library_versions["libavutil"][0] < 59 else 0)   # picture numbers before 7.0
                if i32(q) == 0:
                    _FQ_OFFSET = q
                break
    except Exception:
        _FQ_OFFSET = None
    return _FQ_OFFSET


def _set_frame_quality(frame, lam: int) -> None:
    import ctypes
    addr = ctypes.c_void_p.from_address(id(frame) + 24).value
    ctypes.c_int32.from_address(addr + _frame_quality_offset()).value = lam


_FQ_OK: bool | None = None


def frame_quality_ok() -> bool:
    """Whether setting the frame quality works here: SVQ1 at its best and its
    worst must come out different, or the setting is left alone."""
    global _FQ_OK
    if _FQ_OK is None:
        _FQ_OK = False
        try:
            if _frame_quality_offset() is not None and "svq1" in available():
                rng = np.random.default_rng(1)
                a = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
                _FQ_OK = not np.array_equal(_video_one(a, "svq1", 100), _video_one(a, "svq1", 1))
        except Exception:
            _FQ_OK = False
    return _FQ_OK


def needs_av(fmt: str) -> bool:
    return fmt in VIDEO


def have_av() -> bool:
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False


_AVAILABLE: tuple | None = None


def available() -> tuple:
    """The formats this machine can run (video codecs need PyAV, with the
    encoder and decoder in its ffmpeg)."""
    global _AVAILABLE
    if _AVAILABLE is None:
        from PIL import features
        ok = ["jpeg"] + (["webp"] if features.check("webp") else []) + ["gif", "rgb16"]
        try:
            import av
            for fmt, (name, *_rest) in VIDEO.items():
                try:
                    av.codec.Codec(name, "w")
                    av.codec.Codec(name, "r")
                    ok.append(fmt)
                except Exception:
                    pass
        except ImportError:
            pass
        _AVAILABLE = tuple(ok)
    return _AVAILABLE


def check(fmt: str, step: dict | None = None) -> None:
    from .recipe import RecipeError
    if fmt not in available():
        raise RecipeError(f"{fmt} compression isn't available here: it needs PyAV (use Update, or pip install av)"
                          if not have_av() else f"this PyAV's ffmpeg has no {fmt} codec")
    if step and "quality" in step and fmt in VIDEO and VIDEO[fmt][4] == "frame" and not frame_quality_ok():
        raise RecipeError(f"{NAMES[fmt]}'s quality can't be set with this PyAV: leave it out (the encoder's own default)")


def fit_size(w: int, h: int, at: dict) -> tuple[int, int]:
    """The size a frame is compressed at: a percentage of it, or fitted inside
    at's width and/or height, keeping its shape (the picture never moves)."""
    if at.get("percent"):
        k = at["percent"] / 100
    else:
        sx = at["width"] / w if at.get("width") else None
        sy = at["height"] / h if at.get("height") else None
        k = min(v for v in (sx, sy) if v is not None)
    return max(2, int(w * k + 0.5)), max(2, int(h * k + 0.5))   # halves up, as the page shows it


def block_size(step: dict) -> int:
    if step["format"] == "jpeg":
        return 8 if step.get("subsampling", "420") == "444" else 16
    return 16


def grid_offset(step: dict, cycle: int) -> tuple[int, int]:
    """How far the block grid moves this cycle (x, y). 0 in the lead-in and
    the finish (cycle 0); steps the two directions by different amounts so
    the offsets don't just walk along a diagonal."""
    if step["format"] not in GRID_SHIFT or cycle <= 0:
        return 0, 0
    b = block_size(step)
    return (cycle * 5) % b, (cycle * 3) % b


def _qscale(quality) -> int:
    """quality 1..100 -> MPEG-style quantiser 31 (worst) .. 2 (best)."""
    q = min(100, max(1, int(quality)))
    return int(round(31 - (q - 1) * 29 / 99))


def _pad(a: np.ndarray, top: int, left: int, h: int, w: int) -> np.ndarray:
    """Edge-repeat a (H, W, 3) frame so it starts `top`, `left` in and is h x w."""
    H, W = a.shape[:2]
    return np.pad(a, ((top, h - H - top), (left, w - W - left), (0, 0)), mode="edge")


def _jpeg(a: np.ndarray, step: dict) -> np.ndarray:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=int(step.get("quality", 50)),
                            subsampling=SUBSAMPLING[step.get("subsampling", "420")])
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"))


def _webp(a: np.ndarray, step: dict) -> np.ndarray:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "WEBP", quality=int(step.get("quality", 80)), method=4)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"))


def _gif(a: np.ndarray, step: dict) -> np.ndarray:
    """Pillow ignores dithering while it builds a palette, so the palette is
    made first and the frame mapped onto it, dithered or not."""
    from PIL import Image
    im = Image.fromarray(a)
    method = {"mediancut": Image.Quantize.MEDIANCUT, "maxcoverage": Image.Quantize.MAXCOVERAGE,
              "octree": Image.Quantize.FASTOCTREE}[step.get("palette", "mediancut")]
    q = im.quantize(colors=int(step.get("colours", 256)), method=method)
    if step.get("dither", False):
        q = im.quantize(palette=q, dither=Image.Dither.FLOYDSTEINBERG)
    buf = io.BytesIO()
    q.save(buf, "GIF")
    buf.seek(0)
    with Image.open(buf) as g:
        return np.asarray(g.convert("RGB"))


_BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16


def _rgb16(a: np.ndarray, step: dict) -> np.ndarray:
    bits = (5, 6, 5) if step.get("depth", "555") == "565" else (5, 5, 5)
    out = np.empty_like(a)
    H, W = a.shape[:2]
    # ordered dither: the 4x4 Bayer threshold instead of rounding at 0.5, so
    # in-between colours become a fine cross-hatch, as 90s Macs and PCs drew them
    t = np.tile(_BAYER4, (-(-H // 4), -(-W // 4)))[:H, :W] if step.get("dither") == "ordered" else 0.5
    for c, b in enumerate(bits):
        levels = (1 << b) - 1
        v = np.minimum(np.floor(a[..., c].astype(np.float32) * levels / 255 + t), levels)   # nearest level
        out[..., c] = np.floor(v * 255 / levels + 0.5).astype(np.uint8)    # back, as a display would
    return out


def _video_one(a: np.ndarray, fmt: str, quality, step: dict | None = None) -> np.ndarray:
    import av
    name, _, _, container, qkind = VIDEO[fmt]
    step = step or {}
    h, w = a.shape[:2]
    opts = {}
    if qkind == "q":
        q = _qscale(quality)
        opts = {"qmin": str(q), "qmax": str(q)}
    if fmt == "cinepak" and step.get("strips"):
        # strips under 4 rows crash ffmpeg's encoder (32 strips on 96 rows): small frames get fewer
        n = max(1, min(int(step["strips"]), h // 4))
        opts.update(min_strips=str(n), max_strips=str(n))
    if fmt.startswith("dv_") and "deadzone" in step:
        opts["quant_deadzone"] = str(step["deadzone"])
    pix = {"dv_pal": "yuv420p", "dv_ntsc": "yuv411p"}.get(fmt)
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format="rgb24")
    if container:   # these decoders need what the container carries
        buf = io.BytesIO()
        with av.open(buf, "w", format=container) as oc:
            s = oc.add_stream(name, rate=25)
            s.width, s.height = w, h
            s.pix_fmt = pix or s.codec_context.codec.video_formats[0].name
            s.codec_context.options = opts
            for p in s.encode(frame):
                oc.mux(p)
            for p in s.encode(None):
                oc.mux(p)
        buf.seek(0)
        with av.open(buf, "r") as ic:
            return next(ic.decode(video=0)).to_ndarray(format="rgb24")
    c = av.CodecContext.create(name, "w")
    c.width, c.height = w, h
    c.pix_fmt = pix or c.codec.video_formats[0].name
    c.time_base = Fraction(1, 25)
    c.framerate = 25
    c.options = opts
    frame = frame.reformat(format=c.pix_fmt)
    if qkind == "frame" and quality is not None:
        _set_frame_quality(frame, _qscale(quality) * FF_QP2LAMBDA)
    packets = list(c.encode(frame)) + list(c.encode(None))
    d = av.CodecContext.create(name, "r")
    d.width, d.height = w, h
    out = []
    for p in packets:
        out += d.decode(p)
    if not out:
        out += d.decode(None)
    return out[0].to_ndarray(format="rgb24")


def _video(a: np.ndarray, step: dict) -> np.ndarray:
    fmt = step["format"]
    _, mult, tile, _, _ = VIDEO[fmt]
    q = step.get("quality", 50 if VIDEO[fmt][4] == "q" else None)
    if tile is None:
        return _video_one(a, fmt, q, step)
    tw, th = tile
    H, W = a.shape[:2]
    rows, cols = -(-H // th), -(-W // tw)
    big = _pad(a, 0, 0, rows * th, cols * tw)
    out = np.empty_like(big)
    for r in range(rows):
        for c in range(cols):
            out[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = _video_one(
                big[r * th:(r + 1) * th, c * tw:(c + 1) * tw], fmt, q, step)
    return out


def compress_frame(a: np.ndarray, step: dict, cycle: int = 0) -> np.ndarray:
    """One (H, W, 3) uint8 frame through the format and back."""
    fmt = step["format"]
    if fmt == "gif":
        return _gif(a, step)
    if fmt == "rgb16":
        return _rgb16(a, step)
    H, W = a.shape[:2]
    dx, dy = grid_offset(step, cycle)
    mult = 8 if fmt == "jpeg" else 16 if fmt == "webp" else VIDEO[fmt][1]
    ph, pw = -(-(H + dy) // mult) * mult, -(-(W + dx) // mult) * mult
    padded = _pad(a, dy, dx, ph, pw)
    y = _jpeg(padded, step) if fmt == "jpeg" else _webp(padded, step) if fmt == "webp" else _video(padded, step)
    return np.ascontiguousarray(y[dy:dy + H, dx:dx + W])


_POOL: ThreadPoolExecutor | None = None


def compress(x: torch.Tensor, step: dict, cycle: int = 0) -> torch.Tensor:
    """(N, 3, H, W) encoded floats in 0..1 -> the same after the format."""
    global _POOL
    check(step["format"], step)
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1)))
    u8 = (x.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    outs = list(_POOL.map(lambda a: compress_frame(a, step, cycle), list(u8)))
    y = torch.from_numpy(np.stack(outs)).permute(0, 3, 1, 2).to(x.device, torch.float32) / 255.0
    return y


NAMES = {"jpeg": "JPEG", "webp": "WebP", "gif": "GIF palette", "rgb16": "16-bit colour", "mpeg1": "MPEG-1", "h261": "H.261",
         "h263": "H.263", "flv": "Sorenson Spark", "rv10": "RealVideo 1", "rv20": "RealVideo 2",
         "cinepak": "Cinepak", "msvideo1": "MS Video 1", "roq": "RoQ", "svq1": "Sorenson Video",
         "dv_pal": "DV PAL", "dv_ntsc": "DV NTSC"}


def describe(s: dict) -> str:
    """A compression step in words, for labels and the log."""
    return _describe(s) + describe_at(s)


def _describe(s: dict) -> str:
    f = s["format"]
    if f == "jpeg":
        return f"JPEG q{s.get('quality', 50)} {s.get('subsampling', '420')}"
    if f == "webp":
        return f"WebP q{s.get('quality', 80)}"
    if f == "gif":
        pal = {"mediancut": "", "maxcoverage": " max coverage", "octree": " octree"}[s.get("palette", "mediancut")]
        return f"GIF {s.get('colours', 256)} colours{pal}" + (" dithered" if s.get("dither") else "")
    if f == "rgb16":
        return f"16-bit {s.get('depth', '555')}" + (" dithered" if s.get("dither") == "ordered" else "")
    out = NAMES[f]
    if VIDEO[f][4] == "q" or "quality" in s:
        out += f" q{s.get('quality', 50)}"
    if s.get("strips"):
        out += f" {s['strips']} strips"
    if "deadzone" in s:
        out += f" dead zone {s['deadzone']}"
    return out


def describe_at(s: dict) -> str:
    at = s.get("at")
    if not at:
        return ""
    box = f"{at['percent']:g}%" if at.get("percent") else "×".join(str(at.get(k) or "any") for k in ("width", "height"))
    return f" at {box} ({at.get('down', 'area')}/{at.get('up', 'bicubic')})"


def slug(s: dict) -> str:
    return _slug(s) + _slug_at(s)


def _slug_at(s: dict) -> str:
    at = s.get("at")
    if not at:
        return ""
    from .recipe import KERNEL_SHORT
    d, u = at.get("down", "area"), at.get("up", "bicubic")
    box = f"{at['percent']:g}pc".replace(".", "p") if at.get("percent") else f"{at.get('width') or ''}x{at.get('height') or ''}"
    return f"@{box}{KERNEL_SHORT.get(d, d)}{KERNEL_SHORT.get(u, u)}"


def _slug(s: dict) -> str:
    f = s["format"]
    short = {"jpeg": "jpg", "webp": "wbp", "gif": "gif", "rgb16": "r16", "mpeg1": "m1v", "h261": "h261", "h263": "h263",
             "flv": "spark", "rv10": "rv1", "rv20": "rv2", "cinepak": "cvid", "msvideo1": "msv1", "roq": "roq",
             "svq1": "svq1", "dv_pal": "dvp", "dv_ntsc": "dvn"}[f]
    if f == "jpeg":
        return f"{short}{s.get('quality', 50)}{s.get('subsampling', '420')}"
    if f == "webp":
        return f"{short}{s.get('quality', 80)}"
    if f == "gif":
        # "nd" kept for steps saved with dither false, so their folder names stay
        pal = {"mediancut": "", "maxcoverage": "mc", "octree": "oct"}[s.get("palette", "mediancut")]
        return f"{short}{s.get('colours', 256)}{pal}" + ("d" if s.get("dither") else "nd" if s.get("dither") is False else "")
    if f == "rgb16":
        return f"{short}{s.get('depth', '555')}" + ("od" if s.get("dither") == "ordered" else "")
    out = short + (str(s.get("quality", 50)) if VIDEO[f][4] == "q" or "quality" in s else "")
    if s.get("strips"):
        out += f"s{s['strips']}"
    if "deadzone" in s:
        out += f"dz{s['deadzone']}"
    return out


def validate(s: dict, where: str) -> None:
    from .recipe import RecipeError
    f = s.get("format")
    if f not in FORMATS:
        raise RecipeError(f"{where}: compression format must be one of {', '.join(FORMATS)}")
    allowed = {"op", "format", "at"}
    if "at" in s:
        from .kernels import METHODS as KMETHODS
        at = s["at"]
        if not isinstance(at, dict) or set(at) - {"width", "height", "percent", "down", "up"}:
            raise RecipeError(f"{where}: 'at' takes width, height (or percent), down and up")
        if "percent" in at:
            pc = at["percent"]
            if "width" in at or "height" in at:
                raise RecipeError(f"{where}: compress at a percentage or at a width/height, not both")
            if not isinstance(pc, (int, float)) or isinstance(pc, bool) or not 1 <= pc <= 100:
                raise RecipeError(f"{where}: the percentage to compress at must be 1 to 100")
        else:
            dims = [at.get(k) for k in ("width", "height") if at.get(k) is not None]
            if not dims or any(not isinstance(v, int) or isinstance(v, bool) or not 8 <= v <= 8192 for v in dims):
                raise RecipeError(f"{where}: compressing at a size needs a width and/or height of 8 to 8192, or a percent")
        for k, dflt, extra in (("down", "area", ("dpid",)), ("up", "bicubic", ())):
            if at.get(k, dflt) not in KMETHODS + extra:
                raise RecipeError(f"{where}: unknown {k} method {at.get(k)!r} for compressing at a size")
    if f in ("jpeg", "webp") or (f in VIDEO and VIDEO[f][4] == "q") or (f in VIDEO and VIDEO[f][4] == "frame" and "quality" in s):
        allowed.add("quality")
        q = s.get("quality", 50)
        lo = 0 if f == "webp" else 1
        if not isinstance(q, int) or isinstance(q, bool) or not lo <= q <= 100:
            raise RecipeError(f"{where}: compression quality must be a whole number from {lo} to 100")
    if f == "jpeg":
        allowed.add("subsampling")
        if s.get("subsampling", "420") not in SUBSAMPLING:
            raise RecipeError(f"{where}: JPEG colour must be 444, 422 or 420")
    if f == "gif":
        allowed |= {"colours", "dither", "palette"}
        if s.get("palette", "mediancut") not in PALETTES:
            raise RecipeError(f"{where}: GIF palette must be one of {', '.join(PALETTES)}")
        c = s.get("colours", 256)
        if not isinstance(c, int) or isinstance(c, bool) or not 2 <= c <= 256:
            raise RecipeError(f"{where}: GIF colours must be 2 to 256")
        if not isinstance(s.get("dither", True), bool):
            raise RecipeError(f"{where}: GIF dither is true or false")
    if f == "cinepak":
        allowed.add("strips")
        if "strips" in s and s["strips"] not in STRIPS:
            raise RecipeError(f"{where}: Cinepak strips must be one of {', '.join(map(str, STRIPS))}")
    if f in ("dv_pal", "dv_ntsc"):
        allowed.add("deadzone")
        dz = s.get("deadzone", 7)
        if not isinstance(dz, int) or isinstance(dz, bool) or not 0 <= dz <= 1024:
            raise RecipeError(f"{where}: DV dead zone must be a whole number from 0 to 1024")
    if f == "rgb16":
        allowed |= {"depth", "dither"}
        if s.get("dither", "none") not in ("none", "ordered"):
            raise RecipeError(f"{where}: 16-bit colour dither must be none or ordered")
        if s.get("depth", "555") not in ("555", "565"):
            raise RecipeError(f"{where}: 16-bit colour depth must be 555 or 565")
    extra = set(s) - allowed
    if extra:
        raise RecipeError(f"{where}: {NAMES[f]} compression doesn't take {', '.join(sorted(extra))}")

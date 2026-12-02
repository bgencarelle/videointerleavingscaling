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
  webp            lossy WebP, quality 0-100 (Pillow's default 80); with
                  faceloop's libwebp also its edge (loop) filter: strength
                  0-100 (60) and sharpness 0 (sharpest) - 7 (softest)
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
  h264            (x264, every frame a keyframe) quality 1-100 (a fixed
                  quantiser, 51 worst .. 10), deblocking -6 (block edges kept
                  hard) .. 6 (smoothed), 0 by default, or off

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
    "h264": ("libx264", 16, None, None, "x264"),
    # more of the real thing, each through its own encoder and decoder
    "mpeg2": ("mpeg2video", 16, None, None, "q"),
    "mpeg4": ("mpeg4", 16, None, None, "q"),
    "msmpeg4v2": ("msmpeg4v2", 16, None, None, "q"),
    "msmpeg4v3": ("msmpeg4", 16, None, None, "q"),
    "wmv7": ("wmv1", 16, None, None, "q"),
    "wmv8": ("wmv2", 16, None, None, "q"),
    "mjpeg": ("mjpeg", 16, None, None, "q"),
    "rpza": ("rpza", 4, None, None, None),
    "vp8": ("libvpx", 16, None, None, "vpx"),
    "vp9": ("libvpx-vp9", 16, None, None, "vpx"),
    "av1": ("libsvtav1", 16, None, None, "av1"),
}
QKINDS = ("q", "x264", "vpx", "av1")   # always take a quality
DECODERS = {"libx264": "h264", "libvpx": "vp8", "libvpx-vp9": "vp9", "libsvtav1": "libdav1d"}   # encoders whose decoder has another name
STILLS = ("jpeg", "webp", "jpeg2000", "avif", "gif", "rgb16", "palette", "fax")


def _hexes(*hs):
    return [tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) for h in hs]


def _mac8():
    """The Mac OS 8-bit system palette: the 6x6x6 cube (FF, CC, 99, 66, 33, 00)
    without black, then ten-step ramps of red, green, blue and grey (EE, DD,
    BB, AA, 88, 77, 55, 44, 22, 11), then black."""
    cube = [(r, g, b) for r in (255, 204, 153, 102, 51, 0) for g in (255, 204, 153, 102, 51, 0)
            for b in (255, 204, 153, 102, 51, 0)][:-1]
    ramp = (0xEE, 0xDD, 0xBB, 0xAA, 0x88, 0x77, 0x55, 0x44, 0x22, 0x11)
    return cube + [(v, 0, 0) for v in ramp] + [(0, v, 0) for v in ramp] + [(0, 0, v) for v in ramp] \
        + [(v, v, v) for v in ramp] + [(0, 0, 0)]


_WIN16 = ("000000", "800000", "008000", "808000", "000080", "800080", "008080", "C0C0C0",
          "808080", "FF0000", "00FF00", "FFFF00", "0000FF", "FF00FF", "00FFFF", "FFFFFF")
# fixed palettes of the 80s and 90s, exactly; (colours, spacing for the ordered dither)
PALETTES_FIXED = {
    "websafe": ([(r, g, b) for r in range(0, 256, 51) for g in range(0, 256, 51) for b in range(0, 256, 51)], 51),
    "mac8": (_mac8(), 51),
    "mac4": (_hexes("FFFFFF", "FCF305", "FF6403", "DD0806", "F20884", "4600A5", "0000D4", "02ABEA",
                    "1FB714", "006411", "562C05", "90713A", "C0C0C0", "808080", "404040", "000000"), 128),
    "win16": (_hexes(*_WIN16), 128),
    "win20": (_hexes(*_WIN16, "C0DCC0", "A6CAF0", "FFFBF0", "A0A0A4"), 128),
    "ega": (_hexes("000000", "0000AA", "00AA00", "00AAAA", "AA0000", "AA00AA", "AA5500", "AAAAAA",
                   "555555", "5555FF", "55FF55", "55FFFF", "FF5555", "FF55FF", "FFFF55", "FFFFFF"), 85),
    "cga": (_hexes("000000", "55FFFF", "FF55FF", "FFFFFF"), 255),
}
_BAYER8 = None
FAX_WIDTH = 1728                     # pixels across an A4 / Letter page at 204 dpi (ITU-T T.4)
FAX_ROWS = {"standard": 98 / 204, "fine": 196 / 204}   # rows per column: standard is half as fine down
WEBP_FILTER = ("filter_strength", "filter_sharpness")
STRIPS = (1, 2, 3, 4, 8, 16, 32)   # Cinepak strips per frame (1-3 is what 90s players took)
FF_QP2LAMBDA = 118
FORMATS = STILLS + tuple(VIDEO)
PALETTES = ("mediancut", "maxcoverage", "octree")
SUBSAMPLING = {"444": 0, "422": 1, "420": 2}
GRID_SHIFT = ("jpeg", "webp", "jpeg2000", "avif") + tuple(VIDEO)
ALTERNATE = GRID_SHIFT


def takes_quality(fmt: str) -> bool:
    """Whether the quality setting does anything here (frame-quality codecs
    only where PyAV lets faceloop set it: see frame_quality_ok)."""
    if fmt in ("jpeg", "webp", "avif"):
        return True
    if fmt not in VIDEO:
        return False
    kind = VIDEO[fmt][4]
    return kind in QKINDS or (kind == "frame" and frame_quality_ok())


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
        ok = ["jpeg"] + (["webp"] if features.check("webp") else []) + (["jpeg2000"] if features.check("jpg_2000") else []) \
            + (["avif"] if features.check("avif") else []) + ["gif", "rgb16", "palette"] + (["fax"] if features.check("libtiff") else [])
        try:
            import av
            for fmt, (name, *_rest) in VIDEO.items():
                try:
                    av.codec.Codec(name, "w")
                    av.codec.Codec(DECODERS.get(name, name), "r")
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
    if step and fmt == "webp" and any(k in step for k in WEBP_FILTER) and not webp_filter_ok():
        raise RecipeError("WebP's edge filter needs libwebp, which wasn't found here (brew install webp): leave it at its defaults")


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
    even = _subsampled(step)          # whole colour samples only (see below)
    n = b // 2 if even else b
    # The grid jumps around in a scrambled order (a fixed shuffle, different
    # for x and y) rather than walking: a grid that moved the same way every
    # cycle dragged the codec's errors, and with them the picture, along with
    # it (about 0.02 px a cycle). Even steps where colour is at half
    # resolution: an odd one slides the picture half a colour sample against
    # the codec's colour grid, and that adds up too.
    ox, oy = _grid_order(n)
    k = (cycle - 1) % (2 * n)
    if k >= n:   # then the same positions backwards: every step is undone, so nothing walks
        k = 2 * n - 1 - k
    s = 2 if even else 1
    return s * ox[k], s * oy[k]


_GRID_ORDERS: dict = {}


def _grid_order(n: int) -> tuple:
    if n not in _GRID_ORDERS:
        rng = np.random.default_rng(1729 + n)
        _GRID_ORDERS[n] = (tuple(int(v) for v in rng.permutation(n)), tuple(int(v) for v in rng.permutation(n)))
    return _GRID_ORDERS[n]


def _subsampled(step: dict) -> bool:
    """Formats that keep colour at half resolution (4:2:0 / 4:1:1 / 4:2:2 ...)."""
    f = step["format"]
    if f == "jpeg":
        return step.get("subsampling", "420") != "444"
    return f in VIDEO or f in ("webp", "avif")


def _qscale(quality) -> int:
    """quality 1..100 -> MPEG-style quantiser 31 (worst) .. 2 (best)."""
    q = min(100, max(1, int(quality)))
    return int(round(31 - (q - 1) * 29 / 99))


def _x264_qp(quality) -> int:
    """quality 1..100 -> x264's quantiser 51 (worst) .. 10."""
    q = min(100, max(1, int(quality)))
    return int(round(51 - (q - 1) * 41 / 99))


def webp_filter_ok() -> bool:
    """WebP's edge filter needs faceloop's own libwebp (Pillow can't set it)."""
    try:
        from .imageio import webp_backend
        return webp_backend()[0] is not None
    except Exception:
        return False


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
    if any(k in step for k in WEBP_FILTER):
        # faceloop's libwebp, set up as Pillow does (default preset, method 4)
        # plus the edge filter: same frames as Pillow when the filter is at its defaults
        from .imageio import webp_backend
        lib = webp_backend()[0]
        data = lib.encode_rgb(a, float(step.get("quality", 80)), False, 4, preset=0,
                              filter_strength=step.get("filter_strength"), filter_sharpness=step.get("filter_sharpness"))
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im.convert("RGB"))
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "WEBP", quality=int(step.get("quality", 80)), method=4)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"))


def _jpeg2000(a: np.ndarray, step: dict) -> np.ndarray:
    """JPEG 2000 (OpenJPEG, through Pillow) at a compression ratio: no
    blocks, the wavelets blur and ring instead."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG2000", quality_mode="rates", quality_layers=[float(step.get("ratio", 20))])
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"))


def _avif(a: np.ndarray, step: dict) -> np.ndarray:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "AVIF", quality=int(step.get("quality", 75)))
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"))


def _palette(a: np.ndarray, step: dict) -> np.ndarray:
    """A fixed system palette (not fitted to the picture, as 8-bit and 4-bit
    displays had), dithered by error diffusion (Floyd-Steinberg), an 8x8
    ordered pattern, or not at all."""
    global _BAYER8
    from PIL import Image
    cols, spread = PALETTES_FIXED[step.get("set", "websafe")]
    pal = Image.new("P", (1, 1))
    flat = [v for c in cols for v in c]
    pal.putpalette(flat + flat[:3] * (256 - len(cols)))   # the rest repeat the first colour
    dither = step.get("dither", "fs")
    src = a
    if dither == "ordered":
        if _BAYER8 is None:
            b = np.array([[0, 2], [3, 1]])
            for _ in range(2):
                b = np.block([[4 * b, 4 * b + 2], [4 * b + 3, 4 * b + 1]])
            _BAYER8 = (b + 0.5) / 64 - 0.5
        H, W = a.shape[:2]
        t = np.tile(_BAYER8, (-(-H // 8), -(-W // 8)))[:H, :W, None]
        src = np.clip(a.astype(np.float32) + t * spread, 0, 255).round().astype(np.uint8)
    q = Image.fromarray(src).quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG if dither == "fs" else Image.Dither.NONE)
    return np.asarray(q.convert("RGB"))


def _fax(a: np.ndarray, step: dict) -> np.ndarray:
    """A frame already at the fax's raster: grey, black and white only
    (dithered in photo mode, thresholded in text mode), through CCITT Group 3
    (libtiff) and back."""
    from PIL import Image
    g = Image.fromarray(a).convert("L")
    bw = g.convert("1") if step.get("mode", "photo") == "photo" else g.point(lambda v: 255 if v >= 128 else 0).convert("1")
    buf = io.BytesIO()
    bw.save(buf, "TIFF", compression="group3")
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"))


def fax_size(w: int, h: int, step: dict) -> tuple[int, int]:
    """The fax raster for a frame that takes `page` of the page's width."""
    fw = max(8, int(FAX_WIDTH * float(step.get("page", 0.25)) + 0.5))
    fh = max(8, int(h * fw / w * FAX_ROWS[step.get("resolution", "standard")] + 0.5))
    return fw, fh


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


def _to_yuv420(a: np.ndarray, full: bool) -> np.ndarray:
    """RGB -> planar Y'CbCr 4:2:0 (BT.601), colour sampled at the centre of
    each 2x2 block (box average): even and symmetric, so nothing drifts."""
    f = a.astype(np.float64) / 255
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb, Cr = (B - Y) / 1.772, (R - Y) / 1.402
    if full:
        Y, Cb, Cr = Y * 255, Cb * 255 + 128, Cr * 255 + 128
    else:
        Y, Cb, Cr = 16 + Y * 219, 128 + Cb * 224, 128 + Cr * 224
    h, w = Y.shape
    sub = lambda c: c.reshape(h // 2, 2, w // 2, 2).mean((1, 3))   # noqa: E731
    q = lambda c: np.clip(np.round(c), 0, 255).astype(np.uint8)   # noqa: E731
    return np.concatenate([q(Y).ravel(), q(sub(Cb)).ravel(), q(sub(Cr)).ravel()]).reshape(h * 3 // 2, w)


def _from_yuv420(p: np.ndarray, full: bool, h: int, w: int) -> np.ndarray:
    """The way back: colour enlarged x2 from the block centres (bilinear, edges
    repeated), then RGB."""
    flat = p.reshape(-1)
    Y = flat[:h * w].reshape(h, w).astype(np.float64)
    c = (h // 2) * (w // 2)
    Cb = flat[h * w:h * w + c].reshape(h // 2, w // 2).astype(np.float64)
    Cr = flat[h * w + c:h * w + 2 * c].reshape(h // 2, w // 2).astype(np.float64)
    up = lambda m: torch.nn.functional.interpolate(torch.from_numpy(m)[None, None], scale_factor=2, mode="bilinear",   # noqa: E731
                                                   align_corners=False)[0, 0].numpy()
    Cb, Cr = up(Cb), up(Cr)
    if full:
        Y, Cb, Cr = Y / 255, (Cb - 128) / 255, (Cr - 128) / 255
    else:
        Y, Cb, Cr = (Y - 16) / 219, (Cb - 128) / 224, (Cr - 128) / 224
    R_ = Y + 1.402 * Cr
    B_ = Y + 1.772 * Cb
    G_ = (Y - 0.299 * R_ - 0.114 * B_) / 0.587
    return np.clip(np.round(np.stack([R_, G_, B_], -1) * 255), 0, 255).astype(np.uint8)


OWN_YUV = ("yuv420p", "yuvj420p")   # converted here rather than by PyAV, centred and symmetric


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
    if qkind == "vpx":    # a fixed quantiser, 63 worst .. 0, every frame a keyframe
        v = int(round(63 - (min(100, max(1, int(quality))) - 1) * 63 / 99))
        opts.update(qmin=str(v), qmax=str(v), b="1000000", deadline="good", **{"cpu-used": "4", "threads": "1"})
    if qkind == "av1":    # SVT-AV1's constant rate factor, 63 worst .. 1
        os.environ.setdefault("SVT_LOG", "1")   # errors only: it prints its settings for every frame otherwise
        v = int(round(63 - (min(100, max(1, int(quality))) - 1) * 62 / 99))
        opts.update(crf=str(v), preset="8")
    if fmt == "rpza":     # Apple Video's colour thresholds: 1 is ffmpeg's default; higher = coarser blocks
        t = int(step.get("threshold", 1))
        opts.update(start_one_color_thresh=str(t), continue_one_color_thresh=str(t - 1), sixteen_color_thresh=str(t))
    if qkind == "x264":   # one thread each: frames already run side by side
        db = step.get("deblock", 0)
        opts.update(qp=str(_x264_qp(quality)), threads="1", preset="medium",
                    **({"x264-params": "no-deblock=1"} if db == "off" else {"deblock": f"{db}:{db}"}))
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
    if qkind == "av1" and (h < 64 or w < 64):   # SVT-AV1 wants at least 64x64: pad, then crop back
        ph, pw = max(h, 64), max(w, 64)
        return _video_one(_pad(a, 0, 0, ph, pw), fmt, quality, step)[:h, :w]
    c = av.CodecContext.create(name, "w")
    c.width, c.height = w, h
    c.pix_fmt = pix or c.codec.video_formats[0].name
    c.time_base = Fraction(1, 25)
    c.framerate = 25
    c.gop_size = 1
    c.options = opts
    own = c.pix_fmt in OWN_YUV and h % 2 == 0 and w % 2 == 0
    full = c.pix_fmt == "yuvj420p"
    if own:
        frame = av.VideoFrame.from_ndarray(_to_yuv420(a, full), format=c.pix_fmt)
    else:
        frame = frame.reformat(format=c.pix_fmt)
    if qkind == "frame" and quality is not None:
        _set_frame_quality(frame, _qscale(quality) * FF_QP2LAMBDA)
    packets = list(c.encode(frame)) + list(c.encode(None))
    d = av.CodecContext.create(DECODERS.get(name, name), "r")
    d.width, d.height = w, h
    if c.extradata:   # Windows Media 8 can't be decoded without what its encoder put here
        d.extradata = c.extradata
    out = []
    for p in packets:
        out += d.decode(p)
    if not out:
        out += d.decode(None)
    if own and out[0].format.name == c.pix_fmt:
        return _from_yuv420(out[0].to_ndarray(), full, h, w)
    return out[0].to_ndarray(format="rgb24")


def _video(a: np.ndarray, step: dict) -> np.ndarray:
    fmt = step["format"]
    _, mult, tile, _, _ = VIDEO[fmt]
    q = step.get("quality", 50 if VIDEO[fmt][4] in QKINDS else None)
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


def compress_frame(a: np.ndarray, step: dict, cycle: int = 0, flipped: bool = False) -> np.ndarray:
    """One (H, W, 3) uint8 frame through the format and back. `flipped`: the
    frame came in turned 180 degrees, so the block grid is placed where it
    would fall on the upright picture."""
    fmt = step["format"]
    if fmt == "gif":
        return _gif(a, step)
    if fmt == "rgb16":
        return _rgb16(a, step)
    if fmt == "palette":
        return _palette(a, step)
    if fmt == "fax":
        return _fax(a, step)
    H, W = a.shape[:2]
    dx, dy = grid_offset(step, cycle)
    if flipped and step["format"] in GRID_SHIFT:
        b = block_size(step)
        dx, dy = (-(W + dx)) % b, (-(H + dy)) % b
    mult = 8 if fmt == "jpeg" else 16 if fmt in ("webp", "jpeg2000", "avif") else VIDEO[fmt][1]
    ph, pw = -(-(H + dy) // mult) * mult, -(-(W + dx) // mult) * mult
    padded = _pad(a, dy, dx, ph, pw)
    still = {"jpeg": _jpeg, "webp": _webp, "jpeg2000": _jpeg2000, "avif": _avif}.get(fmt)
    y = still(padded, step) if still else _video(padded, step)
    return np.ascontiguousarray(y[dy:dy + H, dx:dx + W])


_POOL: ThreadPoolExecutor | None = None


def compress(x: torch.Tensor, step: dict, cycle: int = 0) -> torch.Tensor:
    """(N, 3, H, W) encoded floats in 0..1 -> the same after the format."""
    global _POOL
    check(step["format"], step)
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1)))
    # Every other cycle the codec gets the picture upside down (and gives it
    # back turned the right way): codecs that predict each block from the ones
    # above and to its left lean everything down-right a little each pass
    # (WebP 2.5 px over 32 cycles, H.264 0.6), and turned, the lean goes the
    # other way, so it cancels. Each pass is still the codec's own work.
    turn = step["format"] in ALTERNATE and cycle % 2 == 1
    if turn:
        x = torch.flip(x, (-2, -1))
    u8 = (x.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    outs = list(_POOL.map(lambda a: compress_frame(a, step, cycle, turn), list(u8)))
    y = torch.from_numpy(np.stack(outs)).permute(0, 3, 1, 2).to(x.device, torch.float32) / 255.0
    return torch.flip(y, (-2, -1)) if turn else y


NAMES = {"jpeg": "JPEG", "webp": "WebP", "gif": "GIF palette", "rgb16": "16-bit colour", "mpeg1": "MPEG-1", "h261": "H.261",
         "h263": "H.263", "flv": "Sorenson Spark", "rv10": "RealVideo 1", "rv20": "RealVideo 2",
         "cinepak": "Cinepak", "msvideo1": "MS Video 1", "roq": "RoQ", "svq1": "Sorenson Video",
         "dv_pal": "DV PAL", "dv_ntsc": "DV NTSC", "h264": "H.264", "mpeg2": "MPEG-2", "mpeg4": "MPEG-4 Part 2",
         "msmpeg4v2": "MS-MPEG4 v2", "msmpeg4v3": "MS-MPEG4 v3", "wmv7": "Windows Media 7", "wmv8": "Windows Media 8",
         "mjpeg": "Motion JPEG", "rpza": "Apple Video", "vp8": "VP8", "vp9": "VP9", "av1": "AV1",
         "jpeg2000": "JPEG 2000", "avif": "AVIF", "palette": "fixed palette", "fax": "fax"}


def describe(s: dict) -> str:
    """A compression step in words, for labels and the log."""
    return _describe(s) + describe_at(s)


def _describe(s: dict) -> str:
    f = s["format"]
    if f == "jpeg":
        return f"JPEG q{s.get('quality', 50)} {s.get('subsampling', '420')}"
    if f == "jpeg2000":
        return f"JPEG 2000 {s.get('ratio', 20):g}:1"
    if f == "palette":
        return f"{s.get('set', 'websafe')} palette" + {"fs": "", "ordered": " ordered", "none": " no dither"}[s.get("dither", "fs")]
    if f == "fax":
        return f"fax {s.get('resolution', 'standard')} {s.get('mode', 'photo')} {s.get('page', 0.25):g} page"
    if f == "avif":
        return f"AVIF q{s.get('quality', 75)}"
    if f == "webp":
        return (f"WebP q{s.get('quality', 80)}" + (f" filter {s['filter_strength']}" if "filter_strength" in s else "")
                + (f" sharpness {s['filter_sharpness']}" if "filter_sharpness" in s else ""))
    if f == "gif":
        pal = {"mediancut": "", "maxcoverage": " max coverage", "octree": " octree"}[s.get("palette", "mediancut")]
        return f"GIF {s.get('colours', 256)} colours{pal}" + (" dithered" if s.get("dither") else "")
    if f == "rgb16":
        return f"16-bit {s.get('depth', '555')}" + (" dithered" if s.get("dither") == "ordered" else "")
    out = NAMES[f]
    if VIDEO[f][4] in QKINDS or "quality" in s:
        out += f" q{s.get('quality', 50)}"
    if s.get("threshold", 1) != 1:
        out += f" threshold {s['threshold']}"
    if s.get("strips"):
        out += f" {s['strips']} strips"
    if "deadzone" in s:
        out += f" dead zone {s['deadzone']}"
    if "deblock" in s:
        out += f" deblock {s['deblock']}"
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
             "svq1": "svq1", "dv_pal": "dvp", "dv_ntsc": "dvn", "h264": "avc", "mpeg2": "m2v", "mpeg4": "mp4v",
             "msmpeg4v2": "mp42", "msmpeg4v3": "mp43", "wmv7": "wmv1", "wmv8": "wmv2", "mjpeg": "mjpg", "rpza": "rpza",
             "vp8": "vp8_", "vp9": "vp9_", "av1": "av01", "jpeg2000": "jp2", "avif": "avif", "palette": "pal", "fax": "fax"}[f]
    if f == "jpeg":
        return f"{short}{s.get('quality', 50)}{s.get('subsampling', '420')}"
    if f == "jpeg2000":
        return f"{short}r{s.get('ratio', 20):g}".replace(".", "p")
    if f == "palette":
        return f"pal{s.get('set', 'websafe')}" + {"fs": "", "ordered": "od", "none": "nd"}[s.get("dither", "fs")]
    if f == "fax":
        return ("fax" + ("" if s.get("resolution", "standard") == "standard" else "fine")
                + ("" if s.get("mode", "photo") == "photo" else "text") + f"{s.get('page', 0.25):g}".replace(".", "p"))
    if f == "avif":
        return f"{short}{s.get('quality', 75)}"
    if f == "webp":
        return (f"{short}{s.get('quality', 80)}" + (f"fs{s['filter_strength']}" if "filter_strength" in s else "")
                + (f"sh{s['filter_sharpness']}" if "filter_sharpness" in s else ""))
    if f == "gif":
        # "nd" kept for steps saved with dither false, so their folder names stay
        pal = {"mediancut": "", "maxcoverage": "mc", "octree": "oct"}[s.get("palette", "mediancut")]
        return f"{short}{s.get('colours', 256)}{pal}" + ("d" if s.get("dither") else "nd" if s.get("dither") is False else "")
    if f == "rgb16":
        return f"{short}{s.get('depth', '555')}" + ("od" if s.get("dither") == "ordered" else "")
    out = short + (str(s.get("quality", 50)) if VIDEO[f][4] in QKINDS or "quality" in s else "")
    if s.get("threshold", 1) != 1:
        out += f"t{s['threshold']}"
    if s.get("strips"):
        out += f"s{s['strips']}"
    if "deadzone" in s:
        out += f"dz{s['deadzone']}"
    if "deblock" in s:
        out += "dboff" if s["deblock"] == "off" else f"db{s['deblock']}".replace("-", "m")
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
    if f in ("jpeg", "webp", "avif") or (f in VIDEO and VIDEO[f][4] in QKINDS) or (f in VIDEO and VIDEO[f][4] == "frame" and "quality" in s):
        allowed.add("quality")
        q = s.get("quality", 50)
        lo = 0 if f in ("webp", "avif") else 1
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
    if f == "webp":
        allowed |= set(WEBP_FILTER)
        for k, hi in (("filter_strength", 100), ("filter_sharpness", 7)):
            v = s.get(k, 0)
            if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= hi:
                raise RecipeError(f"{where}: WebP {k.replace('_', ' ')} must be a whole number from 0 to {hi}")
    if f == "palette":
        allowed |= {"set", "dither"}
        if s.get("set", "websafe") not in PALETTES_FIXED:
            raise RecipeError(f"{where}: palette must be one of {', '.join(PALETTES_FIXED)}")
        if s.get("dither", "fs") not in ("fs", "ordered", "none"):
            raise RecipeError(f"{where}: palette dither must be fs, ordered or none")
    if f == "fax":
        allowed |= {"resolution", "mode", "page"}
        if "at" in s:
            raise RecipeError(f"{where}: a fax has its own raster, so it takes no 'at'")
        if s.get("resolution", "standard") not in FAX_ROWS:
            raise RecipeError(f"{where}: fax resolution must be standard or fine")
        if s.get("mode", "photo") not in ("photo", "text"):
            raise RecipeError(f"{where}: fax mode must be photo or text")
        pg = s.get("page", 0.25)
        if not isinstance(pg, (int, float)) or isinstance(pg, bool) or not 0.05 <= pg <= 1:
            raise RecipeError(f"{where}: the share of the fax page must be 0.05 to 1")
    if f == "jpeg2000":
        allowed.add("ratio")
        r = s.get("ratio", 20)
        if not isinstance(r, (int, float)) or isinstance(r, bool) or not 2 <= r <= 500:
            raise RecipeError(f"{where}: JPEG 2000 ratio must be 2 to 500 (to 1)")
    if f == "rpza":
        allowed.add("threshold")
        t = s.get("threshold", 1)
        if not isinstance(t, int) or isinstance(t, bool) or not 1 <= t <= 31:
            raise RecipeError(f"{where}: Apple Video threshold must be a whole number from 1 to 31")
    if f == "h264":
        allowed.add("deblock")
        db = s.get("deblock", 0)
        if db != "off" and (not isinstance(db, int) or isinstance(db, bool) or not -6 <= db <= 6):
            raise RecipeError(f"{where}: H.264 deblocking must be -6 to 6, or off")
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

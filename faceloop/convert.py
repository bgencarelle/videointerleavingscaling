"""Convert a folder of frames (and every folder under it) to smaller files.

    folder/            a/0001.webp …  b/0001.png …      (any of PNG, JPEG, WebP)
  →
    folder_sbs/        a/0001.jpg …                     colour | alpha, side by side
    folder_jpg90/      a/0001.jpg …                     JPEG, alpha dropped
    folder_webp85/     a/0001.webp …                    lossy WebP, alpha kept exact

Kinds (KINDS):

sbs     JPEG twice as wide: the colour on the left, the alpha (the matte) as
        grey on the right, white = kept. For players and VJ / media-server
        software that take "packed alpha", since JPEG has no alpha of its
        own. Colour is as stored (straight, not multiplied by the alpha);
        frames without alpha get a white right half. The same as the
        reencode_for_jps_sbs.py script, which this replaces.
jpg     plain JPEG. Frames with alpha are composited over black first (what
        a player shows for them on black), so colour hidden under
        transparent pixels doesn't come back.
webp    lossy WebP at the quality given for the colour; the alpha, if any,
        kept exact (lossless), as a blocky matte edge shows long before
        blocky colour does.

JPEG keeps colour at half resolution (4:2:0, as most JPEGs and the old
script). Next to the seam of a side-by-side frame that lets the picture's
colour tint the first few columns of the matte (measured: up to 35 levels
in red, 6 px wide, where the subject reaches the frame's left edge), and
it softens saturated edges. full_chroma (4:4:4) keeps it whole: the tint
goes down to a few levels, but files are about half as big again.

Files already converted (newer than their source) are skipped, so a
stopped run continues. Each file is written under a temporary name and
renamed, so a stop never leaves half a file. Colour profiles are kept.
Only Pillow and numpy: no GPU, nothing shared with a pass.
"""
from __future__ import annotations

import io
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .imageio import IMAGE_EXTS, _natural_key

KINDS = ("sbs", "jpg", "webp")
EXT = {"sbs": "jpg", "jpg": "jpg", "webp": "webp"}
DEFAULT_QUALITY = {"sbs": 90, "jpg": 90, "webp": 85}
SCALES = (100, 75, 50, 25)       # % of the width and height
WEBP_METHOD = 4                  # libwebp effort for lossy colour (0 fastest … 6 smallest)


# ---------------------------------------------------------------- reading
def _load(path: Path) -> tuple[np.ndarray, np.ndarray | None, bytes | None]:
    """(H, W, 3) RGB uint8, (H, W) alpha uint8 or None, ICC profile or None."""
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):    # 16-bit greyscale PNG: to 8 bits, not clipped
            g = np.clip(np.round(np.asarray(im, dtype=np.float64) / 257.0), 0, 255).astype(np.uint8)
            return np.repeat(g[..., None], 3, 2), None, icc
        alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
        im = im.convert("RGBA" if alpha else "RGB")
        a = np.asarray(im)
    return np.ascontiguousarray(a[..., :3]), (np.ascontiguousarray(a[..., 3]) if alpha else None), icc


def _scaled(rgb: np.ndarray, alpha: np.ndarray | None, scale: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Both shrunk to scale % (Lanczos). With alpha, the colour is weighted
    by it while shrinking (premultiplied), so transparent colour doesn't
    bleed dark fringes into the edges."""
    if scale == 100:
        return rgb, alpha
    h, w = rgb.shape[:2]
    size = (max(1, round(w * scale / 100)), max(1, round(h * scale / 100)))
    if alpha is None:
        return np.asarray(Image.fromarray(rgb).resize(size, Image.LANCZOS)), None
    im = Image.fromarray(np.dstack([rgb, alpha]), "RGBA").convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")
    a = np.asarray(im)
    return np.ascontiguousarray(a[..., :3]), np.ascontiguousarray(a[..., 3])


# ---------------------------------------------------------------- encoding
def encode(path: Path, kind: str, quality: int, scale: int = 100, full_chroma: bool = False) -> bytes:
    """One frame converted, as the file's bytes."""
    rgb, alpha, icc = _load(path)
    rgb, alpha = _scaled(rgb, alpha, scale)
    extra = {"icc_profile": icc} if icc else {}
    jpeg = {"subsampling": 0} if full_chroma else {}
    buf = io.BytesIO()
    if kind == "sbs":
        a = alpha if alpha is not None else np.full(rgb.shape[:2], 255, np.uint8)
        sbs = np.concatenate([rgb, np.repeat(a[..., None], 3, 2)], 1)
        Image.fromarray(sbs).save(buf, "JPEG", quality=int(quality), optimize=True, **jpeg, **extra)
    elif kind == "jpg":
        if alpha is not None:   # over black
            rgb = ((rgb.astype(np.uint16) * alpha[..., None] + 127) // 255).astype(np.uint8)
        Image.fromarray(rgb).save(buf, "JPEG", quality=int(quality), optimize=True, **jpeg, **extra)
    elif kind == "webp":
        im = Image.fromarray(np.dstack([rgb, alpha]), "RGBA") if alpha is not None else Image.fromarray(rgb)
        im.save(buf, "WEBP", quality=int(quality), alpha_quality=100, method=WEBP_METHOD, **extra)
    else:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    return buf.getvalue()


def _check(kind: str, quality, scale) -> tuple[str, int, int]:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    q = int(DEFAULT_QUALITY[kind] if quality in (None, "") else quality)
    if not 1 <= q <= 100:
        raise ValueError("quality goes from 1 to 100")
    s = int(scale or 100)
    if s not in SCALES:
        raise ValueError(f"size must be one of {', '.join(f'{x}%' for x in SCALES)}")
    return kind, q, s


# ---------------------------------------------------------------- what a run does
def default_out(src: Path, kind: str, quality: int, scale: int = 100, full_chroma: bool = False) -> Path:
    """Next to the folder: folder_sbs (as the old script), folder_jpg90,
    folder_webp85; at a smaller size _50pct, with full colour _444, on the end."""
    tag = "sbs" if kind == "sbs" and quality == DEFAULT_QUALITY["sbs"] else f"{kind}{quality}"
    tag += "_444" if full_chroma and kind != "webp" else ""
    return src.parent / f"{src.name}_{tag}{'' if scale == 100 else f'_{scale}pct'}"


def frames_under(src: Path, skip: Path | None = None) -> list[Path]:
    """Every image under src, in natural order folder by folder; hidden
    folders and files, and the output folder if it's inside, left out."""
    out = []
    for cur, dirs, files in os.walk(src):
        cur = Path(cur)
        dirs[:] = sorted((d for d in dirs if not d.startswith(".") and (skip is None or (cur / d).resolve() != skip)),
                         key=lambda d: _natural_key(Path(d)))
        out += sorted((cur / f for f in files if not f.startswith(".") and Path(f).suffix.lower() in IMAGE_EXTS),
                      key=_natural_key)
    return out


def plan(src: str, kind: str = "sbs", quality=None, scale=100, out: str | None = None, full_chroma: bool = False) -> dict:
    """What a run would do: the frames, their size on disk, where they go,
    how many are converted already."""
    kind, q, s = _check(kind, quality, scale)
    sdir = Path(str(src).strip()).expanduser().resolve()
    if not sdir.is_dir():
        raise ValueError("that isn't a folder")
    if sdir == sdir.parent:
        raise ValueError("pick a folder, not the whole disk")
    odir = Path(str(out).strip()).expanduser().resolve() if out and str(out).strip() else default_out(sdir, kind, q, s, full_chroma)
    if odir == sdir:
        raise ValueError("the output can't be the folder itself")
    frames = frames_under(sdir, odir)
    if not frames:
        raise ValueError("no PNG, JPEG or WebP frames in that folder or under it")
    targets = [odir / p.relative_to(sdir).with_suffix("." + EXT[kind]) for p in frames]
    seen: dict = {}
    for p, t in zip(frames, targets):
        if t in seen:
            raise ValueError(f"{seen[t].relative_to(sdir)} and {p.relative_to(sdir)} would both be saved as "
                             f"{t.relative_to(odir)}")
        seen[t] = p
    done = sum(1 for p, t in zip(frames, targets) if _is_done(p, t))
    return {"src": str(sdir), "out": str(odir), "kind": kind, "quality": q, "scale": s,
            "full_chroma": bool(full_chroma) and kind != "webp", "frames": len(frames),
            "folders": len({p.parent for p in frames}), "bytes": sum(p.stat().st_size for p in frames),
            "done": done, "first": str(frames[0].relative_to(sdir)), "middle": str(frames[len(frames) // 2])}


def _is_done(src: Path, dst: Path) -> bool:
    try:
        return dst.stat().st_mtime >= src.stat().st_mtime and dst.stat().st_size > 0
    except OSError:
        return False


def preview(path: str, kind: str, qualities=(70, 80, 90), scale=100, full_chroma: bool = False) -> list[dict]:
    """One frame at several qualities: [{"quality", "bytes", "data"}], data
    being the file's bytes, to look at before converting everything."""
    out = []
    for q in qualities:
        kind, qq, s = _check(kind, q, scale)
        data = encode(Path(path), kind, qq, s, full_chroma)
        out.append({"quality": qq, "bytes": len(data), "data": data})
    return out


# ---------------------------------------------------------------- a run
def default_workers() -> int:
    from .matte import default_workers as w
    return w()


class ConvertJob:
    """One run in the background (Pillow encodes and decodes without the
    GIL, so threads work side by side); the GUI polls status() and may
    cancel(). The CLI calls run() directly."""

    def __init__(self, p: dict, overwrite: bool = False, workers: int | None = None, log=None):
        self.plan, self.overwrite = p, overwrite
        self.kind, self.quality, self.scale = p["kind"], p["quality"], p["scale"]
        self.full_chroma = bool(p.get("full_chroma"))
        self.src, self.out = Path(p["src"]), Path(p["out"])
        self.frames = frames_under(self.src, self.out.resolve())
        self.total = len(self.frames)
        self.workers = workers or default_workers()
        self.log = log or (lambda msg: None)
        self.cancel_ev = threading.Event()
        self.state, self.message, self.errors = "running", "", []
        self.done = self.skipped = self.converted = 0
        self.bytes_in = self.bytes_out = 0          # of the frames converted in this run
        self._logged = 0
        self._lock = threading.Lock()
        self.started, self.finished = time.time(), None
        self.thread = threading.Thread(target=self.run, daemon=True, name="convert")

    def start(self) -> "ConvertJob":
        self.thread.start()
        return self

    def cancel(self) -> None:
        self.cancel_ev.set()

    def _target(self, p: Path) -> Path:
        return self.out / p.relative_to(self.src).with_suffix("." + EXT[self.kind])

    def _one(self, p: Path) -> None:
        if self.cancel_ev.is_set():
            return
        dst = self._target(p)
        try:
            if not self.overwrite and _is_done(p, dst):
                with self._lock:
                    self.skipped += 1
                return
            data = encode(p, self.kind, self.quality, self.scale, self.full_chroma)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name("." + dst.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            with self._lock:
                self.converted += 1
                self.bytes_in += p.stat().st_size
                self.bytes_out += len(data)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.errors.append(f"{p}: {type(e).__name__}: {e}")
            self.log(f"convert: FAILED on {p}:\n{traceback.format_exc()}")
        finally:
            with self._lock:
                self.done += 1
            self._log_progress()

    def _describe(self) -> str:
        what = {"sbs": f"JPEG side by side (colour | alpha), quality {self.quality}",
                "jpg": f"JPEG, quality {self.quality}", "webp": f"WebP, quality {self.quality}, alpha exact"}[self.kind]
        return (what + (", full colour (4:4:4)" if self.full_chroma else "")
                + ("" if self.scale == 100 else f", at {self.scale}%"))

    def run(self) -> "ConvertJob":
        self.log(f"convert started: {self.total} frames in {self.src} -> {self.out} ({self._describe()}, "
                 f"{self.workers} threads{', overwriting' if self.overwrite else ''})")
        try:
            with ThreadPoolExecutor(self.workers) as ex:
                list(ex.map(self._one, self.frames))
            if self.cancel_ev.is_set():
                self.state, self.message = "stopped", f"stopped after {self.done} of {self.total} frames"
            elif self.errors:
                self.state, self.message = "failed", f"{len(self.errors)} frame(s) failed; see the Log"
            else:
                self.state = "done"
                self.message = f"{self.total} frames done" + (f" ({self.skipped} were done already)" if self.skipped else "")
        except Exception as e:  # noqa: BLE001
            self.state, self.message = "failed", f"{type(e).__name__}: {e}"
            self.log("convert: FAILED\n" + traceback.format_exc())
        self.finished = time.time()
        el = self.finished - self.started
        self.log(f"convert {self.state}: {self.message} in {el:.0f} s"
                 + (f"; {self.bytes_in / 1e6:.0f} MB -> {self.bytes_out / 1e6:.0f} MB "
                    f"({self.bytes_out * 100 / max(1, self.bytes_in):.0f}%)" if self.converted else ""))
        return self

    def _log_progress(self) -> None:
        tenth = self.done * 10 // max(1, self.total)
        with self._lock:
            if tenth <= self._logged or tenth >= 10:
                return
            self._logged = tenth
        st = self.status()
        self.log(f"convert {tenth * 10}%: {st['done']} / {st['total']} frames, {st['speed']:.1f} frames/s")

    def status(self) -> dict:
        end = self.finished or time.time()
        el = end - self.started
        speed = self.converted / el if self.converted and el > 0 else 0.0
        left = self.total - self.done
        return {"state": self.state, "message": self.message, "done": self.done, "total": self.total,
                "skipped": self.skipped, "converted": self.converted, "errors": self.errors[:20],
                "error_count": len(self.errors), "elapsed": round(el, 1), "out": str(self.out),
                "speed": round(speed, 2), "eta": round(left / speed) if self.state == "running" and speed and left else None,
                "bytes_in": self.bytes_in, "bytes_out": self.bytes_out, "workers": self.workers}

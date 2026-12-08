"""Mattes: cut every folder of frames under a parent folder with one matte sequence.

    matte/       matte0.png … matte255.png
    parent/      a/ b/ c/       (any image type; each must have as many frames
                                 as the matte, at the matte's size, frame by frame)
  →
    parentfloat/ afloat/ bfloat/ cfloat/    alpha = the matte
    parentface/  aface/  bface/  cface/     alpha = the matte inverted

Frames pair by natural order (frame2 before frame10), the i-th target frame
with the i-th matte. The matte's alpha channel is used when it has one,
otherwise its brightness (white = kept). Fully transparent pixels are written
as black, so nothing hidden is left in the colour. Nested folders are walked
too: every folder that holds frames is a target, and each part of its path
gets the suffix (parent/a/x → parentfloat/afloat/xfloat). The matte folder
may sit under the parent beside the targets; it is skipped.

Only numpy and Pillow: no GPU, nothing shared with a pass.
"""
from __future__ import annotations

import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .imageio import _natural_key, list_frames

FORMATS = ("webp", "webp95", "png")    # lossless WebP, WebP at quality 95, PNG
EXT = {"webp": "webp", "webp95": "webp", "png": "png"}


# ---------------------------------------------------------------- naming
def _check_suffix(s: str) -> str:
    s = (s or "").strip()
    if not s or any(c in s for c in "/\\:") or s.startswith("."):
        raise ValueError(f"not a usable folder suffix: {s!r}")
    return s


def out_root(parent: Path, suffix: str) -> Path:
    return parent.with_name(parent.name + suffix)


def out_dir(parent: Path, rel: Path, suffix: str) -> Path:
    """parent/a/x → parent<suffix>/a<suffix>/x<suffix>."""
    d = out_root(parent, suffix)
    for part in rel.parts:
        d = d / (part + suffix)
    return d


def _ident(p: Path) -> tuple[int, int] | None:
    """The folder itself (device, inode), whatever spelling or link led to it:
    on a Mac "Matte" and "matte" are one folder but not one path."""
    try:
        st = p.stat()
    except OSError:
        return None
    return st.st_dev, st.st_ino


def _size(p: Path) -> tuple[int, int]:
    with Image.open(p) as im:
        return im.size


# ---------------------------------------------------------------- the check
def plan(matte: str, parent: str, keep_suffix: str = "float", cut_suffix: str = "face") -> dict:
    """Everything a run would do, and whatever stops it: the matte, every
    target folder (frames, size, the first problem), the output folders."""
    keep_suffix, cut_suffix = _check_suffix(keep_suffix), _check_suffix(cut_suffix)
    if keep_suffix == cut_suffix:
        raise ValueError("the two suffixes must differ")
    mdir = Path(matte).expanduser().resolve()
    pdir = Path(parent).expanduser().resolve()
    if not mdir.is_dir():
        raise ValueError("the matte folder isn't a folder")
    if not pdir.is_dir():
        raise ValueError("the target parent isn't a folder")
    if pdir == pdir.parent:
        raise ValueError("pick a folder, not the whole disk")
    mattes = list_frames(mdir)
    if not mattes:
        raise ValueError("no PNG, JPEG or WebP frames in the matte folder")
    msizes = [_size(p) for p in mattes]
    roots = [out_root(pdir, keep_suffix), out_root(pdir, cut_suffix)]

    mid = _ident(mdir)
    if _ident(pdir) == mid:
        raise ValueError("the matte folder is the target parent; put the targets in folders under it")
    folders, matte_rel = [], None
    for cur, dirs, _files in os.walk(pdir):
        cur = Path(cur)
        keep = []
        for d in dirs:
            if d.startswith("."):
                continue
            if _ident(cur / d) == mid:   # the matte may sit among the targets: never a target itself
                matte_rel = (cur / d).relative_to(pdir).as_posix()
                continue
            keep.append(d)
        dirs[:] = sorted(keep, key=lambda d: _natural_key(Path(d)))
        frames = list_frames(cur)
        if not frames:
            continue
        rel = cur.relative_to(pdir)
        f = {"rel": "." if rel == Path(".") else rel.as_posix(), "path": str(cur), "frames": len(frames),
             "first": frames[0].name, "last": frames[-1].name, "problem": "",
             "outs": [str(out_dir(pdir, rel, keep_suffix)), str(out_dir(pdir, rel, cut_suffix))]}
        stems = {}
        for p in frames:
            if p.stem in stems:
                f["problem"] = f"{stems[p.stem]} and {p.name} would both be saved as {p.stem}"
            stems[p.stem] = p.name
        if not f["problem"] and len(frames) != len(mattes):
            f["problem"] = f"{len(frames)} frames, the matte has {len(mattes)}"
        if not f["problem"]:
            for i, p in enumerate(frames):
                try:
                    s = _size(p)
                except OSError as e:
                    f["problem"] = f"{p.name}: can't be read ({e})"
                    break
                if s != msizes[i]:
                    f["problem"] = (f"{p.name} is {s[0]}×{s[1]}, its matte {mattes[i].name} "
                                    f"is {msizes[i][0]}×{msizes[i][1]}")
                    break
        f["size"] = "{}×{}".format(*_size(frames[0])) if not f["problem"].endswith("can't be read") else ""
        folders.append(f)

    one_size = len(set(msizes)) == 1
    out = {"matte": {"path": str(mdir), "frames": len(mattes), "first": mattes[0].name, "last": mattes[-1].name,
                     "size": "{}×{}".format(*msizes[0]) if one_size else "sizes vary",
                     "alpha": _has_alpha(mattes[0])},
           "parent": str(pdir), "matte_rel": matte_rel, "folders": folders, "outs": [str(r) for r in roots],
           "keep_suffix": keep_suffix, "cut_suffix": cut_suffix}
    if not folders:
        out["problem"] = "no folders with frames under the target parent"
    elif any(f["problem"] for f in folders):
        out["problem"] = f"{sum(bool(f['problem']) for f in folders)} folder(s) don't match the matte"
    else:
        out["problem"] = ""
    out["ok"] = not out["problem"]
    return out


# ---------------------------------------------------------------- the maths
def _has_alpha(p: Path) -> bool:
    with Image.open(p) as im:
        return im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)


def matte_alpha(p: Path) -> np.ndarray:
    """(H, W) uint8: the matte's alpha if it has one, otherwise its brightness."""
    with Image.open(p) as im:
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            return np.asarray(im.convert("RGBA"), dtype=np.uint8)[..., 3].copy()
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):   # 16-bit greyscale PNG
            a = np.asarray(im, dtype=np.float64)
            return np.clip(np.round(a / 257.0), 0, 255).astype(np.uint8)
        return np.asarray(im.convert("L"), dtype=np.uint8).copy()


def cut(target: Path, alpha: np.ndarray, recover: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(kept, inverted) RGBA uint8 arrays. recover: composite the target over
    black first (for frames whose own alpha hid dark colour)."""
    with Image.open(target) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    if rgba.shape[:2] != alpha.shape:
        raise ValueError(f"{target.name} is {rgba.shape[1]}×{rgba.shape[0]}, "
                         f"the matte is {alpha.shape[1]}×{alpha.shape[0]}")
    rgb = rgba[..., :3]
    if recover:
        a = rgba[..., 3:4].astype(np.uint16)
        rgb = ((rgb.astype(np.uint16) * a + 127) // 255).astype(np.uint8)
    outs = []
    for al in (alpha, 255 - alpha):
        o = np.empty(rgba.shape, np.uint8)
        o[..., :3] = rgb
        o[..., 3] = al
        o[al == 0, :3] = 0          # nothing hidden under full transparency
        outs.append(o)
    return outs[0], outs[1]


def _save(arr: np.ndarray, path: Path, fmt: str) -> None:
    tmp = path.with_name("." + path.name + ".part")
    im = Image.fromarray(arr, "RGBA")
    if fmt == "webp":
        im.save(tmp, "WEBP", lossless=True, exact=True, method=4)
    elif fmt == "webp95":   # colour lossy at 95; the matte (alpha) kept exact so edges don't shift
        im.save(tmp, "WEBP", quality=95, alpha_quality=100, exact=True, method=4)
    else:
        im.save(tmp, "PNG", compress_level=6)
    os.replace(tmp, path)            # a stopped run never leaves half a file under the real name


# ---------------------------------------------------------------- a run
class MatteJob:
    """One run in the background; the GUI polls status() and may cancel()."""

    def __init__(self, p: dict, fmt: str = "webp", recover: bool = False, skip_done: bool = True,
                 test: int = 0, workers: int | None = None, log=None):
        if not p.get("ok"):
            raise ValueError(p.get("problem") or "the folders don't match the matte")
        if fmt not in FORMATS:
            raise ValueError(f"format must be one of {', '.join(FORMATS)}")
        self.plan, self.fmt, self.recover, self.skip_done = p, fmt, recover, skip_done
        self.test = max(0, int(test or 0))
        self.workers = workers or max(1, min(8, (os.cpu_count() or 4) - 1))
        self.log = log or (lambda msg: None)
        self.cancel_ev = threading.Event()
        self.state, self.message, self.errors = "running", "", []
        self.done = self.skipped = 0
        self._lock = threading.Lock()
        self.started, self.finished = time.time(), None
        self.tasks = self._tasks()
        self.total = len(self.tasks)
        self.thread = threading.Thread(target=self._run, daemon=True, name="matte")

    def _tasks(self) -> list[tuple]:
        mattes = list_frames(Path(self.plan["matte"]["path"]))
        pdir = Path(self.plan["parent"])
        tasks = []
        for f in self.plan["folders"]:
            frames = list_frames(Path(f["path"]))
            idx = range(len(frames))
            if self.test:       # a few frames spread over the folder
                n = min(self.test, len(frames))
                idx = sorted({round(k * (len(frames) - 1) / max(1, n - 1)) for k in range(n)})
            rel = Path(f["rel"])
            dk = out_dir(pdir, rel, self.plan["keep_suffix"])
            dc = out_dir(pdir, rel, self.plan["cut_suffix"])
            for i in idx:
                name = frames[i].stem + "." + EXT[self.fmt]
                tasks.append((frames[i], mattes[i], dk / name, dc / name))
        return tasks

    def start(self) -> "MatteJob":
        self.log(f"mattes started: {self.plan['matte']['path']} on {len(self.plan['folders'])} folder(s) "
                 f"under {self.plan['parent']}, {self.total} frames → {', '.join(self.plan['outs'])}"
                 f" ({self.fmt}{', recover over black' if self.recover else ''}"
                 f"{f', test {self.test} per folder' if self.test else ''})")
        self.thread.start()
        return self

    def cancel(self) -> None:
        self.cancel_ev.set()

    def _one(self, task) -> None:
        src, mpath, ok_path, cut_path = task
        if self.cancel_ev.is_set():
            return
        if self.skip_done and ok_path.exists() and cut_path.exists():
            with self._lock:
                self.skipped += 1
                self.done += 1
            return
        try:
            kept, inv = cut(src, matte_alpha(mpath), self.recover)
            ok_path.parent.mkdir(parents=True, exist_ok=True)
            cut_path.parent.mkdir(parents=True, exist_ok=True)
            _save(kept, ok_path, self.fmt)
            _save(inv, cut_path, self.fmt)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.errors.append(f"{src}: {type(e).__name__}: {e}")
            self.log(f"mattes: FAILED on {src} with {mpath.name}:\n{traceback.format_exc()}")
        finally:
            with self._lock:
                self.done += 1

    def _run(self) -> None:
        try:
            with ThreadPoolExecutor(self.workers) as ex:
                list(ex.map(self._one, self.tasks))
            if self.cancel_ev.is_set():
                self.state, self.message = "stopped", f"stopped after {self.done} of {self.total} frames"
            elif self.errors:
                self.state, self.message = "failed", f"{len(self.errors)} frame(s) failed; see the Log"
            else:
                self.state = "done"
                self.message = f"{self.total} frames done" + (f" ({self.skipped} were done already)" if self.skipped else "")
        except Exception as e:  # noqa: BLE001
            self.state, self.message = "failed", f"{type(e).__name__}: {e}"
            self.log("mattes: FAILED\n" + traceback.format_exc())
        self.finished = time.time()
        self.log(f"mattes {self.state}: {self.message} in {self.finished - self.started:.0f} s")

    def status(self) -> dict:
        end = self.finished or time.time()
        return {"state": self.state, "message": self.message, "done": self.done, "total": self.total,
                "skipped": self.skipped, "errors": self.errors[:20], "error_count": len(self.errors),
                "elapsed": round(end - self.started, 1), "outs": self.plan["outs"]}

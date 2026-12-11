"""Mattes: cut every folder of frames under a parent folder with one matte sequence.

    matte/       matte0.png … matte255.png
    parent/      a/ b/ c/       (any image type; each must have as many frames
                                 as the matte, at the matte's size, frame by frame)
  →
    parentfloat/ 255_24_a/ 255_25_b/ 255_26_c/    alpha = the matte
    parentface/  24_a/     25_b/     26_c/        alpha = the matte inverted

The folders are numbered in order of creation (oldest first, from 24 by
default; the alpha = matte side also gets "255_").

Frames pair by natural order (frame2 before frame10), the i-th target frame
with the i-th matte. The matte's alpha channel is used when it has one,
otherwise its brightness (white = kept). Fully transparent pixels are written
as black, so nothing hidden is left in the colour. Nested folders are walked
too: every folder that holds frames is a target and gets the number; the
folders above it keep their names (parent/a/x → parentfloat/a/255_24_x). The matte folder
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

CLEAN = (8, 247)   # default: matte values <= 8 become 0, >= 247 become 255, the rest stretched between
FORMATS = ("webp95", "webp", "png", "sbs")   # WebP at quality 95, lossless WebP, PNG, JPEG side by side
EXT = {"webp": "webp", "webp95": "webp", "png": "png", "sbs": "jpg"}
SBS_QUALITY = 90   # "sbs": JPEG twice as wide, colour | alpha as grey (white = kept), as convert.py makes them
EFFORTS = (0, 1, 2, 4)   # libwebp method for WebP 95%; measured at 1080p: 0 fastest (files ~8% bigger), 1 the
                         # same size as 4 and ~2.7x faster than the old 4, 2 a little smaller and slower


# ---------------------------------------------------------------- naming
def _check_suffix(s: str) -> str:
    s = (s or "").strip()
    if not s or any(c in s for c in "/\\:") or s.startswith("."):
        raise ValueError(f"not a usable folder suffix: {s!r}")
    return s


def out_root(parent: Path, suffix: str, dest: Path | None = None) -> Path:
    """parent → parent<suffix>, next to the parent, or in dest when one is given."""
    return (dest or parent.parent) / (parent.name + suffix)


KEEP_PREFIX = "255_"   # the alpha = matte side's folders: 255_<n>_<name>; the inverted side: <n>_<name>
NUMBER_FROM = 24


def out_dir(parent: Path, rel: Path, suffix: str, prefix: str = "", dest: Path | None = None) -> Path:
    """parent/a/x → parent<suffix>/a/<prefix>x: only the output parent gets
    the suffix; the target folder itself gets the prefix."""
    d = out_root(parent, suffix, dest)
    parts = rel.parts
    for i, part in enumerate(parts):
        d = d / ((prefix if i == len(parts) - 1 else "") + part)
    return d


def created(p: Path) -> float:
    """When the folder was made (macOS birth time); where the system has no
    birth time (Linux), its modification time."""
    st = p.stat()
    return getattr(st, "st_birthtime", None) or st.st_mtime


def _target_dirs(pdir: Path, mid) -> tuple[list[Path], str | None]:
    """Every folder under pdir that holds frames (the matte folder never), and
    where the matte folder sits among them, if it does."""
    found, matte_rel = [], None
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
        if list_frames(cur):
            found.append(cur)
    return found, matte_rel


def numbering(pdir: Path, dirs: list[Path], start: int | None) -> dict[Path, tuple[int | None, float]]:
    """folder → (number, created): oldest first from start (None: no numbers),
    folders made at the same moment by name. The parent itself, if it holds
    frames, isn't numbered (its outputs are the output parents)."""
    when = {d: created(d) for d in dirs}
    order = sorted((d for d in dirs if d != pdir), key=lambda d: (when[d], _natural_key(d.relative_to(pdir))))
    out = {d: (None, when[d]) for d in dirs}
    if start is not None:
        for k, d in enumerate(order):
            out[d] = (start + k, when[d])
    return out


def _prefixes(n: int | None) -> tuple[str, str]:
    return (f"{KEEP_PREFIX}{n}_", f"{n}_") if n is not None else ("", "")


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
def _dest(dest, pdir: Path) -> Path | None:
    """Where the two output parents go: None = next to the target parent."""
    if not dest or not str(dest).strip():
        return None
    d = Path(str(dest).strip()).expanduser()
    if not d.is_absolute():
        raise ValueError("the destination must be a whole path (start with / or ~)")
    d = d.resolve()
    if not d.is_dir():
        raise ValueError(f"the destination {d} isn't a folder")
    if d == pdir or pdir in d.parents:
        raise ValueError("the destination can't be inside the target parent (the output would be cut again next time)")
    return None if d == pdir.parent else d


def _setup(matte: str, parent: str, keep_suffix: str, cut_suffix: str, clean=CLEAN):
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
    if _ident(pdir) == _ident(mdir):
        raise ValueError("the matte folder is the target parent; put the targets in folders under it")
    mattes = list_frames(mdir)
    if not mattes:
        raise ValueError("no PNG, JPEG or WebP frames in the matte folder")
    msizes = [_size(p) for p in mattes]
    info = {"path": str(mdir), "frames": len(mattes), "first": mattes[0].name, "last": mattes[-1].name,
            "size": "{}×{}".format(*msizes[0]) if len(set(msizes)) == 1 else "sizes vary",
            "alpha": _has_alpha(mattes[0])}
    lo, hi = _check_clean(clean)
    info["junk"] = junk(mattes, 8 if lo == 0 else lo, 247 if hi == 255 else hi)
    info["clean"] = [lo, hi]
    return mdir, pdir, mattes, msizes, keep_suffix, cut_suffix, info


def _outs(pdir: Path, rel: Path, keep_suffix: str, cut_suffix: str, n: int | None, dest: Path | None = None) -> list[str]:
    kp, cp = _prefixes(n)
    return [str(out_dir(pdir, rel, keep_suffix, kp, dest)), str(out_dir(pdir, rel, cut_suffix, cp, dest))]


def _check_folder(cur: Path, pdir: Path, mattes: list[Path], msizes: list, keep_suffix: str,
                  cut_suffix: str, number: int | None = None, when: float | None = None, dest: Path | None = None) -> dict:
    """One target folder against the matte: its frames, size and first problem."""
    rel = cur.relative_to(pdir)
    f = {"rel": "." if rel == Path(".") else rel.as_posix(), "path": str(cur), "frames": 0,
         "first": "", "last": "", "size": "", "problem": "", "number": number,
         "created": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(when)) if when else "",
         "outs": _outs(pdir, rel, keep_suffix, cut_suffix, number, dest)}
    if not cur.is_dir():
        f["problem"] = "the folder isn't there any more"
        return f
    frames = list_frames(cur)
    if not frames:
        f["problem"] = "no frames in it any more"
        return f
    f.update(frames=len(frames), first=frames[0].name, last=frames[-1].name)
    try:
        f["size"] = "{}×{}".format(*_size(frames[0]))
    except OSError:
        pass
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
    return f


def _summary(out: dict) -> dict:
    folders = out["folders"]
    if not folders:
        out["problem"] = "no folders with frames under the target parent"
    elif any(f["problem"] for f in folders):
        out["problem"] = f"{sum(bool(f['problem']) for f in folders)} folder(s) don't match the matte"
    else:
        out["problem"] = ""
    out["ok"] = not out["problem"]
    return out


def _number_start(number_from) -> int | None:
    if number_from is None:
        return None
    n = int(number_from)
    if n < 0:
        raise ValueError("folder numbers start at 0 or more")
    return n


def plan(matte: str, parent: str, keep_suffix: str = "float", cut_suffix: str = "face", clean=CLEAN,
         number_from: int | None = NUMBER_FROM, dest: str | None = None) -> dict:
    """Everything a run would do, and whatever stops it: the matte, every
    target folder (frames, size, the first problem, its number), the output
    folders. number_from None: folders keep their own names. dest: the folder
    the two output parents go in (default: next to the target parent)."""
    mdir, pdir, mattes, msizes, keep_suffix, cut_suffix, info = _setup(matte, parent, keep_suffix, cut_suffix, clean)
    dd = _dest(dest, pdir)
    dirs, matte_rel = _target_dirs(pdir, _ident(mdir))
    nums = numbering(pdir, dirs, _number_start(number_from))
    folders = [_check_folder(d, pdir, mattes, msizes, keep_suffix, cut_suffix, *nums[d], dest=dd) for d in dirs]
    roots = [out_root(pdir, keep_suffix, dd), out_root(pdir, cut_suffix, dd)]
    if any(r == mdir or r in mdir.parents for r in roots):
        raise ValueError(f"the matte folder is in an output folder ({next(r for r in roots if r == mdir or r in mdir.parents)}); "
                         "pick another destination")
    return _summary({"matte": info, "parent": str(pdir), "matte_rel": matte_rel, "folders": folders,
                     "dest": str(dd or pdir.parent),
                     "outs": [str(r) for r in roots], "keep_suffix": keep_suffix, "cut_suffix": cut_suffix})


def recheck(matte: str, parent: str, rels: list[str], keep_suffix: str = "float", cut_suffix: str = "face",
            clean=CLEAN, number_from: int | None = NUMBER_FROM, dest: str | None = None) -> dict:
    """Only these folders again (the ones that didn't match, after adding or
    fixing frames), with the matte as it is now so the page can tell if it
    changed since the full check."""
    mdir, pdir, mattes, msizes, keep_suffix, cut_suffix, info = _setup(matte, parent, keep_suffix, cut_suffix, clean)
    dd = _dest(dest, pdir)
    dirs, _ = _target_dirs(pdir, _ident(mdir))      # numbers come from every folder, so a new one can't clash
    nums = numbering(pdir, dirs, _number_start(number_from))
    folders = []
    for rel in rels:
        cur = (pdir / rel).resolve()
        if cur != pdir and pdir not in cur.parents:
            raise ValueError(f"{rel} isn't under the target parent")
        n, when = nums.get(cur, (None, None))
        folders.append(_check_folder(cur, pdir, mattes, msizes, keep_suffix, cut_suffix, n, when, dd))
    numbers = {("." if d == pdir else d.relative_to(pdir).as_posix()):
               {"number": n, "outs": _outs(pdir, d.relative_to(pdir), keep_suffix, cut_suffix, n, dd)}
               for d, (n, _w) in nums.items()}
    return {"matte": info, "folders": folders, "numbers": numbers}


# ---------------------------------------------------------------- the maths
def _has_alpha(p: Path) -> bool:
    with Image.open(p) as im:
        return im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)


def _check_clean(clean) -> tuple[int, int]:
    lo, hi = (int(clean[0]), int(clean[1])) if clean is not None else (0, 255)
    if not (0 <= lo < hi <= 255) or hi - lo < 16:
        raise ValueError("matte cleaning: need 0 <= black < white <= 255, at least 16 apart")
    return lo, hi


def clean_lut(lo: int, hi: int) -> np.ndarray | None:
    """Levels for the matte: <= lo → 0, >= hi → 255, linear between (soft
    edges stay smooth). None when it changes nothing (0, 255)."""
    if (lo, hi) == (0, 255):
        return None
    v = np.arange(256, dtype=np.float64)
    return np.clip(np.round((v - lo) * 255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def matte_alpha(p: Path, clean: tuple[int, int] | None = None) -> np.ndarray:
    """(H, W) uint8, read straight in as one channel: the matte's alpha if it
    has one, otherwise its brightness; then cleaned (clean_lut) if asked.
    Mattes from a model are rarely exactly 0 or 255: "nothing" is often 1,
    which looks transparent but keeps the colour under it in the output."""
    with Image.open(p) as im:
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            a = np.asarray(im.getchannel("A") if im.mode in ("RGBA", "LA") else im.convert("RGBA").getchannel("A"))
        elif im.mode in ("I;16", "I;16B", "I;16L", "I"):   # 16-bit greyscale PNG
            a = np.clip(np.round(np.asarray(im, dtype=np.float64) / 257.0), 0, 255).astype(np.uint8)
        else:
            a = np.asarray(im if im.mode == "L" else im.convert("L"))
    lut = clean_lut(*clean) if clean else None
    return a if lut is None else lut[a]


def junk(mattes: list[Path], lo: int, hi: int) -> dict:
    """How much of the matte is faint junk, from its first, middle and last
    frames: % of pixels just above 0 (1..lo) and just under 255 (hi..254)."""
    pick = sorted({0, len(mattes) // 2, len(mattes) - 1})
    n = low = high = 0
    for i in pick:
        a = matte_alpha(mattes[i])
        n += a.size
        low += int(np.count_nonzero((a > 0) & (a <= lo)))
        high += int(np.count_nonzero((a >= hi) & (a < 255)))
    return {"low_pct": round(low * 100 / n, 1), "high_pct": round(high * 100 / n, 1), "lo": lo, "hi": hi,
            "frames_looked_at": len(pick)}


def _load_target(target: Path, recover: bool) -> np.ndarray:
    """(H, W, 3) RGB, or (H, W, 4) RGBA when recovering a frame with alpha."""
    with Image.open(target) as im:
        has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
        want = "RGBA" if recover and has_alpha else "RGB"
        return np.asarray(im if im.mode == want else im.convert(want))


def _cut_numpy(src, alpha, out_k, out_c, recover):
    rgb = src[..., :3]
    if recover and src.shape[2] == 4:
        rgb = ((rgb.astype(np.uint16) * src[..., 3:4] + 127) // 255).astype(np.uint8)
    for out, al in ((out_k, alpha), (out_c, 255 - alpha)):
        np.multiply(rgb, (al != 0)[..., None], out=out[..., :3], casting="unsafe")
        out[..., 3] = al


try:   # compiled: both outputs in one pass over the pixels, without the GIL (threads run it side by side)
    from numba import njit

    @njit(nogil=True, cache=True)
    def _cut_kernel(src, alpha, out_k, out_c, recover):
        h, w = alpha.shape
        rec = recover and src.shape[2] == 4
        for y in range(h):
            for x in range(w):
                r, g, b = src[y, x, 0], src[y, x, 1], src[y, x, 2]
                if rec:
                    a = np.uint32(src[y, x, 3])
                    r = np.uint8((np.uint32(r) * a + 127) // 255)
                    g = np.uint8((np.uint32(g) * a + 127) // 255)
                    b = np.uint8((np.uint32(b) * a + 127) // 255)
                m = alpha[y, x]
                inv = np.uint8(255 - m)
                if m:
                    out_k[y, x, 0], out_k[y, x, 1], out_k[y, x, 2] = r, g, b
                else:
                    out_k[y, x, 0] = out_k[y, x, 1] = out_k[y, x, 2] = 0
                out_k[y, x, 3] = m
                if inv:
                    out_c[y, x, 0], out_c[y, x, 1], out_c[y, x, 2] = r, g, b
                else:
                    out_c[y, x, 0] = out_c[y, x, 1] = out_c[y, x, 2] = 0
                out_c[y, x, 3] = inv
    COMPILED = True
except ImportError:   # same result, slower
    _cut_kernel = _cut_numpy
    COMPILED = False


def cut(target: Path, alpha: np.ndarray, recover: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(kept, inverted) RGBA uint8 arrays: alpha = the matte, and the matte
    inverted; colour under full transparency is black. recover: composite the
    target over black first (for frames whose own alpha hid dark colour)."""
    src = _load_target(target, recover)
    if src.shape[:2] != alpha.shape:
        raise ValueError(f"{target.name} is {src.shape[1]}×{src.shape[0]}, "
                         f"the matte is {alpha.shape[1]}×{alpha.shape[0]}")
    out_k = np.empty(alpha.shape + (4,), np.uint8)
    out_c = np.empty_like(out_k)
    _cut_kernel(np.ascontiguousarray(src), np.ascontiguousarray(alpha), out_k, out_c, recover)
    return out_k, out_c


def _save(arr: np.ndarray, path: Path, fmt: str, effort: int = 1, quality: int = SBS_QUALITY) -> None:
    tmp = path.with_name("." + path.name + ".part")
    if fmt == "sbs":        # JPEG has no alpha: the matte goes beside the colour, for players that take packed alpha
        sbs = np.concatenate([arr[..., :3], np.repeat(arr[..., 3:4], 3, 2)], 1)
        Image.fromarray(sbs).save(tmp, "JPEG", quality=int(quality), optimize=True)
        os.replace(tmp, path)
        return
    im = Image.frombuffer("RGBA", (arr.shape[1], arr.shape[0]), arr, "raw", "RGBA", 0, 1)
    if fmt == "webp":       # method 1: measured as small as 4, about 7x faster
        im.save(tmp, "WEBP", lossless=True, exact=True, method=1, quality=0)
    elif fmt == "webp95":   # colour lossy at 95; the matte (alpha) kept exact so edges don't shift
        im.save(tmp, "WEBP", quality=95, alpha_quality=100, exact=True, method=effort)
    else:
        im.save(tmp, "PNG", compress_level=1)
    os.replace(tmp, path)            # a stopped run never leaves half a file under the real name


def default_workers() -> int:
    """Every core, or fewer when Queue's "Spare for other apps" is set (the
    same count a pass leaves itself)."""
    from .throttle import THROTTLE
    cores = os.cpu_count() or 4
    if THROTTLE.level == "off":
        return cores
    return max(1, cores - (2 if THROTTLE.level == "10" else max(2, cores // 3)))


# ---------------------------------------------------------------- a run
class MatteJob:
    """One run in the background; the GUI polls status() and may cancel().
    Work goes matte by matte: each matte frame is read once and cuts that
    frame of every folder."""

    def __init__(self, p: dict, fmt: str = "webp95", recover: bool = False, skip_done: bool = True,
                 test: int = 0, workers: int | None = None, log=None, effort: int = 1, quality: int = SBS_QUALITY):
        if not p.get("ok"):
            raise ValueError(p.get("problem") or "the folders don't match the matte")
        if fmt not in FORMATS:
            raise ValueError(f"format must be one of {', '.join(FORMATS)}")
        if int(effort) not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(map(str, EFFORTS))}")
        self.plan, self.fmt, self.recover, self.skip_done = p, fmt, recover, skip_done
        self.effort = int(effort)
        self.quality = int(quality)
        if not 1 <= self.quality <= 100:
            raise ValueError("JPEG quality goes from 1 to 100")
        self.clean = tuple(p["matte"].get("clean") or (0, 255))   # as checked
        self.test = max(0, int(test or 0))
        self.workers = workers or default_workers()
        self.log = log or (lambda msg: None)
        self.cancel_ev = threading.Event()
        self.state, self.message, self.errors = "running", "", []
        self.done = self.skipped = self.cut = self.mattes_done = 0   # cut: frames written in this run
        self.bytes = 0                                                 # written in this run
        self._samples: list[tuple[float, int]] = []                    # (time, cut) for the recent speed
        self._logged = 0                                               # tenths of the way logged
        self._lock = threading.Lock()
        self.started, self.finished = time.time(), None
        self.tasks = self._tasks()
        self.total = sum(len(t[2]) for t in self.tasks)
        self.folder_done = {f["rel"]: 0 for f in self.plan["folders"]}
        self.folder_total = {f["rel"]: 0 for f in self.plan["folders"]}
        for t in self.tasks:
            for x in t[2]:
                self.folder_total[x[3]] += 1
        self.thread = threading.Thread(target=self._run, daemon=True, name="matte")

    def _tasks(self) -> list[tuple]:
        """[(i, matte path, [(target, kept path, inverted path) for each folder])]."""
        mattes = list_frames(Path(self.plan["matte"]["path"]))
        idx = range(len(mattes))
        if self.test:       # a few frames spread over the sequence
            n = min(self.test, len(mattes))
            idx = sorted({round(k * (len(mattes) - 1) / max(1, n - 1)) for k in range(n)})
        per = {i: [] for i in idx}
        for f in self.plan["folders"]:
            frames = list_frames(Path(f["path"]))
            dk, dc = Path(f["outs"][0]), Path(f["outs"][1])   # as Check showed them
            for i in idx:
                name = frames[i].stem + "." + EXT[self.fmt]
                per[i].append((frames[i], dk / name, dc / name, f["rel"]))
        return [(i, mattes[i], per[i]) for i in idx]

    def start(self) -> "MatteJob":
        opts = [self.fmt + (f" effort {self.effort}" if self.fmt == "webp95" else
                            f" (JPEG, colour | matte, quality {self.quality})" if self.fmt == "sbs" else "")]
        opts.append(f"matte cleaned {self.clean[0]}/{self.clean[1]}" if self.clean != (0, 255) else "matte as it is")
        if self.recover:
            opts.append("recover over black")
        opts.append(f"{self.workers} threads")
        if not COMPILED:
            opts.append("numba missing: slower")
        if self.test:
            opts.append(f"test {self.test} per folder")
        self.log(f"mattes started: {self.plan['matte']['path']} on {len(self.plan['folders'])} folder(s) "
                 f"under {self.plan['parent']}, {self.total} frames → {', '.join(self.plan['outs'])} "
                 f"({', '.join(opts)})")
        self.thread.start()
        return self

    def cancel(self) -> None:
        self.cancel_ev.set()

    def _one(self, task) -> None:
        _i, mpath, targets = task
        todo = []
        for t in targets:
            if self.skip_done and t[1].exists() and t[2].exists():
                with self._lock:
                    self.skipped += 1
                    self.done += 1
                    self.folder_done[t[3]] += 1
            else:
                todo.append(t)
        if not todo:
            with self._lock:
                self.mattes_done += 1
            return
        try:
            alpha = matte_alpha(mpath, self.clean)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.errors.append(f"{mpath}: {type(e).__name__}: {e}")
                self.done += len(todo)
                self.mattes_done += 1
                for t in todo:
                    self.folder_done[t[3]] += 1
            self.log(f"mattes: FAILED reading {mpath}:\n{traceback.format_exc()}")
            return
        for src, ok_path, cut_path, rel in todo:
            if self.cancel_ev.is_set():
                return
            try:
                kept, inv = cut(src, alpha, self.recover)
                ok_path.parent.mkdir(parents=True, exist_ok=True)
                cut_path.parent.mkdir(parents=True, exist_ok=True)
                _save(kept, ok_path, self.fmt, self.effort, self.quality)
                _save(inv, cut_path, self.fmt, self.effort, self.quality)
                n = ok_path.stat().st_size + cut_path.stat().st_size
                with self._lock:
                    self.cut += 1
                    self.bytes += n
            except Exception as e:  # noqa: BLE001
                with self._lock:
                    self.errors.append(f"{src}: {type(e).__name__}: {e}")
                self.log(f"mattes: FAILED on {src} with {mpath.name}:\n{traceback.format_exc()}")
            finally:
                with self._lock:
                    self.done += 1
                    self.folder_done[rel] += 1
                self._log_progress()
        with self._lock:
            self.mattes_done += 1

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
        el = self.finished - self.started
        self.log(f"mattes {self.state}: {self.message} in {_fmt_secs(el)}"
                 + (f", {self.cut / el:.1f} frames/s on {self.workers} threads, {self.bytes / 1e6:.0f} MB written"
                    if self.cut and el > 0 else ""))

    def _speed(self) -> float:
        """Frames cut a second: over the last ~15 s when there's enough of it,
        otherwise since the start."""
        now = time.time()
        with self._lock:
            cut = self.cut
            self._samples.append((now, cut))
            self._samples = [x for x in self._samples if now - x[0] <= 15]
        t0, c0 = self._samples[0]
        if now - t0 >= 3 and cut > c0:
            return (cut - c0) / (now - t0)
        el = now - self.started
        return cut / el if el > 0 and cut else 0.0

    def _log_progress(self) -> None:
        tenth = self.done * 10 // max(1, self.total)
        with self._lock:
            if tenth <= self._logged or tenth >= 10:
                return
            self._logged = tenth
        st = self.status()
        self.log(f"mattes {tenth * 10}%: {st['done']} / {st['total']} frames, matte frame {st['mattes_done']} "
                 f"of {st['mattes_total']}, {st['speed']:.1f} frames/s"
                 + (f", about {_fmt_secs(st['eta'])} left" if st["eta"] is not None else ""))

    def status(self) -> dict:
        end = self.finished or time.time()
        speed = self._speed() if self.state == "running" else (
            self.cut / (end - self.started) if self.cut and end > self.started else 0.0)
        left = self.total - self.done
        eta = round(left / speed) if self.state == "running" and speed > 0 and left else None
        return {"state": self.state, "message": self.message, "done": self.done, "total": self.total,
                "skipped": self.skipped, "cut": self.cut, "errors": self.errors[:20], "error_count": len(self.errors),
                "elapsed": round(end - self.started, 1), "outs": self.plan["outs"],
                "speed": round(speed, 2), "eta": eta, "mb": round(self.bytes / 1e6, 1),
                "mattes_done": self.mattes_done, "mattes_total": len(self.tasks), "workers": self.workers,
                "folders": [[r, self.folder_done[r], self.folder_total[r]] for r in self.folder_total]}


def _fmt_secs(s: float) -> str:
    s = int(round(s))
    if s < 90:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 90:
        return f"{m} min {s:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"

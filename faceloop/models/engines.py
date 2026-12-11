"""Choosing how to run an image model: PyTorch (the GPU), or the same network
converted to Core ML for the Neural Engine. IRN has its own version of this
(irn.py); this one is for every other model (spandrel models, the ncnn
ports, drop-ins).

Only when half precision is on, on a Mac with coremltools, for frames up to
MAX_PIXELS. For each frame size a model meets, the network is converted
once (from a full-precision copy kept on the CPU; the model on the GPU is
never touched), checked against PyTorch on a few of the real frames, timed,
and used only if it is clearly faster and its output close (a guard against
broken output, as for IRN). The choice is remembered in
weights/coreml/engines.json, failures too, so later runs don't test again:
they build only the winner and check it on one frame. Delete that file to
test again. Anything going wrong means PyTorch, as before.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import torch

from .. import activity
from ..activity import one_line

ACCURACY = 6 / 255        # mean difference from PyTorch an engine may have
TILE = 512                # frames over MAX_PIXELS: the Neural Engine in tiles this size …
TILE_OVERLAP = 16         # … each one's middle kept, at least this far from a cut (tiled())
RULE = 1.05               # the Neural Engine is used when it's as fast as PyTorch or faster: equal counts
                          # (within 5%, the timing's noise), as it frees the GPU for the rest (nesteps.py too)
MAX_PIXELS = 1024 * 1024  # bigger frames stay on PyTorch (fixed-size Neural Engine models get unwieldy)
SETUP = {"seconds": 0.0}

_WRITE = threading.Lock()


def update_json(path: Path, change) -> None:
    """Read a choices file, change(data), write it back, as one step: the
    pass, an estimate beside it (threads) and a speed test (another process)
    all write weights/coreml/engines.json. Each read the file, added its
    choice and wrote it through the same engines.tmp, so two at once lost
    one choice (the next run tested that size again) or both. A thread lock,
    a file lock for other processes, and a temporary file of each writer's
    own. Only a shortcut for next time: errors are ignored."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _WRITE, open(path.with_name(path.name + ".lock"), "w") as lk:
            try:
                import fcntl
                fcntl.flock(lk, fcntl.LOCK_EX)
            except ImportError:   # not on Windows: the thread lock only
                pass
            try:
                data = json.loads(path.read_text())
            except Exception:  # noqa: BLE001  (missing or unreadable: start again)
                data = {}
            if change(data) is False:
                return
            tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
            os.replace(tmp, path)
    except OSError:
        pass


def _sane(fn, x) -> bool:
    """A choice made before (by a pass or the speed test, against PyTorch) is
    trusted: the Core ML file is the same one that was checked then (its name
    carries the weights and the converter's version). One frame through it on
    the Neural Engine only, to see it loads and gives finite numbers; no
    PyTorch run to compare with, which cost a model load and a full-precision
    frame on the GPU at every size of every pass."""
    one = x[:1] if torch.is_tensor(x) else x[:1]
    y = fn(one.float() if torch.is_tensor(one) else one)
    return bool(torch.isfinite(y).all()) and y.numel() > 0
RETEST = False            # speedtest --engines: time again whatever engines.json says
BACKGROUND = True         # a new size runs on PyTorch while its Neural Engine version is prepared (coreml.in_background)


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _timed(fn, x, repeats=2):
    fn(x[:1])
    _sync(x.device)
    best, out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(x)
        _sync(x.device)
        best = min(best, time.perf_counter() - t0)
    return out, best / x.shape[0] * 1000


class EnginePicker:
    """Attached to a ModelRunner as runner.picker; runner calls pick()."""

    def __init__(self, runner, mid: str, weights: Path, folder: Path):
        self.runner = runner
        self.mid = mid
        self.weights = Path(weights)
        self.folder = Path(folder)                     # weights/coreml/
        self.cpu_copy = copy.deepcopy(runner.module).float().cpu().eval()
        self.chosen: dict = {}                         # (h, w) -> callable or None (= PyTorch)
        self.remember = True                           # False: speedtest, whose choices go to choices.json
        self.waiting: dict = {}                        # (h, w) -> the run that went on PyTorch while it was prepared

    # ------------------------------------------------------------ keys
    def _tag(self) -> str:
        try:
            st = self.weights.stat()
            raw = f"{self.weights.name}:{st.st_size}:{int(st.st_mtime)}"
        except OSError:
            raw = self.mid
        return hashlib.sha256(raw.encode()).hexdigest()[:8]

    def _key(self, h, w) -> str:
        try:
            import coremltools
            ctv = coremltools.__version__
        except Exception:  # noqa: BLE001
            ctv = "none"
        from .coreml import FORMAT_VERSION
        return (f"{self.mid}:{self._tag()}|{w}x{h}|fp16|{self.runner.dtype}|{self.runner.device.type}|"
                f"torch {torch.__version__}|coremltools {ctv}|v{FORMAT_VERSION}|rule {RULE}")

    def _load(self) -> dict:
        try:
            return json.loads((self.folder / "engines.json").read_text())
        except Exception:  # noqa: BLE001
            return {}

    def _save(self, key, name) -> None:
        if not getattr(self, "remember", True):   # VSRPicker shares this, without the flag
            return
        update_json(self.folder / "engines.json", lambda d: d.__setitem__(key, name))

    # ------------------------------------------------------------ engines
    def _coreml(self, hp, wp, say=None, limit=None, quant=None, calib=None):
        """The network on the Neural Engine at (hp, wp); quant: Core ML's
        8-bit quantization ("w8", "w8a8": coreml.convert; calib, frames to
        measure the activations on, padded to (hp, wp) here)."""
        from .coreml import FORMAT_VERSION, build
        q = f"-{quant}" if quant else ""
        name = f"{self.mid}-{self._tag()}-{wp}x{hp}-fp16{q}-v{FORMAT_VERSION}.mlpackage"
        if calib is not None:
            calib = self.runner._pad_req(calib.float().cpu())[0].numpy()
        ml = build(copy.deepcopy(self.cpu_copy), (1, 3, hp, wp), self.folder / name, "fp16", "ne", say=say, limit=limit,
                   quant=quant, calib=calib)
        r = self.runner

        def run(x):
            xp, h, w = r._pad_req(x)
            return ml(xp)[..., :h * r.scale, :w * r.scale]
        return run

    def pick(self, x: torch.Tensor, torch_fn):
        """The function to run frames of x's size with (None = PyTorch)."""
        h, w = x.shape[-2:]
        if (h, w) in self.waiting and self.waiting[(h, w)] is not activity.current_run():
            self.chosen.pop((h, w), None)               # a new run: choose again, now it may be ready
            self.waiting.pop((h, w), None)
        if (h, w) in self.chosen:
            return self.chosen[(h, w)]
        fn = None
        if BACKGROUND and self.remember and not RETEST and h * w <= MAX_PIXELS and self._prepare_first(x):
            self.chosen[(h, w)] = None
            self.waiting[(h, w)] = activity.current_run()
            return None
        t0 = time.time()
        try:
            with activity.doing(f"choosing where {self.mid} runs at {w}x{h} (once per size)"):
                fn = self._choose(x, torch_fn) if h * w <= MAX_PIXELS else self._choose_tiles(x, torch_fn)
        finally:
            SETUP["seconds"] += time.time() - t0
        self.chosen[(h, w)] = fn
        return fn

    def _prepare_first(self, x) -> bool:
        """True when this run should go on PyTorch while the Neural Engine
        version of the network is prepared in the background (coreml.in_background):
        the first time this size comes up, unless an earlier run or a
        speed test settled it already."""
        from . import coreml
        h, w = x.shape[-2:]
        r = self.runner
        what = f"{self.mid} on {w}x{h} frames"
        before = self._load().get(self._key(h, w))
        if before == "torch":
            return False
        if before is None:
            got = tool_choice(self.folder, f"model|{self.mid}|small", r.device)
            if got is not None and got != "ne":   # the GPU, or a quantized version: as before
                return False
        hp, wp = r._pad_req(x[:1])[0].shape[-2:]
        name = f"{self.mid}-{self._tag()}-{wp}x{hp}-fp16-v{coreml.FORMAT_VERSION}.mlpackage"
        try:
            state = coreml.in_background(self.folder / name,
                                         lambda: {"module": copy.deepcopy(self.cpu_copy), "shape": (1, 3, hp, wp)})
        except coreml.CrashedBefore as e:
            r.notes.append(f"{what} stays on PyTorch: {e}")
            return True
        except Exception as e:  # noqa: BLE001  (the background preparation failed: as a failed conversion)
            r.notes.append(f"{what} stays on PyTorch; the Neural Engine couldn't run it ({one_line(e, 120)})")
            self._save(self._key(h, w), "torch")
            return True
        if state == "busy":
            r.notes.append(f"{what} runs on PyTorch while it's prepared for the Neural Engine in the background "
                           "(once per size); the next run at this size chooses")
            return True
        return False

    def _choose(self, x, torch_fn):
        h, w = x.shape[-2:]
        r = self.runner
        hp, wp = r._pad_req(x[:1])[0].shape[-2:]
        key = self._key(h, w)
        what = f"{self.mid} on {w}x{h} frames"
        before = None if RETEST else self._load().get(key)
        if before == "torch":
            return None
        if before == "coreml-ne":
            try:
                fn = self._coreml(hp, wp)
                if _sane(fn, x):
                    r.notes.append(f"{what} runs on the Neural Engine (chosen on an earlier run)")
                    return fn
            except Exception:  # noqa: BLE001
                pass
        if before is None and not RETEST:
            followed, fn = self._follow_test(x, torch_fn, f"model|{self.mid}|small", "ne",
                                             lambda q: self._coreml(hp, wp, quant=q, calib=x[:4] if q else None))
            if followed:
                return fn
        sample = x[: min(4, x.shape[0])].float()
        try:
            ref, torch_ms = _timed(torch_fn, sample)
        except Exception:  # noqa: BLE001
            return None
        try:
            t0 = time.time()
            fn = self._coreml(hp, wp)
            setup = time.time() - t0
            out, ms = _timed(fn, sample)
            diff = float((out.float() - ref.float()).abs().mean()) if out.shape == ref.shape else float("inf")
        except Exception as e:  # noqa: BLE001
            from .coreml import CrashedBefore
            if isinstance(e, CrashedBefore):   # not a verdict: clearing the marker tries again
                r.notes.append(f"{what} stays on PyTorch: {e}")
                return None
            r.notes.append(f"{what} stays on PyTorch ({torch_ms:.1f} ms per frame); the Neural Engine "
                           f"couldn't run it ({one_line(e, 120)})")
            self._save(key, "torch")
            return None
        good = bool(torch.isfinite(out).all()) and diff <= ACCURACY
        if good and ms <= torch_ms * RULE:
            r.notes.append(f"{what} runs on the Neural Engine: {ms:.1f} ms per frame (PyTorch {torch_ms:.1f} ms; "
                           f"off by {diff * 255:.2f}/255 on average; converted in {setup:.0f} s)")
            self._save(key, "coreml-ne")
            return fn
        r.notes.append(f"{what} stays on PyTorch: {torch_ms:.1f} ms per frame (Neural Engine {ms:.1f} ms, "
                       f"off by {diff * 255:.2f}/255{'' if good else ', too far off'})")
        self._save(key, "torch")
        return None

    def _follow_test(self, x, torch_fn, key: str, ne_name: str, build):
        """A speed test's verdict for this model (tool_choice): (True, fn)
        when it settled it (fn None: PyTorch), (False, None) when no test
        did, or its Neural Engine came out too far off on a check frame."""
        h, w = x.shape[-2:]
        what = f"{self.mid} on {w}x{h} frames"
        got = tool_choice(self.folder, key, self.runner.device)
        if got is None:
            return False, None
        if got == "gpu":
            self.runner.notes.append(f"{what} stays on PyTorch (the speed test's choice for this model)")
            return True, None
        base, _, quant = got.partition("-")
        if base != ne_name:
            return False, None
        try:
            fn = build(quant or None)
            ok = _sane(fn, x)
        except Exception:  # noqa: BLE001
            return False, None
        if ok:
            where = ("on the Neural Engine" + (f" in {TILE}px tiles" if ne_name == "tiles" else "")
                     + {"w8": ", 8-bit weights", "w8a8": ", 8-bit"}.get(quant, ""))
            self.runner.notes.append(f"{what} runs {where} (the speed test's choice for this model)")
            return True, fn
        return False, None

    def _choose_tiles(self, x, torch_fn):
        """Frames over MAX_PIXELS: the same network converted once at TILE x TILE
        and run on the Neural Engine tile by tile (tiled()), timed against
        PyTorch on whole frames and chosen by the same rule (as fast or faster,
        within ACCURACY). Measured on an M-series Mac mini: waifu2x 2.6-7x faster
        at 1080x1440 and 1616x2160, the compact Real-ESRGAN 3x slower; so it's
        timed per model and size, as the rest."""
        h, w = x.shape[-2:]
        r = self.runner
        t = TILE - TILE % max(1, r.multiple_of)
        key = self._key(h, w)
        what = f"{self.mid} on {w}x{h} frames"
        before = None if RETEST else self._load().get(key)
        if before == "torch":
            return None

        def tiles_fn(fn):
            return lambda u: tiled(fn, u, r.scale, t, TILE_OVERLAP)
        if before == "coreml-tiles":
            try:
                fn = tiles_fn(self._coreml(t, t))
                if _sane(fn, x):
                    r.notes.append(f"{what} runs on the Neural Engine in {t}px tiles (chosen on an earlier run)")
                    return fn
            except Exception:  # noqa: BLE001
                pass
        if before is None and not RETEST:
            followed, fn = self._follow_test(x, torch_fn, f"model|{self.mid}|big", "tiles",
                                             lambda q: tiles_fn(self._coreml(t, t, quant=q,
                                                                             calib=x[:4, :, :t, :t] if q else None)))
            if followed:
                return fn
        sample = x[: min(2, x.shape[0])].float()     # big frames: two are enough, and memory is short
        try:
            ref, torch_ms = _timed(torch_fn, sample)
        except Exception:  # noqa: BLE001
            return None
        try:
            t0 = time.time()
            fn = tiles_fn(self._coreml(t, t))
            setup = time.time() - t0
            out, ms = _timed(fn, sample)
            diff = float((out.float() - ref.float()).abs().mean()) if out.shape == ref.shape else float("inf")
        except Exception as e:  # noqa: BLE001
            r.notes.append(f"{what} stays on PyTorch ({torch_ms:.1f} ms per frame); the Neural Engine couldn't run "
                           f"it in tiles ({type(e).__name__}: {str(e).splitlines()[0][:100] if str(e) else ''})")
            self._save(key, "torch")
            return None
        good = bool(torch.isfinite(out).all()) and diff <= ACCURACY
        if good and ms <= torch_ms * RULE:
            r.notes.append(f"{what} runs on the Neural Engine in {t}px tiles: {ms:.1f} ms per frame (PyTorch "
                           f"{torch_ms:.1f} ms; off by {diff * 255:.2f}/255 on average; converted in {setup:.0f} s)")
            self._save(key, "coreml-tiles")
            return fn
        r.notes.append(f"{what} stays on PyTorch: {torch_ms:.1f} ms per frame (Neural Engine in {t}px tiles "
                       f"{ms:.1f} ms, off by {diff * 255:.2f}/255{'' if good else ', too far off'})")
        self._save(key, "torch")
        return None


def can_pick(device: torch.device) -> bool:
    from .coreml import unavailable_reason
    return device.type != "cpu" and unavailable_reason() is None


def attach(runner, mid: str, weights: Path, folder: Path) -> None:
    """Give runner a picker if it can use one here."""
    if can_pick(runner.device):
        try:
            runner.picker = EnginePicker(runner, mid, weights, folder)
        except Exception:  # noqa: BLE001
            runner.picker = None



class VSRPicker:
    """The Neural Engine for BasicVSR: its two chains of 30 residual blocks
    and the reconstruction (all plain convolutions) are converted to Core ML
    per frame size; the optical flow (SPyNet, which samples the frame at
    moved positions) and the warping stay in PyTorch. Chosen like the
    other models (EnginePicker): timed on real frames against PyTorch, used
    only when clearly faster and close, remembered in engines.json."""

    def __init__(self, net, mid: str, weights: Path, folder: Path):
        self.net = net
        self.mid = mid
        self.weights = Path(weights)
        self.folder = Path(folder)
        self.cpu_copy = copy.deepcopy(net).float().cpu().eval()
        self.chosen: dict = {}

    _tag = EnginePicker._tag
    _load = EnginePicker._load
    _save = EnginePicker._save

    def _key(self, h, w) -> str:
        try:
            import coremltools
            ctv = coremltools.__version__
        except Exception:  # noqa: BLE001
            ctv = "none"
        from .coreml import FORMAT_VERSION
        dev = next(self.net.parameters()).device.type
        return (f"{self.mid}:{self._tag()}|{w}x{h}|fp16|vsr|{dev}|torch {torch.__version__}|"
                f"coremltools {ctv}|v{FORMAT_VERSION}|rule {RULE}")

    def _coreml(self, h, w) -> dict:
        from .basicvsr import ReconstructNet
        from .coreml import FORMAT_VERSION, build
        c = self.cpu_copy
        parts = {"b": (c.backward_resblocks, c.mid + 3), "f": (c.forward_resblocks, c.mid + 3),
                 "r": (ReconstructNet(c), 3 + 2 * c.mid)}
        out = {}
        for k, (mod, cin) in parts.items():
            name = f"{self.mid}-{self._tag()}-{k}-{w}x{h}-fp16-v{FORMAT_VERSION}.mlpackage"
            out[k] = build(copy.deepcopy(mod), (1, cin, h, w), self.folder / name, "fp16", "ne")
        return out

    def pick(self, frames: list):
        """The Core ML parts for frames of this size, or None (PyTorch)."""
        h, w = frames[0].shape[-2:]
        if (h, w) in self.chosen:
            return self.chosen[(h, w)]
        fn = None
        if h * w <= MAX_PIXELS:
            t0 = time.time()
            try:
                with activity.doing(f"choosing where {self.mid} runs at {w}x{h} (once per size)"):
                    fn = self._choose(frames)
            finally:
                SETUP["seconds"] += time.time() - t0
        self.chosen[(h, w)] = fn
        return fn

    def _run(self, frames, engine):
        net = self.net
        was, net.engine = net.engine, engine
        try:
            outs, _ = net.run_window(frames, "both", 1.0, None, None, _pick=False)
        finally:
            net.engine = was
        return torch.cat(outs, 0)

    def _timed(self, frames, engine):
        dev = frames[0].device
        self._run(frames[:1], engine)
        _sync(dev)
        t0 = time.perf_counter()
        out = self._run(frames, engine)
        _sync(dev)
        return out, (time.perf_counter() - t0) / len(frames) * 1000

    def _choose(self, frames):
        h, w = frames[0].shape[-2:]
        key = self._key(h, w)
        what = f"{self.mid} on {w}x{h} frames"
        notes = self.net.notes
        before = None if RETEST else self._load().get(key)
        if before == "torch":
            return None
        sample = frames[: min(3, len(frames))]
        if before == "coreml-ne":
            try:
                eng = self._coreml(h, w)
                if _sane(lambda u: self._run(u, eng), sample):
                    notes.append(f"{what}: its residual chains and reconstruction run on the Neural Engine "
                                 "(chosen on an earlier run)")
                    return eng
            except Exception:  # noqa: BLE001
                pass
        try:
            ref, torch_ms = self._timed(sample, None)
        except Exception:  # noqa: BLE001
            return None
        try:
            t0 = time.time()
            eng = self._coreml(h, w)
            setup = time.time() - t0
            out, ms = self._timed(sample, eng)
            diff = float((out.float() - ref.float()).abs().mean()) if out.shape == ref.shape else float("inf")
        except Exception as e:  # noqa: BLE001
            notes.append(f"{what} stays on PyTorch ({torch_ms:.1f} ms per frame); the Neural Engine "
                         f"couldn't run it ({type(e).__name__}: {str(e).splitlines()[0][:100] if str(e) else ''})")
            self._save(key, "torch")
            return None
        good = bool(torch.isfinite(out).all()) and diff <= ACCURACY
        if good and ms <= torch_ms * RULE:
            notes.append(f"{what}: residual chains and reconstruction run on the Neural Engine, flow on the GPU: "
                         f"{ms:.1f} ms per frame (PyTorch {torch_ms:.1f} ms; off by {diff * 255:.2f}/255; "
                         f"converted in {setup:.0f} s)")
            self._save(key, "coreml-ne")
            return eng
        notes.append(f"{what} stays on PyTorch: {torch_ms:.1f} ms per frame (with the Neural Engine {ms:.1f} ms, "
                     f"off by {diff * 255:.2f}/255{'' if good else ', too far off'})")
        self._save(key, "torch")
        return None


def attach_vsr(net, mid: str, weights: Path, folder: Path) -> None:
    net.picker = None
    if can_pick(next(net.parameters()).device):
        try:
            net.picker = VSRPicker(net, mid, weights, folder)
        except Exception:  # noqa: BLE001
            net.picker = None


def _remembered(path: Path, head: str, tail: str):
    """The engine engines.json remembers for a key starting with `head` and
    ending with `tail` (what's between, the half-precision type, is only known
    once the model loads), or None."""
    try:
        data = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None
    for k, v in data.items():
        if k.startswith(head) and k.endswith(tail):
            return v
    return None


def _versions(device: torch.device) -> str:
    try:
        import coremltools
        ctv = coremltools.__version__
    except Exception:  # noqa: BLE001
        ctv = "none"
    from .coreml import FORMAT_VERSION
    return f"|{device.type}|torch {torch.__version__}|coremltools {ctv}|v{FORMAT_VERSION}|rule {RULE}"


def _weights_tag(p: Path) -> str | None:
    try:
        st = p.stat()
    except OSError:
        return None
    return hashlib.sha256(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:8]


def planned(models, device: torch.device, precision: str, step: dict, w: int, h: int) -> dict | None:
    """Where an AI step will run, for the GUI, without loading anything:
    {"where": "ne" | "gpu" | "cpu" | "full" | "first", "label", "why"}. None for a step
    that isn't AI. Read from the choices earlier runs remembered (engines.json,
    which these pickers write) for this model, frame size, and versions."""
    from ..recipe import BLENDS, VSR_DEFAULT, irn_id
    op = step.get("op")
    if op not in ("model", "irn", "vsr"):
        return None
    gpu = {"mps": "GPU", "cuda": "GPU"}.get(device.type, "CPU")
    where = "gpu" if gpu == "GPU" else "cpu"
    if device.type == "cpu":
        return {"where": "cpu", "label": "CPU", "why": "no GPU here"}
    if precision != "fp16":
        return {"where": "full", "label": f"{gpu} · full precision",
                "why": "full precision has no Neural Engine: this step runs in PyTorch on the GPU"}
    from .coreml import unavailable_reason
    if unavailable_reason() is not None:
        return {"where": where, "label": gpu, "why": f"no Neural Engine here: {unavailable_reason()}"}
    if w * h > MAX_PIXELS and op != "model":
        return {"where": where, "label": gpu, "why": f"frames over {MAX_PIXELS // (1024 * 1024)} megapixel "
                                                     f"({w}×{h}) stay on the GPU"}
    tail = _versions(device)
    if op == "irn":
        mid = irn_id(step)
        info = models.catalog.get(mid)
        p = models.weights_dir / "irn" / info.args["file"] if info else None
        tag = _weights_tag(p) if p else None
        got = tag and _remembered(p.parent / "coreml" / "engines.json",
                                  f"{p.name}:{tag}|{step['direction']}|{w}x{h}|fp16|", tail)
    else:
        mid = step.get("model", VSR_DEFAULT) if op == "vsr" else step["model"]
        dn = step.get("dn")
        tag_id = mid
        if op == "model" and dn is not None and mid in BLENDS:
            if dn <= 0:
                mid = tag_id = BLENDS[mid]
            elif dn < 1:
                tag_id = f"{mid}-dn{dn:g}"
        info = models.catalog.get(mid)
        p = models.weights_dir / info.files[0]["path"] if info and info.files else None
        tag = _weights_tag(p) if p else None
        if tag is None:
            got = None
        elif op == "vsr":
            got = _remembered(models.weights_dir / "coreml" / "engines.json",
                              f"{mid}:{tag}|{w}x{h}|fp16|vsr|", tail)
        else:
            got = _remembered(models.weights_dir / "coreml" / "engines.json",
                              f"{tag_id}:{tag}|{w}x{h}|fp16|", tail)
    if got == "coreml-tiles":
        return {"where": "ne", "label": "Neural Engine, tiles",
                "why": f"an earlier run timed it at {w}×{h}: the Neural Engine in {TILE}px tiles was as fast or "
                       "faster, so it frees the GPU"}
    if got == "coreml-ne":
        return {"where": "ne", "label": "Neural Engine",
                "why": f"an earlier run timed it at {w}×{h}: the Neural Engine was as fast or faster, so it frees the GPU"}
    if got == "torch":
        return {"where": where, "label": gpu,
                "why": f"an earlier run timed it at {w}×{h}: the GPU was faster (or the Neural Engine couldn't run it)"}
    if got is None and op == "model":
        test = tool_choice(models.weights_dir / "coreml", f"model|{mid}|{model_class(h, w)}", device)
        if test == "gpu":
            return {"where": where, "label": gpu, "why": "the speed test chose the GPU for this model at this size"}
        if test and test.partition("-")[0] in ("ne", "tiles"):
            base, _, q = test.partition("-")
            bits = {"w8": ", 8-bit weights", "w8a8": ", 8-bit"}.get(q, "")
            return {"where": "ne", "label": "Neural Engine" + (", tiles" if base == "tiles" else "") + bits,
                    "why": "the speed test chose the Neural Engine for this model at this size"
                           + (f" (in {TILE}px tiles)" if base == "tiles" else "")
                           + {"w8": ", its weights in 8 bits", "w8a8": ", in 8-bit maths"}.get(q, "")}
    return {"where": "first", "label": "timed on first run",
            "why": f"not run at {w}×{h} yet: the first run times the GPU and the Neural Engine and uses the Neural Engine if it's as fast or faster; the log says which"}


def tiled(fn, x: torch.Tensor, scale: int, tile: int, overlap: int = 16, batch: int = 16) -> torch.Tensor:
    """x (N,3,H,W) through fn, which takes fixed-size (k,3,tile,tile) inputs
    (a network converted for the Neural Engine at one shape) and returns
    (k,3,tile*scale,tile*scale), by overlapping tiles of the frame. Each
    tile's window is a whole tile of the real frame wherever the frame is big
    enough (shifted inward at the edges, never padded), and only its middle,
    at least `overlap` pixels from a cut, is kept. Smaller frames are padded
    by repeating their edge. fn gets `batch` tiles at a time, each put in
    place as it comes back (all of a big frame's tiles at once came to
    gigabytes of output and swapped)."""
    n, c, h, w = x.shape
    s, core = scale, tile - 2 * overlap
    if core < 1:
        raise ValueError("tile must be bigger than twice the overlap")

    def cuts(size):   # (core start, core end, window start) along one axis
        out = []
        for a in range(0, size, core):
            b = min(size, a + core)
            ws = min(max(0, a - overlap), max(0, size - tile))
            out.append((a, b, ws))
        return out
    ys, xs = cuts(h), cuts(w)
    ph, pw = max(0, tile - h), max(0, tile - w)
    xp = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x
    jobs = [(i, cy, cx) for i in range(n) for cy in ys for cx in xs]
    out = None
    for b in range(0, len(jobs), batch):
        part = jobs[b:b + batch]
        outs = fn(torch.cat([xp[i:i + 1, :, wy:wy + tile, wx:wx + tile] for i, (_, _, wy), (_, _, wx) in part], 0))
        if out is None:
            out = torch.empty(n, c, h * s, w * s, dtype=outs.dtype, device=outs.device)
        for k, (i, (y0, y1, wy), (x0, x1, wx)) in enumerate(part):
            out[i, :, y0 * s:y1 * s, x0 * s:x1 * s] = \
                outs[k, :, (y0 - wy) * s:(y1 - wy) * s, (x0 - wx) * s:(x1 - wx) * s]
        del outs
    return out


# ------------------------------------------- the speed tests' choices
# speedtest --engines / --tiles / --neural write a verdict per tool here
# (weights/coreml/choices.json): a model up to a megapixel ("small") or over
# it ("big"), a tool shrinking, enlarging or keeping the size. A pass then
# follows it for that tool at any size of its kind, without timing (one
# frame's accuracy checked); a size an earlier pass already chose keeps its
# choice, and a tool no test has covered is timed by the pass as before.
# A verdict holds only for the versions it was made with.
def _choices_path(folder: Path) -> Path:
    return Path(folder) / "choices.json"


def tool_choice(folder: Path, key: str, device: torch.device):
    """"ne" | "tiles" | "gpu", models also "ne-w8", "ne-w8a8", "tiles-w8",
    "tiles-w8a8" (8-bit, coreml.QUANTS); None: no test has covered it here."""
    try:
        got = json.loads(_choices_path(folder).read_text()).get(key)
    except Exception:  # noqa: BLE001
        return None
    if not got or got.get("versions") != _versions(device):
        return None
    return got.get("choice")


def save_tool_choice(folder: Path, key: str, choice: str, device: torch.device, source: str) -> None:
    entry = {"choice": choice, "versions": _versions(device), "from": source,
             "when": time.strftime("%Y-%m-%d %H:%M")}
    update_json(_choices_path(folder), lambda d: d.__setitem__(key, entry))


def model_class(h: int, w: int) -> str:
    return "small" if h * w <= MAX_PIXELS else "big"


def step_class(step: dict, w: int, h: int, ow: int, oh: int) -> str:
    """The tool and which way it goes: 'step|resize|lanczos|shrink'."""
    name = step.get("method") or step.get("mode") or step.get("format") or ""
    way = "same" if (ow, oh) == (w, h) else "shrink" if ow * oh < w * h else "grow"
    return f"step|{step['op']}|{name}|{way}"


def forget(folder: Path, key: str) -> None:
    """Drop a size's remembered choice (engines.json), so the test's choice
    (choices.json) is what passes follow there."""
    update_json(Path(folder) / "engines.json", lambda d: d.pop(key, None) is not None)


def compare_variants(picker, x, torch_fn, h: int, w: int, tiles: bool = False, say=None, calib=None):
    """For a speed test: PyTorch against the Neural Engine in half precision
    and with Core ML's 8-bit quantization (coreml.QUANTS), on frames x (whole
    frames, or in TILE tiles). Returns (choice, rows): choice "gpu", or the
    Neural Engine way to use, of those as fast as PyTorch or faster (RULE) and
    within ACCURACY ("ne", "ne-w8", "ne-w8a8", or "tiles…"): half precision,
    unless an 8-bit way beats it by more than the timing's noise (RULE again:
    a few percent faster isn't worth pixels further off); rows [{way, ms,
    diff, prepare_s}] (diff in levels of 255; ms None when it couldn't run)."""
    from .coreml import QUANTS
    r = picker.runner
    say = say or (lambda m: None)
    base = "tiles" if tiles else "ne"
    t = TILE - TILE % max(1, r.multiple_of)
    hp, wp = (t, t) if tiles else r._pad_req(x[:1])[0].shape[-2:]
    calib = x[:4] if calib is None else calib
    ref, torch_ms = _timed(torch_fn, x)
    rows = [{"way": "gpu", "ms": round(torch_ms, 2), "diff": 0.0}]
    good = {}                                         # way -> ms, the ways that count
    for q in (None,) + QUANTS:
        way = base + (f"-{q}" if q else "")
        try:
            c = calib[:, :, :t, :t] if tiles else calib
            t0 = time.time()
            fn = picker._coreml(hp, wp, quant=q, calib=c if q else None, say=say)
            prepare_s = round(time.time() - t0, 1)
            if tiles:
                one = fn
                fn = lambda u, one=one: tiled(one, u, r.scale, t, TILE_OVERLAP)   # noqa: E731
            out, ms = _timed(fn, x)
            diff = float((out.float() - ref.float()).abs().mean()) if out.shape == ref.shape else float("inf")
            ok = bool(torch.isfinite(out).all()) and diff <= ACCURACY
            rows.append({"way": way, "ms": round(ms, 2), "diff": round(diff * 255, 2), "within": ok,
                         "prepare_s": prepare_s})
            if ok and ms <= torch_ms * RULE:
                good[way] = ms
        except Exception as e:  # noqa: BLE001
            rows.append({"way": way, "ms": None, "error": (str(e).splitlines() or [type(e).__name__])[0][:120]})
    if not good:
        return "gpu", rows
    if base in good:   # 8-bit only where it's clearly faster than half precision
        faster = {w_: ms for w_, ms in good.items() if w_ != base and ms * RULE < good[base]}
        return (min(faster, key=faster.get) if faster else base), rows
    return min(good, key=good.get), rows

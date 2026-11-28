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
import time
from pathlib import Path

import torch

ACCURACY = 6 / 255        # mean difference from PyTorch an engine may have
MAX_PIXELS = 1024 * 1024  # bigger frames stay on PyTorch (fixed-size Neural Engine models get unwieldy)
SETUP = {"seconds": 0.0}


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
                f"torch {torch.__version__}|coremltools {ctv}|v{FORMAT_VERSION}")

    def _load(self) -> dict:
        try:
            return json.loads((self.folder / "engines.json").read_text())
        except Exception:  # noqa: BLE001
            return {}

    def _save(self, key, name) -> None:
        p = self.folder / "engines.json"
        try:
            data = self._load()
            data[key] = name
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
            os.replace(tmp, p)
        except OSError:
            pass

    # ------------------------------------------------------------ engines
    def _coreml(self, hp, wp):
        from .coreml import FORMAT_VERSION, CoreMLRunner, convert
        name = f"{self.mid}-{self._tag()}-{wp}x{hp}-fp16-v{FORMAT_VERSION}.mlpackage"
        pkg = convert(copy.deepcopy(self.cpu_copy), (1, 3, hp, wp), self.folder / name, "fp16")
        ml = CoreMLRunner(pkg, "ne", "fp16")
        r = self.runner

        def run(x):
            xp, h, w = r._pad_req(x)
            return ml(xp)[..., :h * r.scale, :w * r.scale]
        return run

    def pick(self, x: torch.Tensor, torch_fn):
        """The function to run frames of x's size with (None = PyTorch)."""
        h, w = x.shape[-2:]
        if (h, w) in self.chosen:
            return self.chosen[(h, w)]
        fn = None
        if h * w <= MAX_PIXELS:
            t0 = time.time()
            try:
                fn = self._choose(x, torch_fn)
            finally:
                SETUP["seconds"] += time.time() - t0
        self.chosen[(h, w)] = fn
        return fn

    def _choose(self, x, torch_fn):
        h, w = x.shape[-2:]
        r = self.runner
        hp, wp = r._pad_req(x[:1])[0].shape[-2:]
        key = self._key(h, w)
        what = f"{self.mid} on {w}x{h} frames"
        before = self._load().get(key)
        if before == "torch":
            return None
        if before == "coreml-ne":
            try:
                fn = self._coreml(hp, wp)
                one = x[:1].float()
                diff = float((fn(one).float() - torch_fn(one).float()).abs().mean())
                if diff <= ACCURACY + 1 / 255:
                    r.notes.append(f"{what} runs on the Neural Engine (chosen on an earlier run; "
                                   f"off by {diff * 255:.2f}/255 from PyTorch on a check frame)")
                    return fn
            except Exception:  # noqa: BLE001
                pass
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
            r.notes.append(f"{what} stays on PyTorch ({torch_ms:.1f} ms per frame); the Neural Engine "
                           f"couldn't run it ({type(e).__name__}: {str(e).splitlines()[0][:100] if str(e) else ''})")
            self._save(key, "torch")
            return None
        good = bool(torch.isfinite(out).all()) and diff <= ACCURACY
        if good and ms < torch_ms * 0.95:
            r.notes.append(f"{what} runs on the Neural Engine: {ms:.1f} ms per frame (PyTorch {torch_ms:.1f} ms; "
                           f"off by {diff * 255:.2f}/255 on average; converted in {setup:.0f} s)")
            self._save(key, "coreml-ne")
            return fn
        r.notes.append(f"{what} stays on PyTorch: {torch_ms:.1f} ms per frame (Neural Engine {ms:.1f} ms, "
                       f"off by {diff * 255:.2f}/255{'' if good else ', too far off'})")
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


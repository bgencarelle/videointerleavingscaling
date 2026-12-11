"""The tools that aren't AI, on the Neural Engine where they're as fast or faster.

The Neural Engine sits idle while a pass runs its resizes, edge upscalers,
colour resolution, interlace and squash on the GPU. Where one of these runs
as fast there or faster (equal: within 5%, engines.RULE), a pass moves it, so the
GPU is free for the AI steps and for other apps. Nothing is rewritten: the
step's own PyTorch, as the pass runs it, is captured as a fixed network at
the frame size it meets (torch.export, checked to give the step's own pixels
on another frame), converted with Core ML in half precision (watched, see
coreml.build) and timed against the GPU on the pass's own frames. In half
precision some 8-bit values come out one level apart (measured: up to about
10% of them, never more than a level), the way the AI steps already differ
on the Neural Engine; a step whose values come out further off stays.

Choices are remembered in weights/coreml/engines.json (as for the models), so
later passes only build the winner and check it on one frame. The CPU tools
(codecs, ffmpeg's filters, hqx, EEDI2, NNEDI3) aren't PyTorch and stay.
"""
from __future__ import annotations

import copy
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from . import activity
from .activity import one_line

MAX_LEVELS = 2            # a value may come out at most this many levels apart …
MAX_SHARE = 0.25          # … and at most this share of values at all
OPS = ("resize", "xbr", "edi", "chroma", "video")
PREPARE_LIMIT = 60.0      # seconds Core ML may take preparing a step: a step that takes longer (the EWA
                          # filters enlarging took over 300 s) isn't one to wait for in a pass
BACKGROUND = True         # a new size runs on the GPU while its Neural Engine version is prepared (coreml.in_background)
NOT_PYTORCH = ("hqx", "eedi2", "nnedi3", "vt-fast", "vt-best", "metalfx")


class _Muted:
    """sys.stderr, except that what the threads in `quiet` write goes nowhere."""

    def __init__(self, stream):
        self.stream, self.quiet = stream, set()

    def write(self, data):
        import threading
        return len(data) if threading.get_ident() in self.quiet else self.stream.write(data)

    def __getattr__(self, name):
        return getattr(self.stream, name)


class _quiet_torch:
    """torch kept quiet while a step is captured. When a step can't be (it
    then simply stays on the GPU, with a one-line reason), torch.export
    writes a warning and the whole captured graph to the terminal, twice,
    which went into the Log as hundreds of lines. Only the capturing
    thread's output is dropped: a pass running alongside still logs."""

    _lock = __import__("threading").Lock()
    _users = 0

    def __enter__(self):
        import logging
        import sys
        import threading
        with _quiet_torch._lock:
            if not isinstance(sys.stderr, _Muted):
                sys.stderr = _Muted(sys.stderr)
            sys.stderr.quiet.add(threading.get_ident())
            _quiet_torch._users += 1
            self.log = logging.getLogger("torch")
            self.level = self.log.level
            self.log.setLevel(logging.CRITICAL)   # torch's loggers all sit under "torch"

    def __exit__(self, *exc):
        import sys
        import threading
        with _quiet_torch._lock:
            _quiet_torch._users -= 1
            if isinstance(sys.stderr, _Muted):
                sys.stderr.quiet.discard(threading.get_ident())
                if _quiet_torch._users == 0:
                    sys.stderr = sys.stderr.stream
                    self.log.setLevel(self.level)
        return False


def movable(step: dict) -> bool:
    op = step.get("op")
    return op in OPS and not (op == "edi" and step.get("method") in NOT_PYTORCH)


def _sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def _median_ms(fn, x, runs: int = 7) -> tuple[float, torch.Tensor]:   # tiny steps: several runs, or it's noise
    fn(x[:1])
    _sync(x.device)
    ts, y = [], None
    for _ in range(runs):
        t0 = time.perf_counter()
        y = fn(x)
        _sync(x.device)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) / x.shape[0] * 1000, y


class _OpNet(torch.nn.Module):
    def __init__(self, step, ctx):
        super().__init__()
        self.step, self.ctx = step, ctx

    def forward(self, x):
        from .engine import run_op
        return run_op(x, dict(self.step), self.ctx)


class StepEngines:
    """Attached to a pass's StepContext (ctx.ne); apply_step asks pick()."""

    def __init__(self, folder: Path, device: torch.device):
        self.folder = Path(folder)
        self.device = device
        self.chosen: dict = {}    # key -> callable or None (as written)
        self.waiting: dict = {}   # key -> the run that stayed on the GPU while it was prepared
        self.notes: list[str] = []

    # ------------------------------------------------------------ keys
    def _key(self, step: dict, ctx, h: int, w: int) -> str:
        from .models.engines import _versions
        from .video import field_kept
        extra = ""
        if step["op"] == "video" and step.get("mode") == "fields":   # which field it keeps changes with the cycle
            extra = f"|field {field_kept(step.get('field', 'alternate'), ctx.cycle)}"
        return (f"step:{json.dumps(step, sort_keys=True)}|{w}x{h}|src {ctx.src}|loop {ctx.loop}|turn {ctx.turn % 180}"
                f"|{ctx.light}|{ctx.rounding}{extra}{_versions(self.device)}")

    def _path(self):
        return self.folder / "engines.json"

    def _load(self) -> dict:
        try:
            return json.loads(self._path().read_text())
        except Exception:  # noqa: BLE001
            return {}

    def _save(self, key, name):
        from .models.engines import update_json
        update_json(self._path(), lambda d: d.__setitem__(key, name))

    def remembered(self, step: dict, ctx, h: int, w: int):
        """What an earlier pass chose for this step at this size: "coreml-ne",
        "torch" or None (not timed yet). For the GUI's badges."""
        return self._load().get(self._key(step, ctx, h, w))

    # ------------------------------------------------------------ choosing
    def pick(self, x: torch.Tensor, step: dict, ctx):
        """The function to run this step with on the Neural Engine, or None."""
        from .models.engines import MAX_PIXELS
        if not movable(step):
            return None
        h, w = x.shape[-2:]
        if h * w > MAX_PIXELS:
            return None
        key = self._key(step, ctx, h, w)
        if key in self.waiting and self.waiting[key] is not activity.current_run():
            self.chosen.pop(key, None)   # a new run: choose again, now it may be ready
            self.waiting.pop(key, None)
        if key not in self.chosen and BACKGROUND and self._prepare_first(x, step, ctx, key):
            self.chosen[key] = None
            self.waiting[key] = activity.current_run()
        if key not in self.chosen:
            from .models.irn import SETUP
            t0 = time.time()
            try:
                with activity.doing(f"choosing where {self._what(step, w, h)} runs (once per size)"):
                    self.chosen[key] = self._choose(x, step, ctx, key)
            except Exception as e:  # noqa: BLE001  (anything wrong: as written, as before)
                from .models.coreml import CrashedBefore
                self.notes.append(f"{self._what(step, w, h)} stays on the GPU ({e if isinstance(e, CrashedBefore) else one_line(e)})")
                if not isinstance(e, CrashedBefore):   # that one isn't a verdict: clearing the marker tries again
                    self._save(key, "torch")
                self.chosen[key] = None
            finally:
                SETUP["seconds"] += time.time() - t0
        return self.chosen[key]

    @staticmethod
    def _what(step, w, h):
        name = step.get("method") or step.get("mode") or step["op"]
        return f"{step['op']} {name} on {w}x{h} frames"

    def _package(self, key):
        from .models.coreml import FORMAT_VERSION
        return self.folder / f"step-{hashlib.sha256(key.encode()).hexdigest()[:16]}-v{FORMAT_VERSION}.mlpackage"

    def _prepare_first(self, x, step, ctx, key) -> bool:
        """True when this run should keep the step on the GPU while its
        Neural Engine version is prepared in the background: the first time
        this size comes up, unless an earlier run or a speed test settled it."""
        from .models import coreml
        h, w = x.shape[-2:]
        before = self._load().get(key)
        if before == "torch" or coreml.prepared(self._package(key)):
            return False
        if before is None:
            from .engine import run_op
            from .models.engines import step_class, tool_choice
            one = run_op(x[:1].clone(), step, ctx)
            if tool_choice(self.folder, step_class(step, w, h, one.shape[-1], one.shape[-2]), self.device) == "gpu":
                return False
        what = self._what(step, w, h)
        try:
            ep, shape = self._capture(x, step, ctx)
        except Exception:  # noqa: BLE001  (_choose finds the same and says so)
            return False
        try:
            state = coreml.in_background(self._package(key), lambda: {"module": ep, "shape": shape, "limit": PREPARE_LIMIT})
        except coreml.CrashedBefore as e:
            self.notes.append(f"{what} stays on the GPU ({e})")
            return True
        except Exception as e:  # noqa: BLE001
            self.notes.append(f"{what} stays on the GPU ({one_line(e)})")
            self._save(key, "torch")
            return True
        if state == "busy":
            self.notes.append(f"{what} stays on the GPU while it's prepared for the Neural Engine in the background "
                              "(once per size); the next run at this size chooses")
            return True
        return False

    def _network(self, x, step, ctx, key):
        """The step captured and converted for the Neural Engine: a function
        on (N,3,H,W) frames, as run_op returns them."""
        from .models.coreml import build
        ep, shape = self._capture(x, step, ctx)
        ml = build(ep, shape, self._package(key), "fp16", "ne", limit=PREPARE_LIMIT)
        dev = x.device
        return lambda t: ml(t).to(dev, torch.float32)

    def _capture(self, x, step, ctx):
        """(the step as a fixed network, torch.export, the shape it takes)."""
        from .engine import run_op
        c = copy.copy(ctx)
        c.check, c.models, c.ne, c.undo = None, None, None, []
        from . import fuse
        was = fuse.ENABLED
        fuse.set_enabled(False)   # plain PyTorch, which export can follow
        try:
            a = x[:1].detach().float().cpu().clone()
            b = (x[1:2] if x.shape[0] > 1 else x[:1].flip(-1)).detach().float().cpu().clone()
            with torch.no_grad():
                run_op(a.clone(), step, c)   # its weights built first: constants in the network
                with _quiet_torch():
                    ep = torch.export.export(_OpNet(step, c), (a,), strict=False).run_decompositions({})
                if not torch.equal(ep.module()(b.clone()), run_op(b.clone(), step, c)):
                    raise RuntimeError("it can't be captured as a fixed network")
        finally:
            fuse.set_enabled(was)
        return ep, tuple(a.shape)

    def _apart(self, y, ref, ctx):
        from .colour import quantize
        q = lambda t: (quantize(t.float().clone(), ctx.rounding, ctx.transfer) * 255).round()   # noqa: E731
        d = (q(y) - q(ref)).abs()
        return float((d > 0).float().mean()), float(d.max())

    def _choose(self, x, step, ctx, key):
        from .engine import run_op
        h, w = x.shape[-2:]
        what = self._what(step, w, h)
        before = self._load().get(key)
        if before == "torch":
            return None
        sample = x[: min(8, x.shape[0])]
        if before == "coreml-ne":   # trusted (models.engines._sane)
            from .models.engines import _sane
            fn = self._network(sample, step, ctx, key)
            if _sane(fn, sample):
                self.notes.append(f"{what} runs on the Neural Engine (chosen on an earlier run)")
                return fn
        if before is None:   # a speed test's verdict for this tool, at any size of its kind
            from .models.engines import step_class, tool_choice
            one = run_op(sample[:1].clone(), step, ctx)
            got = tool_choice(self.folder, step_class(step, w, h, one.shape[-1], one.shape[-2]), self.device)
            if got == "gpu":
                self.notes.append(f"{what} stays on the GPU (the speed test's choice for this tool)")
                return None
            if got == "ne":
                fn = self._network(sample, step, ctx, key)
                share, worst = self._apart(fn(sample[:1]), one, ctx)
                if worst <= MAX_LEVELS and share <= MAX_SHARE:
                    self.notes.append(f"{what} runs on the Neural Engine (the speed test's choice for this tool; "
                                      f"{share:.0%} of values a level apart on a check frame)")
                    self._save(key, "coreml-ne")   # checked once at this size: later passes trust it
                    return fn
        torch_ms, ref = _median_ms(lambda t: run_op(t.clone(), step, ctx), sample)
        fn = self._network(sample, step, ctx, key)
        ne_ms, y = _median_ms(fn, sample)
        share, worst = self._apart(y, ref, ctx)
        if worst > MAX_LEVELS or share > MAX_SHARE:
            self.notes.append(f"{what} stays on the GPU: on the Neural Engine {share:.0%} of values came out "
                              f"up to {worst:.0f} levels apart")
            self._save(key, "torch")
            return None
        from .models.engines import RULE
        if ne_ms <= torch_ms * RULE:
            self.notes.append(f"{what} moves to the Neural Engine (as fast or faster), freeing the GPU: {ne_ms:.2f} ms a frame "
                              f"(GPU {torch_ms:.2f} ms); {share:.0%} of values a level apart")
            self._save(key, "coreml-ne")
            return fn
        self.notes.append(f"{what} stays on the GPU: {torch_ms:.2f} ms a frame, Neural Engine {ne_ms:.2f} ms")
        self._save(key, "torch")
        return None

    def take_notes(self, seen: set) -> list[str]:
        out = [n for n in self.notes if n not in seen]
        seen.update(out)
        return out


def for_device(device: torch.device, weights_dir: Path | None) -> StepEngines | None:
    from .models import default_weights_dir
    from .models.engines import can_pick
    return StepEngines(Path(weights_dir or default_weights_dir()) / "coreml", device) if can_pick(device) else None

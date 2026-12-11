"""Running a network through Core ML, so it can use the Neural Engine.

PyTorch on a Mac reaches the GPU (MPS) but never the Neural Engine. Core ML
can, and it can also run the GPU its own way. Converting needs a fixed frame
size, so a network is converted once per (network, size, precision) the
first time a pass needs it, and kept in a folder next to the weights; later
runs load it from there.

Nothing here is trusted blindly: whoever uses a converted network checks its
output against PyTorch's on real frames and times it before choosing it
(see IRN._choose).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import threading
import warnings
from pathlib import Path

import numpy as np
import torch

from .. import activity, stop

# No conversion progress bars in the log. tqdm reads this when it's imported,
# so it has to be set before coremltools loads.
os.environ.setdefault("TQDM_DISABLE", "1")

UNITS = {"ne": "CPU_AND_NE", "all": "ALL", "gpu": "CPU_AND_GPU"}
UNIT_LABEL = {"ne": "the Neural Engine", "all": "Core ML (Neural Engine + GPU)", "gpu": "Core ML on the GPU"}
FORMAT_VERSION = 3  # bump when the converted graphs would change

_lock = threading.Lock()  # one conversion at a time


def unavailable_reason() -> str | None:
    """None if Core ML can run here, else why not."""
    if sys.platform != "darwin":
        return "Core ML needs macOS"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import coremltools  # noqa: F401
            from coremltools.models import MLModel  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return f"coremltools isn't installed ({e.__class__.__name__}); run setup.sh again"
    return None


class _Unshuffled(torch.nn.Module):
    """ESRGAN x2/x1 (spandrel's RRDBNet with a pixel unshuffle in front) with
    the frame size as plain numbers: its own forward does arithmetic on the
    traced size, which Core ML's converter can't take."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.model, self.f, self.scale = net.model, net.shuffle_factor, net.scale // net.shuffle_factor

    def forward(self, x):
        h, w = int(x.shape[-2]), int(x.shape[-1])
        f = self.f
        if h % f or w % f:
            x = torch.nn.functional.pad(x, (0, (-w) % f, 0, (-h) % f), mode="reflect")
        y = self.model(torch.pixel_unshuffle(x, f))
        return y[..., :h * self.scale, :w * self.scale]


class _StaticDySample(torch.nn.Module):
    """spandrel's DySample (the learned upsampler in RealPLKSR _dysample
    models) with the frame size as plain numbers, for the converter; the
    same sums otherwise."""

    def __init__(self, d: torch.nn.Module):
        super().__init__()
        self.scale, self.groups, self.end_convolution = d.scale, d.groups, d.end_convolution
        self.offset, self.scope = d.offset, d.scope
        if d.end_convolution:
            self.end_conv = d.end_conv
        self.register_buffer("init_pos", d.init_pos)

    def forward(self, x):
        F = torch.nn.functional
        offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        B, _, H, W = (int(v) for v in offset.shape)
        s = self.scale
        offset = offset.view(B, 2, -1, H, W)
        ch = torch.arange(H, dtype=x.dtype) + 0.5
        cw = torch.arange(W, dtype=x.dtype) + 0.5
        coords = torch.stack(torch.meshgrid([cw, ch], indexing="ij")).transpose(1, 2).unsqueeze(1).unsqueeze(0)
        norm = torch.tensor([float(W), float(H)], dtype=x.dtype).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / norm - 1
        coords = (F.pixel_shuffle(coords.reshape(B, -1, H, W), s).view(B, 2, -1, s * H, s * W)
                  .permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1))
        out = F.grid_sample(x.reshape(B * self.groups, -1, H, W), coords, mode="bilinear",
                            align_corners=False, padding_mode="border").view(B, -1, s * H, s * W)
        return self.end_conv(out) if self.end_convolution else out


def _traceable(module: torch.nn.Module) -> torch.nn.Module:
    if getattr(module, "shuffle_factor", None) and isinstance(getattr(module, "model", None), torch.nn.Module):
        return _Unshuffled(module).eval()   # a new module starts in training mode
    for name, sub in list(module.named_modules()):
        if type(sub).__name__ == "DySample" and name:
            parent = module.get_submodule(name.rsplit(".", 1)[0]) if "." in name else module
            setattr(parent, name.rsplit(".", 1)[-1], _StaticDySample(sub))
    return module


QUANTS = ("w8", "w8a8")   # 8-bit weights; 8-bit weights and activations (calibrated on frames)


def convert(module: torch.nn.Module, shape: tuple[int, ...], path: Path, precision: str,
            keep_fp32: frozenset = frozenset(), quant: str | None = None, calib=None) -> Path:
    """Trace `module` at `shape` (on the CPU, float32) and save it as an
    ML program at `path` (.mlpackage) unless it's already there. In half
    precision, ops whose type is in `keep_fp32` stay in float32 (they then
    run on the GPU or CPU, not the Neural Engine).

    quant, Core ML's own quantization (coremltools.optimize.coreml), on top
    of half precision: "w8" stores the weights in 8 bits (per channel,
    symmetric; layers under 2048 weights stay as they are); "w8a8" also runs
    the activations in 8 bits, their ranges measured on `calib` (frames,
    (N, C, H, W), at `shape`), which needs Core ML itself (a Mac)."""
    path = Path(path)
    if path.exists():
        return path
    with _lock:
        if path.exists():
            return path
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import coremltools as ct
            ml = None
            if isinstance(module, torch.export.ExportedProgram):   # already exported (speedtest --neural): float32 in and out
                ml = ct.convert(module, outputs=[ct.TensorType(name="y")], convert_to="mlprogram",
                                compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32,
                                minimum_deployment_target=ct.target.macOS14)
            else:
                module = _traceable(module.eval().float().cpu())
                ex = torch.rand(shape)
                with torch.no_grad():
                    module(ex)  # build any cached constants before tracing
                    traced = torch.jit.trace(module, ex, check_trace=False)
            io = np.float16 if precision == "fp16" else np.float32
            ml = ml or ct.convert(
                traced,
                inputs=[ct.TensorType(name="x", shape=shape, dtype=io)],
                outputs=[ct.TensorType(name="y", dtype=io)],
                convert_to="mlprogram",
                compute_precision=(ct.precision.FLOAT32 if precision != "fp16" else
                                   ct.transform.FP16ComputePrecision(op_selector=lambda op: op.op_type not in keep_fp32)
                                   if keep_fp32 else ct.precision.FLOAT16),
                minimum_deployment_target=ct.target.macOS14,
            )
            if quant:
                import coremltools.optimize.coreml as oc
                if quant not in QUANTS:
                    raise ValueError(f"unknown quantization {quant!r}")
                if quant == "w8a8":
                    if calib is None or len(calib) == 0:
                        raise ValueError("8-bit activations need frames to calibrate on")
                    acfg = oc.OptimizationConfig(
                        global_config=oc.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric"))
                    feed = np.float32 if isinstance(module, torch.export.ExportedProgram) else io
                    ml = oc.experimental.linear_quantize_activations(
                        ml, acfg, [{"x": np.ascontiguousarray(np.asarray(c, dtype=feed)[None])} for c in calib])
                wcfg = oc.OptimizationConfig(global_config=oc.OpLinearQuantizerConfig(
                    mode="linear_symmetric", dtype="int8", granularity="per_channel"))
                ml = oc.linear_quantize_weights(ml, wcfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=path.parent)) / path.name
        ml.save(str(tmp))
        try:
            os.replace(tmp, path)
        finally:
            shutil.rmtree(tmp.parent, ignore_errors=True)
    return path


class CoreMLRunner:
    """Calls a converted network on a torch batch (N,C,H,W); frames go
    through one at a time as a Core ML batch prediction."""

    def __init__(self, path: Path, units: str, precision: str):
        path = Path(path)
        compiled = path.with_suffix(".mlmodelc")  # compiled once, kept next to the package
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import coremltools as ct
            cu = getattr(ct.ComputeUnit, UNITS[units])
            self.model = None
            if compiled.exists():
                try:
                    self.model = ct.models.CompiledMLModel(str(compiled), compute_units=cu)
                except Exception:  # noqa: BLE001
                    shutil.rmtree(compiled, ignore_errors=True)
            if self.model is None:
                self.model = ct.models.MLModel(str(path), compute_units=cu)
                try:
                    src = self.model.get_compiled_model_path()
                    tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=path.parent)) / compiled.name
                    shutil.copytree(src, tmp)
                    os.replace(tmp, compiled)
                    shutil.rmtree(tmp.parent, ignore_errors=True)
                except Exception:  # noqa: BLE001
                    pass  # only saves compiling next time
        try:   # when it was last used, for Models, Neural Engine: Clear unused
            Path(str(path) + _USED).touch()
        except OSError:
            pass
        self.np_dtype = np.float16 if precision == "fp16" else np.float32
        self.units = units
        self._batch = True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        arr = x.detach().to("cpu", torch.float32).numpy().astype(self.np_dtype)
        feeds = [{"x": np.ascontiguousarray(a[None])} for a in arr]
        outs = None
        if len(feeds) > 1 and self._batch:
            try:
                outs = self.model.predict(feeds)
            except Exception:  # noqa: BLE001  (a compiled model may not take a list)
                self._batch = False
        if outs is None:
            outs = [self.model.predict(f) for f in feeds]
        y = np.concatenate([np.asarray(o["y"]) for o in outs], 0).astype(np.float32)
        return torch.from_numpy(y).to(dev)


# ------------------------------------------- preparing, watched from outside
# Core ML's first load of a network for the Neural Engine (Apple's compiler,
# in the aned service) can take minutes, or never finish, for some networks
# at some sizes (Real-ESRGAN's compact x4 at 256 and 512 on an M-series Mac
# mini), and it can't be interrupted: not by Ctrl-C, not by a timer in the
# same process. So the first conversion and load of each network and size
# happen in a separate process, watched: it says how long it's been, and is
# stopped at a time limit, which counts as "the Neural Engine couldn't run
# it" (the callers then stay on PyTorch, and remember that). Once that
# process has loaded and run the network, Core ML has it compiled, and
# loading it here is quick.
PREPARE_LIMIT = 600.0   # seconds
PREPARE_SAY = None      # where the progress lines go when the caller gives none (speedtest --engines)
_DONE = ".prepared"     # marker next to the package: the watched load finished
_FAILED = ".failed"     # why the watched process failed, for build's error


def _prepare_child(module_file: str, shape, path: str, precision: str, units: str, keep_fp32,
                   quant: str | None = None, calib_file: str | None = None) -> None:
    import logging
    logging.getLogger("coremltools").setLevel(logging.ERROR)   # its version warning, once per helper, is noise
    try:
        exported = module_file.endswith(".pt2")
        module = torch.export.load(module_file) if exported else torch.load(module_file, weights_only=False)
        calib = np.load(calib_file) if calib_file else None
        pkg = convert(module, tuple(shape), Path(path), precision, frozenset(keep_fp32), quant, calib)
        run = CoreMLRunner(pkg, units, "fp32" if exported else precision)
        run(torch.zeros(tuple(shape)))   # the first prediction finishes the compiling
        Path(str(pkg) + _DONE).write_text("ok")
    except Exception as e:  # noqa: BLE001  (the reason, for build's error, in place of a traceback)
        from ..activity import one_line
        Path(str(path) + _FAILED).write_text(one_line(e, 280))
        raise SystemExit(1)


# ------------------------------------------- a crash while preparing
# The first load of a network for the Neural Engine can also take faceloop
# down with it: macOS ends the process for lack of memory, or Core ML's own
# code crashes, and nothing in Python sees it happen (the log just stops).
# So while a network is prepared and first loaded, a marker sits next to it
# naming the faceloop process doing it. A marker left by a process that is
# gone means faceloop died there: that network and size then stay on the
# GPU (not remembered as a choice, so clearing the marker tries again:
# Settings, Core ML models), instead of crashing every time a pass gets there.
_PREPARING = ".preparing"   # {"pid", "started", "what"}: being prepared or first loaded by that process
_CRASHED = ".crashed"       # the same, left by a faceloop that died there
_LOADED = ".loaded"         # loaded and run once in faceloop itself: nothing left to guard
_USED = ".used"             # touched each time it's loaded
_mine: set = set()          # markers this process wrote and hasn't removed yet
_children: set = set()      # preparing processes running now (stopped when faceloop quits)
_marks_lock = threading.RLock()


class CrashedBefore(RuntimeError):
    """faceloop died the last time it prepared this network at this size."""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _what(path: Path) -> str:
    m = re.match(r"(.+?)-[0-9a-f]{8}-(?:(?:up|down)-)?(\d+x\d+)-", path.name)
    return f"{m.group(1)} at {m.group(2)}" if m else path.name


def left_behind(path: Path) -> dict | None:
    """A preparing marker next to `path` from a faceloop that's gone, turned
    into a crashed one: its contents, or None."""
    mark = Path(str(path) + _PREPARING)
    try:
        info = __import__("json").loads(mark.read_text())
    except (OSError, ValueError):
        info = None if not mark.exists() else {}
    if info is None:
        return None
    pid = int(info.get("pid") or 0)
    if pid == os.getpid() or (pid and _alive(pid)):
        return None
    try:
        os.replace(mark, Path(str(path) + _CRASHED))
    except OSError:
        return None
    info.setdefault("what", _what(Path(path)))
    return info


def crashed_before(folder: Path) -> list[dict]:
    """Markers in `folder` (and below) that a faceloop which is gone left
    while preparing a network (at start-up: see gui.environment's caller).
    Each: {"what", "started", "path"}."""
    out = []
    for mark in sorted(Path(folder).rglob("*" + _PREPARING)) if Path(folder).exists() else []:
        pkg = Path(str(mark)[:-len(_PREPARING)])
        info = left_behind(pkg)
        if info is not None:
            out.append({**info, "path": str(pkg)})
    return out


def _guard(path: Path, what: str) -> Path | None:
    """Raise CrashedBefore if faceloop died preparing this before; else put
    down this process's marker (returned, to take away when done), or None
    when the network was loaded here before."""
    if Path(str(path) + _LOADED).exists():
        return None
    left_behind(path)
    crashed = Path(str(path) + _CRASHED)
    if crashed.exists():
        try:
            when = __import__("json").loads(crashed.read_text()).get("started", "")
        except (OSError, ValueError):
            when = ""
        raise CrashedBefore(f"faceloop quit unexpectedly while preparing {what} for the Neural Engine"
                            f"{' (' + when + ')' if when else ''}, so it stays on the GPU "
                            "(Settings, Core ML models: Clear tries it again)")
    import datetime as _dt
    import json as _json
    mark = Path(str(path) + _PREPARING)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mark.write_text(_json.dumps({"pid": os.getpid(), "what": what,
                                     "started": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}))
    except OSError:
        return None
    with _marks_lock:
        _mine.add(str(mark))
    return mark


def _unguard(mark: Path | None, loaded: Path | None = None) -> None:
    if mark is None:
        return
    if loaded is not None:
        try:
            Path(str(loaded) + _LOADED).write_text("ok")
        except OSError:
            pass
    Path(mark).unlink(missing_ok=True)
    with _marks_lock:
        _mine.discard(str(mark))


def shutdown() -> None:
    """faceloop is quitting or restarting cleanly: stop preparing processes
    (their work is redone next time) and take this process's markers away,
    so they don't read as a crash."""
    with _marks_lock:
        kids, marks = list(_children), list(_mine)
        _children.clear()
        _mine.clear()
    for p in kids:
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass
    for m in marks:
        Path(m).unlink(missing_ok=True)


def prepared(path: Path) -> bool:
    return Path(str(path) + _DONE).exists()


def _prepare(module, shape, path: Path, precision: str, units: str, keep_fp32: frozenset,
             limit: float | None, say, quant, calib) -> bool:
    """The first conversion and load, in a watched process (see above).
    False when the network can't be handed to another process. Raises
    TimeoutError past `limit`, RuntimeError if the process fails."""
    import multiprocessing as mp
    import time as _time
    limit = PREPARE_LIMIT if limit is None else limit
    path.parent.mkdir(parents=True, exist_ok=True)
    exported = isinstance(module, torch.export.ExportedProgram)
    fd, mf = tempfile.mkstemp(suffix=".pt2" if exported else ".pt", dir=path.parent)
    os.close(fd)
    cf = None
    if calib is not None:
        fd, cf = tempfile.mkstemp(suffix=".npy", dir=path.parent)
        os.close(fd)
        np.save(cf, np.asarray(calib, dtype=np.float32))
    try:
        try:
            if exported:
                torch.export.save(module, mf)
            else:
                torch.save(module.eval().float().cpu(), mf)
        except Exception:  # noqa: BLE001
            return False
        p = mp.get_context("spawn").Process(target=_prepare_child, daemon=True,
                                            args=(mf, list(shape), str(path), precision, units, sorted(keep_fp32), quant, cf))
        t0 = told = _time.time()
        m = re.match(r"(.+?)-[0-9a-f]{8}-", path.name)
        what = (f"preparing {m.group(1) if m else path.stem} for the Neural Engine at "
                f"{shape[-1]}x{shape[-2]} (once per size; can take minutes)")
        from .. import throttle
        with activity.doing(what), throttle.room_for_preparing():
            p.start()
            with _marks_lock:
                _children.add(p)
            try:
                while True:
                    p.join(1.0)   # a second at a time, so a Stop ends it at once
                    if p.exitcode is not None:
                        break
                    try:
                        stop.check()
                    except stop.StopRequested:   # not remembered as a failure: it runs again next time
                        p.kill()
                        p.join(5)
                        raise
                    took = _time.time() - t0
                    if took > limit:
                        p.kill()
                        p.join(5)
                        raise TimeoutError(f"Core ML took over {limit:.0f} s preparing {path.name} for the Neural Engine; stopped")
                    if say and _time.time() - told >= 15:
                        told = _time.time()
                        say(f"    still preparing {path.name} for the Neural Engine ({took:.0f} s; stops at {limit:.0f} s)")
            finally:
                with _marks_lock:
                    _children.discard(p)
        if p.exitcode != 0:
            why = Path(str(path) + _FAILED)
            reason = (why.read_text() if why.exists() else
                      "macOS stopped it, most likely for lack of memory" if p.exitcode == -9 else f"exit {p.exitcode}")
            why.unlink(missing_ok=True)
            raise RuntimeError(f"preparing {path.name} for the Neural Engine failed: {reason}")
        return True
    finally:
        Path(mf).unlink(missing_ok=True)
        if cf:
            Path(cf).unlink(missing_ok=True)


def build(module: torch.nn.Module, shape: tuple[int, ...], path: Path, precision: str, units: str,
          keep_fp32: frozenset = frozenset(), limit: float | None = None, say=None,
          quant: str | None = None, calib=None) -> "CoreMLRunner":
    """convert + CoreMLRunner, the first time in a watched process (see
    above), then loaded and run once here, under a crash marker (see
    there). say(text) gets a line every 15 s while it runs. Raises
    TimeoutError past `limit` seconds (PREPARE_LIMIT), RuntimeError if the
    process fails or the network can't be handed to one (it isn't converted
    here, unwatched: that's what could take faceloop down), CrashedBefore if
    faceloop died preparing it before."""
    path = Path(path)
    say = say or PREPARE_SAY
    exported = isinstance(module, torch.export.ExportedProgram)
    mark = _guard(path, _what(path))
    try:
        if not prepared(path):
            if not _prepare(module, shape, path, precision, units, keep_fp32, limit, say, quant, calib):
                raise RuntimeError(f"{path.name} can't be handed to a separate process to prepare, so it stays on the GPU")
        run = CoreMLRunner(convert(module, shape, path, precision, keep_fp32, quant, calib), units,
                           "fp32" if exported else precision)
        if mark is not None:
            run(torch.zeros(tuple(shape)))   # the first prediction here, still under the marker
    except BaseException:
        _unguard(mark)   # a failure Python sees isn't a crash
        raise
    _unguard(mark, loaded=path)
    return run


# ------------------------------------------- preparing while the GPU works
# The first time a pass meets a network at a new size it needn't wait for
# the Neural Engine: it starts preparing it in the background (the watched
# process above) and runs on the GPU meanwhile. The next pass, or quick try,
# that meets that size then chooses as usual, with the network ready. A
# pass never switches engines part way through: its frames all get the same
# maths.
_bg: dict = {}   # str(path) -> {"thread", "error"}


def in_background(path: Path, args) -> str:
    """"ready" once `path` is prepared; "busy" while it's being prepared in
    the background (started here the first time, with args(): build's
    arguments as a dict: module, shape, and precision, units, keep_fp32,
    limit if not the defaults). Raises what the preparation raised, once."""
    path = Path(path)
    key = str(path)
    with _marks_lock:
        job = _bg.get(key)
        if job is None:
            if prepared(path):
                return "ready"
            mark = _guard(path, _what(path))   # CrashedBefore: straight to the caller
            job = _bg[key] = {"thread": None, "error": None}

            def work(a=args()):
                try:
                    if not _prepare(a["module"], tuple(a["shape"]), path, a.get("precision", "fp16"), a.get("units", "ne"),
                                    frozenset(a.get("keep_fp32", ())), a.get("limit"), None, None, None):
                        raise RuntimeError(f"{path.name} can't be handed to a separate process to prepare")
                except BaseException as e:  # noqa: BLE001
                    job["error"] = e
                finally:
                    _unguard(mark)   # the load here, under its own marker, comes when it's chosen

            job["thread"] = threading.Thread(target=work, daemon=True, name=f"prepare {path.name}")
            job["thread"].start()
    if job["thread"].is_alive():
        return "busy"
    with _marks_lock:
        _bg.pop(key, None)
    if job["error"] is not None:
        raise job["error"]
    return "ready"


def busy() -> list[str]:
    """What is being prepared in the background now."""
    with _marks_lock:
        return [_what(Path(k)) for k, j in _bg.items() if j["thread"] is not None and j["thread"].is_alive()]


# ------------------------------------------- housekeeping (Models, Neural Engine)
_EXTRAS = (_DONE, _FAILED, _PREPARING, _CRASHED, _LOADED, _USED)


def _size(p: Path) -> int:
    try:
        if p.is_dir():
            return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return p.stat().st_size
    except OSError:
        return 0


def networks(folder: Path) -> list[dict]:
    """The converted networks in `folder`: {"path", "what", "bytes", "used"
    (when last loaded, as a time), "crashed": faceloop died preparing it}."""
    out = []
    folder = Path(folder)
    if not folder.exists():
        return out
    for pkg in sorted(folder.glob("*.mlpackage")):
        compiled = pkg.with_suffix(".mlmodelc")
        used = Path(str(pkg) + _USED)
        try:
            when = (used if used.exists() else pkg).stat().st_mtime
        except OSError:
            when = 0.0
        out.append({"path": pkg, "what": _what(pkg), "bytes": _size(pkg) + _size(compiled), "used": when,
                    "crashed": Path(str(pkg) + _CRASHED).exists()})
    for mark in sorted(folder.glob("*" + _CRASHED)):   # died before the package was even saved
        pkg = Path(str(mark)[:-len(_CRASHED)])
        if not pkg.exists():
            out.append({"path": pkg, "what": _what(pkg), "bytes": 0, "used": mark.stat().st_mtime, "crashed": True})
    return out


def remove(pkg: Path) -> None:
    """A converted network, compiled copy and markers: converted again when next needed."""
    pkg = Path(pkg)
    shutil.rmtree(pkg, ignore_errors=True)
    shutil.rmtree(pkg.with_suffix(".mlmodelc"), ignore_errors=True)
    for ext in _EXTRAS:
        Path(str(pkg) + ext).unlink(missing_ok=True)


def try_again(pkg: Path) -> None:
    """Forget that faceloop died preparing it: the next pass at that size tries again."""
    Path(str(pkg) + _CRASHED).unlink(missing_ok=True)

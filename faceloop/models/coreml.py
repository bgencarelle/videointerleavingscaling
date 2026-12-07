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
        Path(str(path) + _FAILED).write_text(f"{type(e).__name__}: {e}"[:300])
        raise SystemExit(1)


def build(module: torch.nn.Module, shape: tuple[int, ...], path: Path, precision: str, units: str,
          keep_fp32: frozenset = frozenset(), limit: float | None = None, say=None,
          quant: str | None = None, calib=None) -> "CoreMLRunner":
    """convert + CoreMLRunner, the first time in a watched process (see
    above). say(text) gets a line every 15 s while it runs. Raises
    TimeoutError past `limit` seconds (PREPARE_LIMIT), RuntimeError if the
    process fails."""
    import multiprocessing as mp
    import time as _time
    path = Path(path)
    say = say or PREPARE_SAY
    if not Path(str(path) + _DONE).exists():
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
            except Exception:  # noqa: BLE001  (a network that can't be handed to another process: here, unwatched, as before)
                return CoreMLRunner(convert(module, shape, path, precision, keep_fp32, quant, calib), units,
                        "fp32" if isinstance(module, torch.export.ExportedProgram) else precision)
            p = mp.get_context("spawn").Process(target=_prepare_child, daemon=True,
                                                args=(mf, list(shape), str(path), precision, units, sorted(keep_fp32), quant, cf))
            t0 = told = _time.time()
            m = re.match(r"(.+?)-[0-9a-f]{8}-", path.name)
            what = (f"preparing {m.group(1) if m else path.stem} for the Neural Engine at "
                    f"{shape[-1]}x{shape[-2]} (once per size; can take minutes)")
            with activity.doing(what):
                p.start()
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
            if p.exitcode != 0:
                why = Path(str(path) + _FAILED)
                reason = (why.read_text() if why.exists() else
                          "macOS stopped it, most likely for lack of memory" if p.exitcode == -9 else f"exit {p.exitcode}")
                why.unlink(missing_ok=True)
                raise RuntimeError(f"preparing {path.name} for the Neural Engine failed: {reason}")
        finally:
            Path(mf).unlink(missing_ok=True)
            if cf:
                Path(cf).unlink(missing_ok=True)
    return CoreMLRunner(convert(module, shape, path, precision, keep_fp32, quant, calib), units,
                        "fp32" if isinstance(module, torch.export.ExportedProgram) else precision)

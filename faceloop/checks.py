"""Setup checks: what `selftest` prints and the GUI's "Check setup" shows.

Each check is {"name", "status": "ok" | "warn" | "fail", "detail", "fix"}:
fail means passes won't work or will be very slow; warn means some tools
won't work (or work slower) until it's fixed.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import time

import torch


def _row(name, status, detail="", fix=""):
    return {"name": name, "status": status, "detail": detail, "fix": fix}


def on_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def gpu_problem(device) -> str | None:
    """Why this Mac runs on the CPU, or None. Only on a Mac: elsewhere the CPU
    can be all there is."""
    if platform.system() != "Darwin" or getattr(device, "type", str(device)) == "mps":
        return None
    if platform.machine() != "arm64":
        return "this Python runs under Rosetta, so PyTorch can't use the Mac GPU"
    return "PyTorch can't use the Mac GPU (MPS), so everything runs on the CPU, many times slower"


def run_checks(device, models=None, say=None, with_models: bool = True) -> list[dict]:
    """Every check, in order; `say(row)` is called as each finishes."""
    out = []

    def add(row):
        out.append(row)
        if say:
            say(row)

    py = f"Python {platform.python_version()} on {platform.machine()}, PyTorch {torch.__version__}"
    if platform.system() == "Darwin" and platform.machine() != "arm64":
        add(_row("native Python", "fail", py + ": not native arm64 (Rosetta)",
                 "run ./setup.sh again: it installs Homebrew's native Python 3.13"))
    else:
        add(_row("native Python", "ok", py))
    why = gpu_problem(device)
    add(_row("Mac GPU", "fail", why, "run ./setup.sh again, then restart faceloop") if why
        else _row("GPU" if platform.system() != "Darwin" else "Mac GPU", "ok", f"device: {device}"))

    from .imageio import webp_backend
    lib, desc = webp_backend()
    add(_row("WebP writer", "ok" if lib is not None else "fail", desc,
             "" if lib is not None else "brew install webp, then restart faceloop"))

    from .kernels import KernelResizer
    r = KernelResizer()
    x = torch.rand(2, 3, 72, 96)
    a = r.resize(r.resize(x, 40, 30, "lanczos"), 96, 72, "bicubic")
    try:
        b = r.resize(r.resize(x.to(device), 40, 30, "lanczos"), 96, 72, "bicubic").cpu()
        d = float((a - b).abs().max())
        add(_row(f"resizing on {device}", "ok" if d < 1e-4 else "fail", f"largest difference from the CPU {d:.1e}",
                 "" if d < 1e-4 else "update PyTorch (setup.sh), and tell the developer"))
    except Exception as e:  # noqa: BLE001
        add(_row(f"resizing on {device}", "fail", f"{type(e).__name__}: {e}", "update PyTorch (setup.sh)"))

    if platform.system() == "Darwin":
        clt = subprocess.run(["xcode-select", "-p"], capture_output=True, text=True).returncode == 0
        cc = shutil.which("clang") and shutil.which("swiftc")
        add(_row("Xcode command line tools", "ok" if clt and cc else "warn",
                 "found" if clt and cc else "missing: EEDI2, NNEDI3, MetalFX and Apple's upscalers can't be built",
                 "" if clt and cc else "run: xcode-select --install"))

    if with_models and models is not None:
        have = [m for m in sorted(models.catalog) if models.is_downloaded(m)]
        if not have:
            add(_row("AI models", "ok", "none downloaded yet (the Models tab, or a step's Download button)"))
        for mid in have:
            t = time.time()
            try:
                ok, msg = models.check(mid, device)
            except Exception as e:  # noqa: BLE001
                ok, msg = False, f"{type(e).__name__}: {e}"
            add(_row(f"model {mid}", "ok" if ok else "fail", f"runs ({time.time() - t:.1f}s)" if ok else msg,
                     "" if ok else "delete it on the Models tab and download it again"))
    return out

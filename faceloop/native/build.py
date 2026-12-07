"""Compiles the vendored filters in this folder with the system compiler,
once per source version, into _build/."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path

from .. import activity

HERE = Path(__file__).parent
_lock = threading.Lock()
# -O3 and Apple Silicon tuning (no fast-math, so results don't change);
# falls back to plain -O2 if the compiler refuses
OPT = ["-O3"] + (["-mcpu=apple-m1"] if sys.platform == "darwin" and platform.machine() == "arm64" else [])


def _run(cmd, stdin: bytes | None = None):
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=600, input=stdin)
    except FileNotFoundError:
        raise RuntimeError("these filters need a C/C++ compiler: run 'xcode-select --install' once") from None
    return r.returncode == 0, (r.stderr or r.stdout).decode(errors="replace")[-1500:]


def library(name: str, main: str, deps: list[str], arm_extra: list[str] | None = None,
            c_files: list[str] | None = None) -> Path:
    """Build lib<name> from `main` (a .cpp including the filter); on arm64
    also try the filter's NEON code (`arm_extra`: C files, with
    -D<NAME>_ARM), falling back to plain C if that doesn't build.
    `c_files` are plain C sources compiled and linked in on every machine."""
    with _lock, activity.doing(f"compiling the {name} filter (once)"):
        files = ([HERE / main] + [HERE / d for d in deps] + [HERE / a for a in (arm_extra or [])]
                 + [HERE / c for c in (c_files or [])])
        cc, cxx = os.environ.get("CC", "cc"), os.environ.get("CXX", "c++")   # the usual overrides
        tag = hashlib.sha256(b"".join(p.read_bytes() for p in files) + platform.machine().encode()
                             + " ".join(OPT + [cc, cxx]).encode()).hexdigest()[:10]
        ext = "dylib" if sys.platform == "darwin" else "so"
        out = HERE / "_build" / f"lib{name}-{tag}.{ext}"
        if out.exists():
            return out
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(".tmp")
        opt = OPT if _run([cc, *OPT, "-x", "c", "-c", "-o", "/dev/null", "-"], b"int x;")[0] else ["-O2"]
        base = [cxx, *opt, "-std=c++14", "-shared", "-fPIC", "-I", str(HERE), "-o", str(tmp), str(HERE / main)]
        errors = []
        for c in c_files or []:
            o = out.parent / (Path(c).stem + f"-{tag}.o")
            good, msg = _run([cc, *opt, "-fPIC", "-c", str(HERE / c), "-o", str(o)])
            if not good:
                raise RuntimeError(f"couldn't compile {name} ({c}): {msg}")
            base.append(str(o))
        if arm_extra and platform.machine() in ("arm64", "aarch64"):
            objs = []
            ok = True
            for c in arm_extra:
                o = out.parent / (Path(c).stem + f"-{tag}.o")
                good, msg = _run([cc, *opt, "-fPIC", "-c", str(HERE / c), "-o", str(o)])
                if not good:
                    ok = False
                    errors.append(msg)
                    break
                objs.append(str(o))
            if ok:
                good, msg = _run(base + objs + [f"-D{name.upper()}_ARM"])
                if good:
                    tmp.replace(out)
                    return out
                errors.append(msg)
        good, msg = _run(base)
        if not good:
            raise RuntimeError(f"couldn't compile {name}: " + "\n".join(errors + [msg]))
        tmp.replace(out)
        return out


def program(name: str, main: str) -> Path:
    """Build the Swift program `main` into _build/<name>-<tag> with swiftc
    (Xcode's command line tools), once per source version."""
    with _lock, activity.doing(f"compiling the {name} helper (once)"):
        src = HERE / main
        swiftc = os.environ.get("SWIFTC", "swiftc")
        flags = ["-O", "-swift-version", "5"]
        tag = hashlib.sha256(src.read_bytes() + platform.machine().encode()
                             + " ".join(flags + [swiftc]).encode()).hexdigest()[:10]
        out = HERE / "_build" / f"{name}-{tag}"
        if out.exists():
            return out
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(".tmp")
        try:
            r = subprocess.run([swiftc, *flags, "-o", str(tmp), str(src)], capture_output=True, timeout=600)
        except FileNotFoundError:
            raise RuntimeError("Apple's upscalers need the Swift compiler: run 'xcode-select --install' once") from None
        if r.returncode != 0:
            raise RuntimeError(f"couldn't compile {name}: " + (r.stderr or r.stdout).decode(errors="replace")[-1500:])
        tmp.replace(out)
        return out

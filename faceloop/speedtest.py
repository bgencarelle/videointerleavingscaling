"""Time every scaler the way a pass runs it (apply_step, rounding included),
on each device, at the sizes a loop actually uses. Writes a JSON report.

    .venv/bin/python -m faceloop speedtest                 everything, GPU and CPU
    .venv/bin/python -m faceloop speedtest --only edi,xbr  just some kinds
    .venv/bin/python -m faceloop speedtest --engines       GPU against Neural Engine, a model of each kind
    .venv/bin/python -m faceloop speedtest --tiles         big frames: GPU against Neural Engine tiles
"""
from __future__ import annotations

import json
import platform
import re
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .colour import Transfer
from .engine import StepContext, apply_step, pick_device
from .kernels import KernelResizer
from .sizes import Size

SRC = Size(810, 1080)      # a typical source
LOOP = Size(162, 216)      # a typical loop size


def test_frames(n: int, size: Size, seed: int = 0) -> torch.Tensor:
    """Photo-like frames: smooth shading, hard edges, fine texture and flat
    areas, so data-dependent methods (prescreeners, pixel-art rules) take
    their usual paths. Whole 8-bit values, like a step's input."""
    rng = np.random.default_rng(seed)
    h, w = size.height, size.width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = []
    for i in range(n):
        base = 0.5 + 0.3 * np.sin(xx / (17 + 3 * i)) * np.cos(yy / (23 + i))
        img = np.stack([base, base * 0.8 + 0.1, 1 - base * 0.7], 0)
        for _ in range(6):   # hard-edged shapes
            cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.05, 0.25) * w
            m = (xx - cx) ** 2 + ((yy - cy) * 1.3) ** 2 < r * r
            img[:, m] = rng.uniform(0, 1, (3, 1))
        img[:, : h // 3, : w // 3] += rng.normal(0, 0.06, (3, h // 3, w // 3))   # texture
        img[:, -h // 4:, -w // 4:] = 0.35                                        # flat
        out.append(np.clip(img, 0, 1))
    x = torch.from_numpy(np.stack(out)).float()
    return torch.round(x * 255) / 255


def cases(models=None, only: set | None = None) -> list[dict]:
    """(kind, label, step, input size). Sizes: resizes at the lead-in
    (source -> loop) and inside a loop (loop -> ÷3, ÷3 -> loop); upscalers
    from the loop size, and from ÷3 for the big factors."""
    from .edi import METHODS as EDI, SCALES as EDI_SCALES
    from .kernels import METHODS as KM
    from .pixelart import SCALES as XBR_SCALES
    third = Size(LOOP.width // 3, LOOP.height // 3)
    out = []

    def add(kind, step, size, label=None):
        if only and kind not in only:
            return
        out.append({"kind": kind, "step": step, "size": size,
                    "label": label or json.dumps(step, separators=(",", ":"))})
    for m in (*KM, "dpid", "perceptual"):
        add("resize", {"op": "resize", "method": m, "width": LOOP.width}, SRC, f"{m} {SRC.width}->{LOOP.width}")
        add("resize", {"op": "resize", "method": m, "width": third.width}, LOOP, f"{m} {LOOP.width}->{third.width}")
        if m not in ("dpid", "perceptual"):   # those only shrink
            add("resize", {"op": "resize", "method": m, "width": LOOP.width}, third, f"{m} {third.width}->{LOOP.width}")
    for s in XBR_SCALES:
        add("xbr", {"op": "xbr", "scale": s}, LOOP, f"xbr x{s} from {LOOP.width}")
    for m in EDI:
        for s in EDI_SCALES[m]:
            size = LOOP if s <= 4 else third
            add("edi", {"op": "edi", "method": m, "scale": s}, size, f"{m} x{s} from {size.width}")
            if m == "nnedi3":
                add("edi", {"op": "edi", "method": m, "scale": s, "quality": "best"}, size,
                    f"{m} best x{s} from {size.width}")
    for mode in ("422", "420", "411", "410"):
        add("chroma", {"op": "chroma", "mode": mode}, LOOP, f"chroma {mode} at {LOOP.width}")
    add("video", {"op": "video", "mode": "fields", "field": "alternate", "rebuild": "linear"}, LOOP,
        f"fields linear at {LOOP.width}")
    add("video", {"op": "video", "mode": "squash", "axis": "x", "factor": 0.75, "down": "area", "up": "bicubic"},
        LOOP, f"squash x 0.75 at {LOOP.width}")
    for mode in ("unsharp", "gblur", "cas"):
        add("enhance", {"op": "enhance", "mode": mode}, LOOP, f"{mode} at {LOOP.width}")
    if models is not None:
        for mid, info in sorted(models.catalog.items()):
            if not models.is_downloaded(mid):
                continue
            if info.family == "irn":
                m = re.match(r"(irn|irnplus)-x(\d)(-finetune)?$", mid)
                if not m:
                    continue
                variant = "plus" if m[1] == "irnplus" else "finetune" if m[3] else "standard"
                sc = int(m[2])
                add("irn", {"op": "irn", "direction": "down", "scale": sc, "variant": variant}, LOOP,
                    f"{mid} down from {LOOP.width}")
                add("irn", {"op": "irn", "direction": "up", "scale": sc, "variant": variant},
                    Size(max(8, LOOP.width // sc), max(8, LOOP.height // sc)), f"{mid} up to ~{LOOP.width}")
            elif info.family == "vsr":
                add("vsr", {"op": "vsr", "model": mid}, third, f"{mid} from {third.width}")
            else:
                size = LOOP if info.scale <= 2 else third
                add("model", {"op": "model", "model": mid}, size, f"{mid} x{info.scale} from {size.width}")
    return out


def _sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def time_case(case: dict, dev: torch.device, frames: int, ctx: StepContext,
              budget: float = 3.0, slow: float = 30.0) -> dict:
    """Median seconds per frame over repeated runs (after a warm-up that
    also loads models and builds native code). A case whose warm-up takes
    longer than `slow` is timed once."""
    x = test_frames(frames, case["size"]).to(dev)
    try:
        t0 = time.perf_counter()
        y = apply_step(x, case["step"], ctx)
        _sync(dev)
        warm = time.perf_counter() - t0
        runs = []
        if warm < slow:
            t_end = time.perf_counter() + budget
            while len(runs) < 3 or (time.perf_counter() < t_end and len(runs) < 20):
                t0 = time.perf_counter()
                y = apply_step(x, case["step"], ctx)
                _sync(dev)
                runs.append(time.perf_counter() - t0)
        else:
            runs = [warm]
        sec = statistics.median(runs)
        out_px = y.shape[-1] * y.shape[-2]
        return {"ok": True, "ms_per_frame": 1000 * sec / frames, "out": [y.shape[-1], y.shape[-2]],
                "mpx_per_s": out_px * frames / sec / 1e6, "runs": len(runs), "warmup_s": warm}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}


def fusable(case: dict) -> bool:
    """Whether faceloop/fuse.py changes how this case runs."""
    from .retro import FUSABLE
    st = case["step"]
    if st["op"] == "xbr":
        return True
    if st["op"] == "edi":
        return st["method"] in ({"icbi", "nedi"} | FUSABLE)
    return st["op"] == "resize" and st.get("method") == "dpid"


def run(devices: list[str] | None = None, frames: int = 8, only: set | None = None, models=None,
        say=None, budget: float = 3.0, compile_too: bool = False) -> dict:
    """compile_too: time the fusable cases twice, plain and with every
    fusable function fused (device "+fused"); the first, compiling call
    isn't timed. Without it the cases run as passes would (automatic)."""
    devs = [pick_device(d) for d in devices] if devices else list(
        dict.fromkeys([pick_device(None), torch.device("cpu")]))
    from .gui import environment
    report = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "env": environment(), "frames": frames,
              "source": [SRC.width, SRC.height], "loop": [LOOP.width, LOOP.height], "results": []}
    todo = cases(models, only)
    from . import fuse
    say = say or (lambda m: print(m, flush=True))   # each line at once, also into a log file
    say(f"{len(todo)} cases x {len(devs)} device(s), {frames} frames each")
    runs = ([(d, False) for d in devs] + [(d, True) for d in devs]) if compile_too else [(d, None) for d in devs]
    was = fuse.ENABLED
    try:
        for dev, fz in runs:
            fuse.set_enabled(fz)
            ctx = StepContext(src=SRC, transfer=Transfer(), light="linear", rounding="srgb",
                              resizer=KernelResizer(), models=models, loop=LOOP)
            mine = [c for c in todo if not fz or fusable(c)]
            name = dev.type + ("+fused" if fz else "")
            for i, c in enumerate(mine, 1):
                r = time_case(c, dev, frames, ctx, budget=budget)
                r.update(kind=c["kind"], label=c["label"], step=c["step"], device=name,
                         size=[c["size"].width, c["size"].height])
                report["results"].append(r)
                msg = (f"{r['ms_per_frame']:9.2f} ms/frame {r['mpx_per_s']:8.2f} Mpx/s" if r["ok"]
                       else "  FAILED " + r["error"])
                say(f"[{name} {i}/{len(mine)}] {c['label']:44s} {msg}")
    finally:
        fuse.set_enabled(was)
    if compile_too:
        report["fuse_failed"] = dict(fuse.ERRORS)
    return report


def compare(report: dict) -> list[str]:
    """Per case, which device is faster and by how much."""
    by = {}
    for r in report["results"]:
        if r["ok"]:
            by.setdefault(r["label"], {})[r["device"]] = r["ms_per_frame"]
    lines = []
    for label, d in by.items():
        if len(d) > 1:
            best = min(d, key=d.get)
            other = max(d, key=d.get)
            lines.append(f"{label:44s} {best} {d[other] / d[best]:6.1f}x faster than {other}")
    return lines


def default_path() -> Path:
    from .gui import REPO
    host = re.sub(r"[^A-Za-z0-9-]", "", platform.node().split(".")[0]) or "mac"
    return REPO / "state" / f"speedtest-{host}-{time.strftime('%Y%m%d-%H%M')}.json"


ENGINE_MODELS = ["w2x-photo", "w2x-cunet", "rcugan-x2", "rcugan-x4", "realesr-animevideov3",
                 "realesr-general-x4v3", "realesrgan-x2plus", "realesrgan-x4plus", "basicvsr-reds4",
                 "span-pix-x4", "span-multijpg-x2", "realplksr-webphoto-x4", "realplksr-nomos2-x4",
                 "sain-x2-jpeg", "irn-x2"]


def engines(models, mids=None, frames: int = 4, say=None) -> list[dict]:
    """For each model, in half precision at the loop size: GPU against the
    Neural Engine, the way a pass chooses (models/engines.py), but timed
    afresh whatever an earlier run chose. One conversion per model, so the
    first time takes a while. Returns [{model, note}]."""
    from .models import engines as eng
    say = say or (lambda m: print(m, flush=True))
    dev = pick_device(None)
    if not eng.can_pick(dev):
        from .models.coreml import unavailable_reason
        say(f"no Neural Engine here ({unavailable_reason() or dev.type}): nothing to compare")
        return []
    eng.RETEST = True
    x = test_frames(frames, LOOP).to(dev)
    out = []
    try:
        for mid in mids or [m for m in ENGINE_MODELS if models.is_downloaded(m)]:
            if not models.is_downloaded(mid):
                say(f"{mid}: not downloaded, skipped")
                continue
            t0 = time.time()
            try:
                if models.catalog[mid].family == "irn":
                    m = models.get_irn(mid, dev, "fp16")
                    m.notes.clear()
                    m.engines.clear()
                    m.up(m.down(x).clamp(0, 1))
                    notes = list(m.notes)
                elif models.catalog[mid].family == "vsr":
                    from .models.basicvsr import run_vsr
                    net = models.get_vsr(mid, dev, "fp16")
                    net.notes.clear()
                    if net.picker is not None:
                        net.picker.chosen.clear()
                    run_vsr(net, x, [f"f{i}.png" for i in range(frames)], memory=frames)
                    notes = list(net.notes)
                else:
                    r = models.get(mid, dev, "fp16")
                    r.notes.clear()
                    if getattr(r, "picker", None) is not None:
                        r.picker.chosen.clear()
                    r(x)
                    notes = [n for n in r.notes if "frames" in n]
            except Exception as e:  # noqa: BLE001
                notes = [f"{mid}: failed ({type(e).__name__}: {str(e)[:120]})"]
            for n in notes or [f"{mid}: no engine choice made (frames too big, or no picker)"]:
                say(f"{n}   [{time.time() - t0:.0f} s]")
                out.append({"model": mid, "note": n})
    finally:
        eng.RETEST = False
    return out


TILE_MODELS = ["w2x-photo", "realesr-general-x4v3", "span-pix-x4"]   # fast ones, so the test stays short
TILE_SIZES = [Size(1080, 1440), Size(1616, 2160)]


def tiles(models, mids=None, sizes=None, tile: int = 512, overlap: int = 16, frames: int = 2, say=None,
          limit: float = 300.0) -> list[dict]:
    """Would big frames gain from the Neural Engine, cut into tiles? Frames
    over a megapixel stay on the GPU now (engines.MAX_PIXELS). For each model
    and frame size: the GPU on whole frames, as a pass runs them, against the
    same network converted once at one tile size and run on the Neural Engine
    tile by tile (engines.tiled), timed on the same frames, with how far the
    pixels are apart overall and along the tile cuts. Changes nothing a pass
    does. Returns [{model, size, gpu_ms, ne_ms, convert_s, diff, seam_diff, verdict}]."""
    from .models import engines as eng
    say = say or (lambda m: print(m, flush=True))
    dev = pick_device(None)
    if not eng.can_pick(dev):
        from .models.coreml import unavailable_reason
        say(f"no Neural Engine here ({unavailable_reason() or dev.type}): nothing to compare")
        return []

    def sync():
        if dev.type == "mps":
            torch.mps.synchronize()
    out = []
    for mid in mids or [m for m in TILE_MODELS if models.is_downloaded(m)]:
        info = models.catalog.get(mid)
        if info is None or info.family in ("irn", "vsr") or not models.is_downloaded(mid):
            say(f"{mid}: not an image model here, or not downloaded; skipped")
            continue
        r = models.get(mid, dev, "fp16")
        if r.picker is None:
            say(f"{mid}: no Neural Engine for it; skipped")
            continue
        t0 = time.time()
        try:
            t_ = tile - tile % max(1, r.multiple_of)
            say(f"{mid}: preparing it for the Neural Engine at {t_}x{t_} (the first time can take minutes) …")
            ne_fn = r.picker._coreml(t_, t_, say=say, limit=limit)
        except Exception as e:  # noqa: BLE001
            say(f"{mid}: no Neural Engine at {tile}x{tile}: {str(e)[:160] or type(e).__name__}")
            out.append({"model": mid, "tile": tile, "verdict": f"couldn't prepare: {str(e)[:160]}"})
            continue
        convert_s = time.time() - t0
        say(f"{mid}: converted for the Neural Engine at {t_}x{t_} in {convert_s:.0f} s")
        for size in sizes or TILE_SIZES:
            x = test_frames(frames, size).to(dev)
            r.micro = frames                       # time exactly these frames, no padding to a full chunk
            t2 = time.time()
            say(f"  {size.width}x{size.height}: GPU, whole frames (a first frame to warm up, then {frames}) …")
            r._call_torch(x[:1]); sync()           # warm up at this size
            t1 = time.perf_counter(); ref = r._call_torch(x); sync()
            gpu_ms = (time.perf_counter() - t1) / frames * 1000
            run = lambda t: ne_fn(t).to(dev, torch.float32)   # noqa: E731
            ref = ref.cpu()                        # big outputs: keep the GPU's memory for the next run
            say(f"  {size.width}x{size.height}: GPU done in {time.time() - t2:.0f} s; Neural Engine tiles …")
            t2 = time.time()
            eng.tiled(run, x[:1], r.scale, t_, overlap); sync()
            say(f"  {size.width}x{size.height}: Neural Engine ready after {time.time() - t2:.0f} s; timing …")
            t1 = time.perf_counter(); y = eng.tiled(run, x, r.scale, t_, overlap); sync()
            ne_ms = (time.perf_counter() - t1) / frames * 1000
            y = y.cpu()
            if dev.type == "mps":
                torch.mps.empty_cache()
            s, core = r.scale, t_ - 2 * overlap
            seam = torch.zeros(ref.shape[-2:], dtype=torch.bool)
            for k in range(core, size.height, core):
                seam[max(0, k * s - 2):k * s + 2, :] = True
            for k in range(core, size.width, core):
                seam[:, max(0, k * s - 2):k * s + 2] = True
            tot = cut = 0.0
            for i in range(frames):   # a frame at a time: at 1616x2160 x4 one frame's output is 0.7 GB
                d = (y[i] - ref[i]).abs().mean(0)
                tot += float(d.mean())
                cut += float(d[seam].mean()) if seam.any() else 0.0
            diff, seam_diff = tot / frames * 255, cut / frames * 255
            good = diff <= eng.ACCURACY * 255
            verdict = ("Neural Engine tiles faster" if good and ne_ms < gpu_ms * 0.95
                       else "GPU faster" if good else "tiles too far off")
            row = {"model": mid, "size": f"{size.width}x{size.height}", "tile": t_, "gpu_ms": round(gpu_ms, 1),
                   "ne_ms": round(ne_ms, 1), "convert_s": round(convert_s, 1), "diff": round(diff, 2),
                   "seam_diff": round(seam_diff, 2), "verdict": verdict}
            say(f"{mid} at {row['size']}: GPU {row['gpu_ms']} ms a frame, Neural Engine in {t_}px tiles "
                f"{row['ne_ms']} ms (converted once in {row['convert_s']} s); apart by {row['diff']}/255 "
                f"on average, {row['seam_diff']}/255 along the cuts: {verdict}")
            out.append(row)
            del x, ref, y
    return out

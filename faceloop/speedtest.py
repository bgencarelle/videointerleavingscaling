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
TILE_SIZES = [Size(162, 216), Size(405, 540), Size(810, 1080), Size(1080, 1440), Size(1616, 2160)]


def tiles(models, mids=None, sizes=None, tile: int = 512, overlap: int = 16, frames: int = 2, say=None,
          limit: float = 300.0, whole: bool = True) -> list[dict]:
    """GPU against the Neural Engine at small and big frame sizes. For each
    model and frame size, on the same frames: the GPU on whole frames, as a
    pass runs them; the Neural Engine on whole frames, converted for that
    size, as passes already can up to a megapixel (engines.MAX_PIXELS;
    whole=False skips it, as it means one conversion per size); and the
    Neural Engine tile by tile (engines.tiled), converted once at one tile
    size, which would work at any size. Small frames are timed in batches of
    16 (8 up to a megapixel), as a pass runs them. Says how far each is from
    the GPU's pixels (and along the tile cuts) and which is fastest within
    the accuracy passes allow. Changes nothing a pass does.
    Returns [{model, size, frames, gpu_ms, whole_ms, tiles_ms, ...}]."""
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

    def timed(fn, x):   # one frame to warm up, then all of them; (ms a frame, output on the CPU)
        fn(x[:1]); sync()
        t1 = time.perf_counter(); y = fn(x); sync()
        return (time.perf_counter() - t1) / x.shape[0] * 1000, y.float().cpu()

    def apart(y, ref, seam=None):   # mean difference in levels, a frame at a time (big outputs)
        tot = cut = 0.0
        for i in range(ref.shape[0]):
            d = (y[i] - ref[i]).abs().mean(0)
            tot += float(d.mean())
            cut += float(d[seam].mean()) if seam is not None and seam.any() else 0.0
        return tot / ref.shape[0] * 255, cut / ref.shape[0] * 255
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
        t_ = tile - tile % max(1, r.multiple_of)
        try:
            t0 = time.time()
            say(f"{mid}: preparing it for the Neural Engine in {t_}x{t_} tiles (the first time can take minutes) …")
            tile_fn = r.picker._coreml(t_, t_, say=say, limit=limit)
            say(f"{mid}: ready in {time.time() - t0:.0f} s")
        except Exception as e:  # noqa: BLE001
            say(f"{mid}: no Neural Engine in {t_}x{t_} tiles: {str(e)[:160] or type(e).__name__}")
            tile_fn = None
        for size in sizes or TILE_SIZES:
            px = size.width * size.height
            n = 16 if px <= 400_000 else 8 if px <= eng.MAX_PIXELS else frames
            x = test_frames(n, size).to(dev)
            tag = f"  {size.width}x{size.height}"
            row = {"model": mid, "size": f"{size.width}x{size.height}", "frames": n, "tile": t_}
            say(f"{tag}: GPU, whole frames, {n} at a time …")
            r.micro = n                            # as a pass batches them, no padding to a bigger chunk
            row["gpu_ms"], ref = timed(r._call_torch, x)
            row["gpu_ms"] = round(row["gpu_ms"], 1)
            ways = {"GPU": row["gpu_ms"]}
            if whole and px <= eng.MAX_PIXELS:
                try:
                    hp, wp = r._pad_req(x[:1])[0].shape[-2:]
                    say(f"{tag}: Neural Engine, whole frames (prepared for this size; the first time can take minutes) …")
                    fn = r.picker._coreml(hp, wp, say=say, limit=limit)
                    ms, y = timed(lambda t: fn(t).to(dev, torch.float32), x)
                    d, _ = apart(y, ref)
                    row.update(whole_ms=round(ms, 1), whole_diff=round(d, 2))
                    if d <= eng.ACCURACY * 255:
                        ways["Neural Engine, whole frames"] = row["whole_ms"]
                    del y
                except Exception as e:  # noqa: BLE001
                    row["whole"] = f"couldn't: {str(e)[:120]}"
                    say(f"{tag}: no Neural Engine on whole frames: {str(e)[:160] or type(e).__name__}")
            if tile_fn is not None:
                say(f"{tag}: Neural Engine, {t_}px tiles …")
                ms, y = timed(lambda t: eng.tiled(lambda u: tile_fn(u).to(dev, torch.float32), t, r.scale, t_, overlap), x)
                s, core = r.scale, t_ - 2 * overlap
                seam = torch.zeros(ref.shape[-2:], dtype=torch.bool)
                for k in range(core, size.height, core):
                    seam[max(0, k * s - 2):k * s + 2, :] = True
                for k in range(core, size.width, core):
                    seam[:, max(0, k * s - 2):k * s + 2] = True
                d, sd = apart(y, ref, seam)
                row.update(tiles_ms=round(ms, 1), tiles_diff=round(d, 2), seam_diff=round(sd, 2))
                if d <= eng.ACCURACY * 255:
                    ways[f"Neural Engine, {t_}px tiles"] = row["tiles_ms"]
                del y
            best = min(ways, key=ways.get)
            row["fastest"] = best
            parts = [f"GPU {row['gpu_ms']} ms"]
            if "whole_ms" in row:
                parts.append(f"Neural Engine whole {row['whole_ms']} ms ({row['whole_diff']}/255 apart)")
            if "tiles_ms" in row:
                parts.append(f"Neural Engine {t_}px tiles {row['tiles_ms']} ms ({row['tiles_diff']}/255 apart, "
                             f"{row['seam_diff']}/255 along the cuts)")
            say(f"{mid} at {row['size']}, a frame: " + "; ".join(parts) + f". Fastest: {best}"
                + (f", {ways['GPU'] / ways[best]:.1f}x the GPU" if best != "GPU" else ""))
            out.append(row)
            del x, ref
            if dev.type == "mps":
                torch.mps.empty_cache()
    return out


# ------------------------------------------- every tool on the Neural Engine
NOT_PYTORCH = {("edi", "hqx"): "the hqx C library", ("edi", "eedi2"): "the EEDI2 filter (compiled C)",
               ("edi", "nnedi3"): "the NNEDI3 filter (compiled C)", ("enhance", None): "ffmpeg's filter",
               ("compress", None): "the format's own encoder and decoder"}


def neural_cases(only: set | None = None) -> list[dict]:
    """Every tool that isn't AI, once each at a loop size: resizes shrinking
    (loop -> a third) and growing (a third -> loop), upscalers at their
    smallest factor, colour resolution, interlace, squash; and the CPU tools,
    which can only be listed."""
    seen, keep = set(), []
    for c in cases(None, only):
        st = c["step"]
        if st["op"] == "resize" and c["size"] == SRC:
            continue                                  # the loop-size ones are enough to tell
        if st["op"] in ("xbr", "edi"):                # one factor per upscaler: the smallest
            key = (st["op"], st.get("method"), st.get("quality"))
            if key in seen:
                continue
            seen.add(key)
        keep.append(c)
    if not only or "compress" in only:
        keep.append({"kind": "compress", "step": {"op": "compress", "format": "jpeg", "quality": 50},
                     "size": LOOP, "label": "every compression format"})
    return keep


def _median_ms(fn, frames: int, runs: int = 7):
    """ms a frame, the median of several runs (one run of a step that takes
    a tenth of a millisecond is mostly noise), and the last output."""
    ts, out = [], None
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return round(statistics.median(ts) / frames * 1000, 3), out


def _verdict(now_ms: float, ne_ms: float, now: str, share: float = 0.0, worst: float = 0.0) -> str:
    """By the rule passes use (nesteps.py): the Neural Engine as fast or
    faster (equal: within engines.RULE) and its values close enough moves."""
    from .models.engines import RULE
    from .nesteps import MAX_LEVELS, MAX_SHARE
    if worst > MAX_LEVELS or share > MAX_SHARE:
        return f"values too far off: would stay on the {now}"
    if ne_ms <= now_ms * RULE:
        return "Neural Engine as fast or faster: would move"
    return f"{now} faster: would stay"


class _StepNet(torch.nn.Module):
    """One step as a network, for tracing at one size."""

    def __init__(self, step, ctx):
        super().__init__()
        self.step, self.ctx = step, ctx

    def forward(self, x):
        return apply_step(x, dict(self.step), self.ctx)


def neural(only: set | None = None, frames: int = 16, limit: float = 120.0, say=None) -> list[dict]:
    """Every tool that isn't AI on the Neural Engine: each step, as a pass
    runs it (rounding included), traced at its size and converted with Core
    ML for the Neural Engine in half precision, then timed against how it
    runs now (GPU or CPU, its badge), on the same frames, with how many of
    its 8-bit output values come out different. A tool that won't convert
    says why; the CPU tools (C filters, codecs, ffmpeg) aren't PyTorch, so
    there's nothing to convert. Changes nothing a pass does."""
    import tempfile

    from . import fuse
    from .engine import placement
    from .models import engines as eng
    from .models.coreml import build
    say = say or (lambda m: print(m, flush=True))
    dev = pick_device(None)
    if not eng.can_pick(dev):
        from .models.coreml import unavailable_reason
        say(f"no Neural Engine here ({unavailable_reason() or dev.type}): nothing to compare")
        return []
    folder = Path(tempfile.mkdtemp(prefix="faceloop-neural-"))
    todo = neural_cases(only)
    say(f"{len(todo)} tools; each is converted for the Neural Engine first (up to {limit:.0f} s each), "
        f"so this can take a while; Ctrl-C stops it")
    out = []
    was = fuse.ENABLED
    try:
        for i, c in enumerate(todo, 1):
            st, size = c["step"], c["size"]
            head = f"[{i}/{len(todo)}] {c['label']}"
            why = NOT_PYTORCH.get((st["op"], st.get("method"))) or NOT_PYTORCH.get((st["op"], None))
            if why:
                say(f"{head}: runs as {why} on the CPU, not PyTorch: nothing to convert")
                out.append({"label": c["label"], "result": f"not PyTorch ({why})"})
                continue
            row = {"label": c["label"], "size": f"{size.width}x{size.height}"}
            x = test_frames(frames, size)
            now = placement(None, dev, "fp16", st, size.width, size.height)["label"]
            run_dev = dev if now == "GPU" else torch.device("cpu")
            fuse.set_enabled(None)
            ctx = StepContext(src=SRC, transfer=Transfer(), light="encoded", rounding="srgb",
                              resizer=KernelResizer(), models=None, loop=LOOP, hold_method="off")
            try:
                xd = x.to(run_dev)
                ref = apply_step(xd, st, ctx); _sync(run_dev)

                def go():
                    out = apply_step(xd, st, ctx); _sync(run_dev)
                    return out
                row["now_ms"], ref = _median_ms(go, frames)
                row["now"] = now
                ref = ref.float().cpu()
            except Exception as e:  # noqa: BLE001
                say(f"{head}: couldn't run it as it is ({type(e).__name__}); skipped")
                continue
            try:
                fuse.set_enabled(False)                     # plain PyTorch, which tracing can follow
                ctx_cpu = StepContext(src=SRC, transfer=Transfer(), light="encoded", rounding="srgb",
                                      resizer=KernelResizer(), models=None, loop=LOOP, hold_method="off")
                with torch.no_grad():
                    apply_step(x[:1].clone(), st, ctx_cpu)  # its weights built first, so they're constants in the graph
                    traced = torch.export.export(_StepNet(st, ctx_cpu), (x[:1].clone(),), strict=False).run_decompositions({})
                    if not torch.equal(traced.module()(x[1:2].clone()), apply_step(x[1:2].clone(), st, ctx_cpu)):
                        raise RuntimeError("its PyTorch can't be captured as a fixed network (it depends on the picture)")
                t0 = time.time()
                say(f"{head}: converting for the Neural Engine …")
                pkg = folder / f"t{i}.mlpackage"
                ml = build(traced, (1, 3, size.height, size.width), pkg, "fp16", "ne", limit=limit, say=say)
                row["convert_s"] = round(time.time() - t0, 1)
                ml(x[:1])
                row["ne_ms"], y = _median_ms(lambda: ml(x), frames)
                y = (y.float().clamp(0, 1) * 255).round()
                r8 = (ref.clamp(0, 1) * 255).round()
                if y.shape != r8.shape:
                    raise RuntimeError(f"came out {tuple(y.shape[-2:])}, not {tuple(r8.shape[-2:])}")
                d = (y - r8).abs()
                row["values_off"] = round(float((d > 0).float().mean()) * 100, 2)   # percent of 8-bit values
                row["max_off"] = int(d.max())
                row["result"] = _verdict(row["now_ms"], row["ne_ms"], now, row["values_off"] / 100, row["max_off"])
                say(f"{head}: {now} {row['now_ms']} ms a frame, Neural Engine {row['ne_ms']} ms "
                    f"(converted in {row['convert_s']} s); {row['values_off']}% of values differ, "
                    f"by up to {row['max_off']} levels: {row['result']}")
            except Exception as e:  # noqa: BLE001
                msg = str(e).splitlines()[0][:160] if str(e) else type(e).__name__
                row["result"] = f"doesn't convert: {msg}"
                say(f"{head}: {now} {row.get('now_ms')} ms a frame; doesn't run on the Neural Engine: {msg}")
            out.append(row)
    finally:
        fuse.set_enabled(was)
        import shutil
        shutil.rmtree(folder, ignore_errors=True)
    return out

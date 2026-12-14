"""Command line: python -m faceloop <command>

  models list                 show every model, its label and whether it's downloaded
  models fetch [ids|--all]    download (and checksum) models
  selftest                    check the GPU, the WebP writer and every downloaded model
  bench RECIPE --source DIR   time a few frames and estimate the full pass
  run RECIPE --source DIR --out DIR
  gui [--port 8765] [--no-browser] [--lan [--new-key]]
                              the GUI; --lan also serves it to other devices
                              on the network, with an access key
  mattes [--port 8765]        the GUI on its Mattes tab (just opens the tab
                              if faceloop is running already)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch


def _fmt_secs(s: float) -> str:
    s = int(round(s))
    if s < 90:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 90:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _fmt_bytes(b: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if b < 1024 or unit == "TB":
            return f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} TB"


def cmd_models(args):
    from .models import ModelManager
    mm = ModelManager()
    if args.action == "list":
        print(f"weights folder: {mm.weights_dir}")
        for fam in ("waifu2x", "realcugan", "spandrel", "dropin"):
            items = sorted((v for v in mm.catalog.values() if v.family == fam), key=lambda v: v.id)
            if not items:
                continue
            print(f"\n{fam}")
            for v in items:
                have = "yes" if mm.is_downloaded(v.id) else " - "
                sc = f"x{v.scale}" if v.scale else "x?"
                print(f"  [{have}] {v.id:28s} {sc:3s} {v.label:10s} {v.description}")
        for m in mm.manual:
            print(f"\nmanual: {m['id']}: {m['description']}")
        return 0
    ids = sorted(mm.catalog) if args.all else args.ids
    if not ids:
        print("name model ids, or use --all")
        return 2
    for mid in ids:
        if mid not in mm.catalog:
            print(f"unknown model {mid}")
            return 2
        if mm.catalog[mid].family == "dropin":
            continue
        t = time.time()
        mm.download(mid)
        print(f"ok  {mid}  ({time.time() - t:.1f}s)")
    return 0


def cmd_selftest(args):
    from .checks import run_checks
    from .engine import pick_device, total_ram_bytes
    from .models import ModelManager
    dev = pick_device(args.device)
    print(f"RAM {_fmt_bytes(total_ram_bytes())}")

    def say(r):
        mark = {"ok": "ok  ", "warn": "warn", "fail": "FAIL"}[r["status"]]
        print(f"  {mark} {r['name']:34s} {r['detail']}" + (f"\n       fix: {r['fix']}" if r["fix"] else ""))
    rows = run_checks(dev, ModelManager(), say)
    bad = [r for r in rows if r["status"] == "fail"]
    print("\nALL OK" if not bad else f"\n{len(bad)} CHECK(S) FAILED")
    return 0 if not bad else 1


def _load_recipe(path):
    from .recipe import Recipe
    return Recipe.load(path)


class EstimateCancelled(Exception):
    pass


def picture_dependent(step: dict) -> bool:
    """Steps whose time depends on what's in the frame: the deinterlacer
    enlargers decide per pixel how much work it needs (nnedi3's prescreener
    sends easy pixels to a cubic, EEDI2 searches further along busy edges),
    so as a loop piles up fine detail they get slower cycle by cycle; timed
    on clean source frames they come out low (nnedi3 best: 22 ms per frame in
    cycle 1 of a pass, 81 by cycle 11)."""
    return step.get("op") == "edi" and step.get("method") in ("nnedi3", "eedi2")


def cycle_curve(times: list[float], base: float, iterations: int, ceiling: float | None = None) -> list[float]:
    """Each cycle's time as a share of the first cycles' (`base`), for cycles
    1..iterations: as measured on frames run through the loop (`times`, one per
    cycle), then staying at the recent level (the last five, averaged: small
    samples are noisy), never above `ceiling` (the slowest the steps can get).
    The rise doesn't simply go on: nnedi3 best through nearest and xBR on a
    face rose to about 4.5x by cycle 20 and settled near 3x by cycle 40, with
    no prescreener at all 8.7x; continuing the rise overshoots."""
    if not times or base <= 0:
        return [1.0] * iterations
    r = [max(t / base, 0.0) for t in times]
    k = min(5, len(r))
    level = sum(r[-k:]) / k
    if ceiling:
        level = min(level, ceiling / base)
    return (r + [level] * iterations)[:iterations]


def bench(recipe, source: Path, frames: int | None = None, cycles: int | None = None, device=None,
          models=None, profile: bool = True, should_stop=None, budget: float = 30.0, on_progress=None,
          as_size: tuple[int, int] | None = None):
    """See _bench. Every model the recipe uses stays loaded while it times.
    as_size: time it on the source's frames scaled to this size (a later pass
    of a chain, whose frames are the earlier pass's saves)."""
    kw = dict(frames=frames, cycles=cycles, device=device, models=models, profile=profile,
              should_stop=should_stop, budget=budget, on_progress=on_progress, as_size=as_size)
    if models is None or not hasattr(models, "holding"):
        return _bench(recipe, source, **kw)
    with models.holding(recipe.models_loaded()):
        return _bench(recipe, source, **kw)


def _bench(recipe, source: Path, frames: int | None = None, cycles: int | None = None, device=None,
           models=None, profile: bool = True, should_stop=None, budget: float = 30.0, on_progress=None,
           as_size: tuple[int, int] | None = None):
    """Time each part of a pass per frame, then work the pass out from those.

    Every part (the lead-in, each cycle as it follows the one before it in the
    pattern, the finish, writing a file) runs twice on the same sample of
    frames: the first run sets things up (models loading, engines chosen and
    converted for the sizes it meets, kernels compiled) and isn't counted;
    the second is timed. Each cycle's steps are timed one by one in that run
    (with the GPU synced), which is also the breakdown shown. Then:

      time = frames x (lead-in + sum over the pass's cycles of that cycle's
             time + saves x (finish + writing))

    `cycles` is unused (kept for callers); `budget` bounds the later-cycles
    walk for recipes that slow down as the loop adds detail.
    `should_stop()` is checked between steps; when it returns True,
    EstimateCancelled is raised."""
    t_start = time.time()

    def say(msg):
        if on_progress:
            on_progress(msg)

    def check():
        if should_stop and should_stop():
            raise EstimateCancelled()
    import io
    from collections import Counter
    from .colour import Transfer, curves_from_icc
    from .engine import (StepContext, batch_sizes, check_pattern, finish_chunked,
                         lead_in_chunked, pick_device, run_cycle, run_steps, cycle_held, _held, is_preset)
    from .imageio import list_frames, load_frame, probe, webp_backend
    from .kernels import KernelResizer
    from .contact import step_label
    from .sizes import Size
    device = device or pick_device()
    allf = list_frames(source)
    if not allf:
        raise SystemExit(f"no frames in {source}")
    w, h, icc = probe(allf[0])
    if as_size:
        w, h = as_size
    src = Size(w, h)
    cycles_eff, _ = check_pattern(recipe, src, models)
    bs, chunk = batch_sizes(src, recipe, models=models)
    # the sample: frames spread over the source, as many as a batch holds up to 16
    n = max(1, min(frames or 16, bs, len(allf)))
    pick = [allf[int(i * (len(allf) - 1) / max(1, n - 1))] for i in range(n)] if n > 1 else allf[:1]
    say(f"reading {n} frames")
    arrs = [load_frame(p)[0] for p in pick]
    if as_size:   # as the earlier pass hands them over: its saves are this size
        from PIL import Image
        import numpy as np
        arrs = [a if a.shape[:2] == (h, w) else np.asarray(Image.fromarray(a).resize((w, h), Image.LANCZOS))
                for a in arrs]
    ctx = StepContext(src=src, transfer=Transfer(curves_from_icc(icc)[0]), light=recipe.light,
                      rounding=recipe.rounding, resizer=KernelResizer(), models=models,
                      precision=recipe.precision, colour_hold=recipe.colour_hold,
                      hold_method=recipe.hold_method, check=check,
                      hold_space=recipe.hold_space, hold_strength=recipe.hold_strength, hold_block=recipe.hold_block, hold_detail=recipe.hold_detail,
                      hold_ramp=recipe.hold_ramp, soft_clip=recipe.soft_clip)
    from .nesteps import for_device
    ctx.ne = for_device(device, getattr(models, "weights_dir", None))
    plen = len(recipe.pattern)

    def sync():
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    def twice(what, fn):
        """fn() once to set up (not counted), then once timed: (result, seconds per frame)."""
        check()
        say(f"setting up {what} (not counted)")
        fn()
        sync()
        check()
        say(f"timing {what}")
        t = time.time()
        y = fn()
        sync()
        return y, (time.time() - t) / n

    # lead-in
    x0, per_lead = twice("the lead-in", lambda: lead_in_chunked(arrs, recipe, ctx, chunk, device))

    # the cycles: each as it follows the one before it in the pattern (a cycle
    # ending at another size hands the next one that size)
    seq = [recipe.cycle_at(i) for i in range(1, recipe.iterations + 1)]
    if any(not recipe.runs(k, i) for i, k in enumerate(seq, 1)):   # a preset cycle set to run once: empty after
        cycles_eff = {**cycles_eff, "(skipped)": []}
        seq = [k if recipe.runs(k, i) else "(skipped)" for i, k in enumerate(seq, 1)]
    pairs = Counter(zip([None] + seq[:-1], seq))
    first_at = {}
    for i, pr in enumerate(zip([None] + seq[:-1], seq), 1):
        first_at.setdefault(pr, i)
    out_of = {}

    def after(prev):
        """What `prev` hands on, from the lead-in's frames (set up here too)."""
        if prev is None:
            return x0
        if prev not in out_of:
            check()
            say(f"setting up cycle {prev} (not counted)")
            ctx.cycle = first_at.get((None, prev), 1)
            out_of[prev] = run_cycle(x0, cycles_eff[prev], ctx)
        return out_of[prev]

    cost, steps = {}, []
    for (prev, k), _count in pairs.items():
        xin = after(prev)
        ctx.cycle = first_at[(prev, k)]
        stamps = []

        def one(xin=xin, k=k, keep=None):
            stamps.clear()
            sync()
            stamps.append(time.time())

            def cap(i, t):
                sync()
                stamps.append(time.time())
            y = run_steps(xin, cycles_eff[k], ctx, None, cap)
            if ctx.hold_method in ("curves", "grey", "grayworld") and ctx.cycle >= 1 and cycle_held(cycles_eff[k]) \
                    and not is_preset(cycles_eff[k]):
                y = _held(y, xin, ctx)
            return y
        what = f"cycle {k}" + (f" after {prev}" if prev is not None and len({p for p, q in pairs if q == k}) > 1 else "")
        y, per = twice(what, one)
        cost[(prev, k)] = per
        out_of.setdefault(k, y)
        if profile and not any(s["where"] == f"cycle {k}" for s in steps):
            for st, t0, t1 in zip(cycles_eff[k], stamps, stamps[1:]):
                steps.append({"where": f"cycle {k}", "step": step_label(st), "ms": (t1 - t0) / n * 1000})
    total_cycles = sum(cost[pr] * c for pr, c in pairs.items())
    per = per_first = total_cycles / max(1, recipe.iterations)
    if steps:
        tot = sum(st["ms"] for st in steps) or 1.0
        for st in steps:
            st["share"] = st["ms"] / tot

    # picture-dependent steps: run a few frames on through the loop, timing
    # each cycle, so the estimate follows them as they slow down
    later = None
    if recipe.iterations > plen and any(picture_dependent(st) for k in dict.fromkeys(recipe.pattern)
                                        for st in cycles_eff[k]):
        from .eedi import PRESCREEN
        horizon = min(recipe.iterations, 60)
        n_w = min(4, n)
        xw = x0[:n_w]
        times, t_age = [], time.time()
        for i in range(1, horizon + 1):
            check()
            say(f"timing later cycles ({i} of up to {horizon}, on {n_w} frames): this recipe slows down as the loop adds detail")
            ctx.cycle = i
            sync()
            t1 = time.time()
            xw = run_cycle(xw, cycles_eff[seq[i - 1]], ctx)
            sync()
            times.append((time.time() - t1) / n_w)
            if time.time() - t_age > max(10.0, budget) and i >= max(2 * plen, 6):
                break
        ceiling = None
        if any(st.get("method") == "nnedi3" for k in dict.fromkeys(recipe.pattern) for st in cycles_eff[k]
               if st.get("op") == "edi"):
            check()
            say("timing the slowest nnedi3 can get (every pixel through its network)")
            tok = PRESCREEN.set(0)
            try:
                worst = 0.0
                for k in dict.fromkeys(recipe.pattern):
                    sync()
                    t1 = time.time()
                    run_cycle(xw, cycles_eff[k], ctx)
                    sync()
                    worst += (time.time() - t1) / n_w
                ceiling = max(worst / plen, max(times))   # timing noise: never below what was seen
            finally:
                PRESCREEN.reset(tok)
        base_n = min(len(times), max(plen, 2))
        base = sum(times[:base_n]) / base_n
        curve = cycle_curve(times, base, recipe.iterations, ceiling)
        per = per_first * sum(curve) / len(curve)
        later = {"first_ms": per_first * 1000, "measured_to": len(times),
                 "last_ms": per_first * curve[len(times) - 1] * 1000,
                 "ceiling_ms": per_first * ceiling / base * 1000 if ceiling else None,
                 "end_ms": per_first * curve[-1] * 1000, "average_ms": per * 1000}
    ctx.cycle = 1

    # the finish, on what the pattern's last cycle hands on
    x_end = out_of.get(seq[-1], x0) if seq else x0
    fin, per_finish = twice("the finish", lambda: finish_chunked(x_end, recipe, ctx, chunk))

    # writing the files
    lib, _ = webp_backend()

    def encode():
        out = []
        for img in fin:
            if recipe.output.get("format", "webp") == "webp" and lib is not None:
                out.append(len(lib.encode_rgb(img, float(recipe.output.get("quality", 95)),
                                              bool(recipe.output.get("sharp_yuv", True)))))
            else:
                from PIL import Image
                buf = io.BytesIO()
                Image.fromarray(img).save(buf, "PNG" if recipe.output.get("format") == "png" else "WEBP", quality=95)
                out.append(len(buf.getvalue()))
        return out
    sizes, per_write = twice("writing the files", encode)
    avg = sum(sizes) / len(sizes)
    total_frames = len(allf)
    saves = len(recipe.save_points())
    return {
        "seconds_taken": time.time() - t_start,
        "device": str(device), "frames_timed": n, "cycles_timed": len(pairs), "batch_size": bs, "chunk": chunk,
        "sec_per_frame_cycle": per, "sec_per_frame_finish": per_finish, "sec_per_frame_lead": per_lead,
        "sec_per_frame_write": per_write,
        "sec_per_frame_first_cycles": per_first, "later_cycles": later,
        "frames": total_frames, "iterations": recipe.iterations, "loop": str(ctx.loop),
        "est_seconds": (per * recipe.iterations + (per_finish + per_write) * saves + per_lead) * total_frames,
        "est_bytes": avg * total_frames * saves, "saves": saves, "size": str(src), "steps": steps,
        "saved_size": f"{fin[0].shape[1]}x{fin[0].shape[0]}" if len(fin) else str(src),
        "precision": recipe.precision,
        "notes": ([_later_note(later, recipe.iterations)] if later else [])
                 + (models.take_notes(set(), recipe.model_ids()) if models is not None and hasattr(models, "take_notes") else [])
                 + (ctx.ne.take_notes(set()) if ctx.ne is not None else []),
    }


def _later_note(lc: dict, iterations: int) -> str:
    s = (f"This recipe slows down as the loop adds detail (its deinterlacer enlarger works harder on busy "
         f"pictures): {lc['first_ms']:.0f} ms per frame in the first cycles, {lc['last_ms']:.0f} by cycle "
         f"{lc['measured_to']}")
    if lc["ceiling_ms"]:
        s += f", at most {lc['ceiling_ms']:.0f} (every pixel through nnedi3's network)"
    if iterations > lc["measured_to"]:
        s += f"; about {lc['end_ms']:.0f} by cycle {iterations}"
    return s + f". The estimate uses the average over the pass, {lc['average_ms']:.0f} ms."


def cmd_bench(args):
    from .models import ModelManager
    from .engine import pick_device
    from .throttle import cap_gpu_memory
    if pick_device(args.device).type == "mps":
        cap_gpu_memory(4.0)
    r = _load_recipe(args.recipe)
    if args.precision:
        r.precision = args.precision
    mm = ModelManager()
    r.validate(mm.known_ids())
    res = bench(r, Path(args.source), frames=args.frames, cycles=args.cycles,
                device=pick_device(args.device), models=mm)
    print(f"device {res['device']}, source {res['frames']} frames at {res['size']}, loop size {res['loop']}")
    print(f"timed {res['frames_timed']} frames x {res['cycles_timed']} cycles: "
          f"{res['sec_per_frame_cycle'] * 1000:.1f} ms per frame per cycle"
          f"{' (pass average)' if res.get('later_cycles') else ''}, "
          f"finish {res['sec_per_frame_finish'] * 1000:.1f} ms per frame per save")
    print(f"estimated pass: {_fmt_secs(res['est_seconds'])} for {res['iterations']} cycles, "
          f"disk {_fmt_bytes(res['est_bytes'])} ({res['saves']} saved loops)")
    print(f"batches of {res['batch_size']} frames, full-size work in chunks of {res['chunk']}, "
          f"models in {res['precision']}")
    for note in res.get("notes", []):
        print(note)
    if res["steps"]:
        print("\nwhere one cycle's time goes (each step timed on its own):")
        for st in res["steps"]:
            bar = "#" * int(round(st["share"] * 40))
            print(f"  {st['where']:9s} {st['step'][:42]:42s} {st['ms']:8.2f} ms/frame {st['share'] * 100:5.1f}% {bar}")
    return 0


def cmd_run(args):
    from .engine import pick_device, run_pass
    from .throttle import cap_gpu_memory
    if pick_device(args.device).type == "mps":
        print(cap_gpu_memory(4.0))
    from .models import ModelManager
    r = _load_recipe(args.recipe)
    mm = ModelManager()
    t = time.time()
    res = run_pass(r, Path(args.source), Path(args.out), models=mm, device=pick_device(args.device),
                   batch_size=args.batch, frame_limit=args.limit, log=print,
                   step_sheets=args.step_sheets, sheet_frames=args.sheet_frames)
    print(f"done: {res.folder} ({_fmt_secs(time.time() - t)})")
    return 0


def cmd_gui(args):
    from .gui import App, serve
    from .engine import pick_device
    serve(port=args.port, open_browser=not args.no_browser, app=App(device=pick_device(args.device)),
          lan=args.lan, new_key=args.new_key, tab=getattr(args, "tab", ""))
    return 0


def cmd_convert(args):
    """A folder of frames (and every folder under it) to side-by-side JPEGs,
    JPEGs or smaller WebP: see convert.py."""
    from .convert import ConvertJob, plan
    try:
        p = plan(args.folder, args.to, args.quality, args.size, args.out, full_chroma=args.full_colour, scaler=args.scaler)
    except ValueError as e:
        print(f"error: {e}")
        return 1
    print(f"{p['frames']} frames in {p['folders']} folder(s), {p['bytes'] / 1e6:.0f} MB -> {p['out']}"
          + (f" ({p['done']} done already{', converting again' if args.overwrite else ', skipped'})" if p["done"] else ""))
    job = ConvertJob(p, overwrite=args.overwrite, workers=args.workers, log=print)
    try:
        job.run()
    except KeyboardInterrupt:
        job.cancel()
        print("stopped; run it again to continue")
        return 1
    for e in job.errors[:10]:
        print(f"  {e}")
    return 0 if job.state == "done" else 1


def cmd_mattes(args):
    """The GUI on its Mattes tab: if faceloop is running already, only the
    browser opens on it; otherwise it starts the way `gui` does."""
    import webbrowser
    try:
        _call(args.port, "/api/update/status", timeout=3)
    except OSError:
        args.tab, args.no_browser, args.lan, args.new_key = "mattes", False, False, False
        return cmd_gui(args)
    url = f"http://127.0.0.1:{args.port}/#mattes"
    print(f"faceloop is running already; opening {url}")
    webbrowser.open(url)
    return 0


def _call(port: int, path: str, body=None, timeout: float = 30):
    import json
    import urllib.request
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}" + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def cmd_stop(args):
    """Ask the GUI running on this Mac to quit cleanly: a running pass stops
    at its next resume point and stays queued. Returns once it has quit."""
    import json
    import time
    import urllib.error
    try:
        _call(args.port, "/api/quit", {})
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print("the faceloop running there is too old for this; stop it by hand (Ctrl-C, or kill)", file=sys.stderr)
        else:
            print(json.loads(e.read() or b"{}").get("error", e), file=sys.stderr)
        return 1
    except OSError:
        print(f"no faceloop GUI is answering on port {args.port}")
        return 0
    print("stopping (a running pass first reaches its next resume point)...")
    seen, t0 = "", time.time()
    while time.time() - t0 < args.timeout:
        time.sleep(1)
        try:
            st = _call(args.port, "/api/update/status", timeout=5)
        except OSError:
            print("faceloop has quit")
            return 0
        if st.get("message") and st["message"] != seen:
            print(st["message"])
            seen = st["message"]
    print("still running after the timeout", file=sys.stderr)
    return 1


def cmd_status(args):
    """Whether the GUI is running here, and what it's doing."""
    try:
        st = _call(args.port, "/api/update/status", timeout=5)
        q = _call(args.port, "/api/queue", timeout=5)
    except OSError:
        print(f"faceloop is not running (nothing answers on port {args.port})")
        return 3
    jobs = q.get("jobs", [])
    print(f"faceloop is running on port {args.port} (device {q.get('device')})")
    if st.get("state") not in (None, "idle"):
        print(f"  {st['state']}: {(st.get('message') or '').splitlines()[0] if st.get('message') else ''}")
    if st.get("unpushed"):
        print(f"  {st['unpushed']} commit(s) here not on GitHub yet (git push)")
    for j in jobs:
        if j.get("status") in ("running", "queued", "stopped"):
            name = j.get("name") or j.get("slug") or j.get("id")
            p = j.get("progress") or {}
            extra = (f"{p['fraction'] * 100:.0f}%, cycle {p.get('cycle')} of {j.get('iterations')}"
                     + (f", about {p['eta']} left" if p.get("eta") else "")) if p else (j.get("message") or "")
            print(f"  {j['status']:8s} {name}  {extra}".rstrip())
    if not any(j.get("status") in ("running", "queued", "stopped") for j in jobs):
        print("  nothing queued")
    return 0


def cmd_update(args):
    """Ask the GUI running on this Mac to update from GitHub and restart (same
    as its Update + restart button); handy over ssh. Prints its progress."""
    import json
    import time
    import urllib.error
    import urllib.request
    base = f"http://127.0.0.1:{args.port}"

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    try:
        boot = call("/api/update/status")["boot"]
        st = call("/api/update", {"pull": not args.no_pull})
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print("the faceloop running there is too old for this; restart it once by hand", file=sys.stderr)
        else:
            print(json.loads(e.read() or b"{}").get("error", e), file=sys.stderr)
        return 1
    except OSError:
        print(f"no faceloop GUI is answering on port {args.port}", file=sys.stderr)
        return 1
    seen, down, t0 = "", False, time.time()
    while time.time() - t0 < args.timeout:
        if st.get("message") and st["message"] != seen:
            print(st["message"])
            seen = st["message"]
        if st.get("state") == "failed":
            return 1
        if st.get("boot") and st["boot"] != boot:
            print("faceloop is back up")
            return 0
        time.sleep(1)
        try:
            st = call("/api/update/status")
        except OSError:
            if not down:
                print("restarting...")
                down = True
            st = {}
    print("still waiting after the timeout; check the Log tab", file=sys.stderr)
    return 1


def _summary(report: Path) -> None:
    """Print the readable summary of a report, and keep it next to it (.md)."""
    from . import speedsummary
    from .models import default_weights_dir
    try:
        md, text = speedsummary.write(report, Path(default_weights_dir()) / "coreml" / "choices.json")
    except Exception as e:  # noqa: BLE001  (a summary is a convenience; the report is what counts)
        print(f"(no summary: {type(e).__name__}: {e})")
        return
    print("\n" + text + f"\nsummary: {md}")


def _configure(args) -> int:
    """speedtest --configure: every test that chooses an engine, one after the
    other, so every tool's choice is made (weights/coreml/choices.json):
    every model downloaded at the loop size, the image models over a
    megapixel in tiles, and every tool that isn't AI."""
    import json
    import signal
    import time

    from . import speedtest
    from .models import ModelManager
    from .sizes import Size
    signal.signal(signal.SIGINT, signal.SIG_DFL)   # Ctrl-C stops it, even inside Core ML
    mm = ModelManager()
    have = sorted(m for m in mm.catalog if mm.is_downloaded(m))
    image = [m for m in have if mm.catalog[m].family not in ("irn", "vsr")]
    sizes = ([Size(*map(int, z.lower().split("x"))) for z in args.sizes.split(",")] if args.sizes
             else [Size(1080, 1440), Size(1616, 2160)])
    t0 = time.time()
    print(f"configuring: 1/3 {len(have)} models, GPU against the Neural Engine up to a megapixel; "
          f"2/3 {len(image)} image models over a megapixel, in {args.tile}px tiles; 3/3 every tool that isn't AI. "
          f"Each model or tool met for the first time is prepared for the Neural Engine (up to {args.limit:.0f} s "
          "each), so the first time this can take an hour or more; Ctrl-C stops it, and what's done is kept.",
          flush=True)
    out = Path(args.out) if args.out else speedtest.default_path().with_name(
        speedtest.default_path().name.replace("speedtest-", "configure-"))
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = {int(p) for p in str(args.parts).split(",") if p.strip()}
    rep = {}
    if 1 in parts:
        print("\n== 1/3 models up to a megapixel", flush=True)
        rep["engines"] = speedtest.engines(mm, have, limit=args.limit)
        out.write_text(json.dumps(rep, indent=1))   # kept after each part, in case a later one stops
    if 2 in parts:
        print("\n== 2/3 image models over a megapixel, in tiles", flush=True)
        rep["tiles"] = speedtest.tiles(mm, image, sizes, tile=args.tile, frames=2, limit=args.limit, whole=False)
        out.write_text(json.dumps(rep, indent=1))
    if 3 in parts:
        print("\n== 3/3 every tool that isn't AI", flush=True)
        rep["neural"] = speedtest.neural(None, limit=args.limit)
        out.write_text(json.dumps(rep, indent=1))
    choices = mm.weights_dir / "coreml" / "choices.json"
    made = len(json.loads(choices.read_text())) if choices.exists() else 0
    print(f"\ndone in {(time.time() - t0) / 60:.0f} min; " + (f"{made} choices in {choices}, passes follow them"
                                                               if made else "no choices made")
          + f"; report: {out}")
    _summary(out)
    return 0


def cmd_speedtest(args):
    import json
    from . import speedtest
    from .engine import pick_device
    from .models import ModelManager
    from .throttle import cap_gpu_memory
    if pick_device(None).type == "mps":
        cap_gpu_memory(4.0)
    if args.summary:
        from . import speedsummary
        path = speedtest.default_path().parent if args.summary == "latest" else Path(args.summary)
        path = speedsummary.latest(path) if path.is_dir() else path
        if path is None or not path.exists():
            print("no report to summarise (state/configure-*, engines-*, tiles-* or neural-*.json)")
            return 1
        _summary(path)
        return 0
    if args.configure:
        return _configure(args)
    if args.neural:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        rows = speedtest.neural(set(args.only.split(",")) if args.only else None, limit=args.limit)
        out = Path(args.out) if args.out else speedtest.default_path().with_name(
            speedtest.default_path().name.replace("speedtest-", "neural-"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=1))
        print(f"\nreport: {out}")
        _summary(out)
        return 0
    if args.tiles:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_DFL)   # Ctrl-C stops it even inside Core ML or the GPU
        sizes = None
        if args.sizes:
            from .sizes import Size
            sizes = [Size(*map(int, z.lower().split("x"))) for z in args.sizes.split(",")]
        rows = speedtest.tiles(ModelManager(), args.models.split(",") if args.models else None, sizes,
                               tile=args.tile, frames=min(args.frames, 4), limit=args.limit,
                               whole=not args.no_whole)
        out = Path(args.out) if args.out else speedtest.default_path().with_name(
            speedtest.default_path().name.replace("speedtest-", "tiles-"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=1))
        print(f"\nreport: {out}")
        _summary(out)
        return 0
    if args.engines:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        mm = ModelManager()
        mids = args.models.split(",") if args.models else None
        if args.all:   # every model downloaded: which ones reach the Neural Engine, and why not
            mids = sorted(m for m, i in mm.catalog.items() if mm.is_downloaded(m))
        rows = speedtest.engines(mm, mids, limit=args.limit)
        out = Path(args.out) if args.out else speedtest.default_path().with_name(
            speedtest.default_path().name.replace("speedtest-", "engines-"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=1))
        print(f"\nreport: {out}")
        _summary(out)
        return 0
    only = set(args.only.split(",")) if args.only else None
    devices = args.devices.split(",") if args.devices else ([args.device] if args.device else None)
    rep = speedtest.run(devices, frames=args.frames, only=only, models=ModelManager(), budget=args.budget,
                        compile_too=args.compile)
    out = Path(args.out) if args.out else speedtest.default_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    lines = speedtest.compare(rep)
    if lines:
        print("\nfaster device per case:")
        print("\n".join("  " + x for x in lines))
    print(f"\nreport: {out}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="faceloop")
    p.add_argument("--device", default=None, help="mps / cpu (default: best available)")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("models")
    m.add_argument("action", choices=["list", "fetch"])
    m.add_argument("ids", nargs="*")
    m.add_argument("--all", action="store_true")
    sub.add_parser("selftest")
    b = sub.add_parser("bench")
    b.add_argument("recipe")
    b.add_argument("--source", required=True)
    b.add_argument("--frames", type=int, default=None, help="frames to time (default: one full batch)")
    b.add_argument("--cycles", type=int, default=None)
    b.add_argument("--precision", choices=["fp32", "fp16"], default=None,
                   help="override the recipe's model precision, to compare")
    r = sub.add_parser("run")
    r.add_argument("recipe")
    r.add_argument("--source", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--batch", type=int, default=None)
    r.add_argument("--limit", type=int, default=None, help="only the first N frames (for trying things)")
    r.add_argument("--step-sheets", action="store_true", help="also make step-by-step contact sheets at each save")
    r.add_argument("--sheet-frames", type=int, default=3, choices=range(2, 6), metavar="2..5",
                   help="sample frames on the progression sheet (default 3)")
    g = sub.add_parser("gui")
    g.add_argument("--port", type=int, default=8765)
    g.add_argument("--no-browser", action="store_true")
    g.add_argument("--lan", action="store_true", help="also serve other devices on the local network (with an access key)")
    g.add_argument("--new-key", action="store_true", help="with --lan: make a new access key (old links stop working)")
    g.add_argument("--tab", default="", choices=["", "build", "queue", "results", "models", "mattes", "log"],
                   help="the tab the browser opens on")
    cv = sub.add_parser("convert", help="a folder of frames to side-by-side JPEGs (colour | alpha), JPEGs or smaller WebP")
    cv.add_argument("folder", help="frames to convert; folders under it too, mirrored")
    cv.add_argument("--to", choices=("sbs", "jpg", "webp"), default="sbs",
                    help="sbs: JPEG twice as wide, colour left, alpha right (default); jpg: alpha dropped; webp: alpha kept exact")
    cv.add_argument("-q", "--quality", type=int, default=None, help="1-100 (default 90 for JPEG, 85 for WebP)")
    cv.add_argument("--size", default="100", help="%% of the width and height (e.g. 50, up to 400), or a width "
                    "(w1280) or height (h720) in pixels, the other side following (default 100: as they are)")
    cv.add_argument("--scaler", choices=("best", "fit", "area"), default="best",
                    help="best: Lanczos without halos, in linear light when shrinking (default); fit: the sharpest "
                         "faithful shrink; area: a plain average, softest")
    cv.add_argument("-o", "--out", default=None, help="output folder (default: next to it, folder_sbs, folder_webp85 …)")
    cv.add_argument("-w", "--workers", type=int, default=None, help="threads (default: every core)")
    cv.add_argument("--overwrite", action="store_true", help="convert again what's converted already")
    cv.add_argument("--full-colour", action="store_true",
                    help="JPEG colour at full resolution (4:4:4): no tint on the matte next to the seam, sharper red "
                         "edges; files about half as big again")
    mt = sub.add_parser("mattes", help="the GUI on its Mattes tab (opens just the tab if it's running already)")
    mt.add_argument("--port", type=int, default=8765)
    u = sub.add_parser("update", help="tell the running GUI to update from GitHub and restart (e.g. over ssh)")
    u.add_argument("--port", type=int, default=8765)
    u.add_argument("--no-pull", action="store_true", help="just restart")
    u.add_argument("--timeout", type=float, default=3600, help="seconds to wait (a running pass finishes its step first)")
    s_ = sub.add_parser("stop", help="tell the running GUI to quit cleanly (a running pass stops at a resume point)")
    s_.add_argument("--port", type=int, default=8765)
    s_.add_argument("--timeout", type=float, default=3600, help="seconds to wait (a running pass finishes its step first)")
    st_ = sub.add_parser("status", help="whether the GUI is running here, and what it's doing")
    st_.add_argument("--port", type=int, default=8765)
    t = sub.add_parser("speedtest", help="time every scaler on each device; writes a JSON report to state/")
    t.add_argument("--only", default=None, help="comma list of kinds: resize,xbr,edi,chroma,video,model,irn,vsr")
    t.add_argument("--devices", default=None, help="comma list, e.g. mps,cpu (default: both)")
    t.add_argument("--frames", type=int, default=8)
    t.add_argument("--budget", type=float, default=3.0, help="seconds of repeats per case")
    t.add_argument("--out", default=None)
    t.add_argument("--compile", action="store_true", help="also time the edge methods fused with torch.compile")
    t.add_argument("--engines", action="store_true",
                   help="only GPU against Neural Engine, in half precision, for a model of each kind")
    t.add_argument("--models", default=None, help="with --engines or --tiles: comma list of model ids instead")
    t.add_argument("--all", action="store_true", help="with --engines: every model you've downloaded")
    t.add_argument("--tiles", action="store_true",
                   help="only: GPU against the Neural Engine (whole frames and tiles) for a few models at small and big sizes")
    t.add_argument("--sizes", default=None, help="with --tiles: comma list of frame sizes (default 162x216,405x540,810x1080,1080x1440,1616x2160)")
    t.add_argument("--tile", type=int, default=512, help="with --tiles: tile size in pixels (default 512)")
    t.add_argument("--summary", nargs="?", const="latest", default=None,
                   help="only: a readable summary of a report (the newest in state/ if none is given), "
                        "with what passes now use")
    t.add_argument("--configure", action="store_true",
                   help="every test that chooses an engine, one after the other (--engines --all, --tiles for "
                        "every image model over a megapixel, --neural), so passes follow their choices")
    t.add_argument("--parts", default="1,2,3",
                   help="with --configure: which of its three parts to run (1 models, 2 tiles, 3 tools; default 1,2,3)")
    t.add_argument("--neural", action="store_true",
                   help="only: every tool that isn't AI converted for the Neural Engine, timed against how it runs now (--only to pick kinds)")
    t.add_argument("--no-whole", action="store_true",
                   help="with --tiles: skip the Neural Engine on whole frames (one conversion per size)")
    t.add_argument("--limit", type=float, default=300, help="with --engines / --tiles / --neural: seconds Core ML may take preparing a network (default 300)")
    args = p.parse_args(argv)
    return {"models": cmd_models, "selftest": cmd_selftest, "bench": cmd_bench, "run": cmd_run, "gui": cmd_gui, "mattes": cmd_mattes,
            "update": cmd_update, "speedtest": cmd_speedtest, "stop": cmd_stop, "status": cmd_status, "convert": cmd_convert}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

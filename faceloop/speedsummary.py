"""A readable summary of a speed test's report (speedtest --configure,
--engines, --tiles, --neural), and of the choices passes now follow
(weights/coreml/choices.json). Written next to the report as .md and printed
after each run; `speedtest --summary [report.json]` makes one for any
report, older ones included."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

WAY = {"gpu": "GPU", "ne": "Neural Engine", "ne-w8": "Neural Engine, 8-bit weights",
       "ne-w8a8": "Neural Engine, 8-bit", "tiles": "Neural Engine tiles",
       "tiles-w8": "Neural Engine tiles, 8-bit weights", "tiles-w8a8": "Neural Engine tiles, 8-bit"}


def _kind(rows) -> str:
    if isinstance(rows, dict):
        return "configure"
    first = next((r for r in rows if isinstance(r, dict)), {})
    if "label" in first:
        return "neural"
    if "gpu_ms" in first or "fastest" in first:
        return "tiles"
    if "note" in first:
        return "engines"
    return "other"


def _x(a, b) -> str:
    """How many times faster b is than a, as text."""
    try:
        return f"{a / b:.1f}x" if a and b else "?"
    except (TypeError, ZeroDivisionError):
        return "?"


def _choices_section(choices: dict) -> list[str]:
    if not choices:
        return []
    models, tools = defaultdict(dict), defaultdict(list)
    for key, v in sorted(choices.items()):
        parts = key.split("|")
        if parts[0] == "model" and len(parts) == 3:
            models[parts[1]][parts[2]] = v.get("choice")
        elif parts[0] == "step" and len(parts) == 4:
            tools[v.get("choice")].append(f"{parts[2] or parts[1]} ({parts[3]})")
    out = ["## What passes will use now", ""]
    if models:
        out.append("AI models (up to a megapixel / over it):")
        for m, c in sorted(models.items()):
            out.append(f"- {m}: {WAY.get(c.get('small'), '—') if 'small' in c else '—'} / "
                       f"{WAY.get(c.get('big'), '—') if 'big' in c else '—'}")
        out.append("")
    if tools:
        for c in ("ne", "gpu"):
            if tools.get(c):
                out.append(f"Tools on the {'Neural Engine' if c == 'ne' else 'GPU'} ({len(tools[c])}): "
                           + ", ".join(tools[c]))
        out.append("")
    return out


def _engines_section(rows) -> list[str]:
    out = ["## AI models at the loop size", ""]
    timed = [r for r in rows if r.get("ways")]
    for r in sorted(timed, key=lambda r: -_gain(r)):
        gpu = next((w["ms"] for w in r["ways"] if w["way"] == "gpu"), None)
        best = next((w for w in r["ways"] if w["way"] == r["choice"]), None)
        line = f"- **{r['model']}**: {WAY.get(r['choice'], r['choice'])}"
        if best and r["choice"] != "gpu":
            line += f", {_x(gpu, best['ms'])} the GPU ({best['ms']} against {gpu} ms a frame, {best['diff']}/255 apart)"
        others = [f"{WAY.get(w['way'], w['way'])} {w['ms']} ms" + ("" if w.get("within", True) else " (too far off)")
                  if w.get("ms") is not None else f"{WAY.get(w['way'], w['way'])}: couldn't"
                  for w in r["ways"] if w["way"] not in ("gpu", r["choice"])]
        if others:
            line += "; also " + ", ".join(others)
        out.append(line)
    rest = [r for r in rows if not r.get("ways")]
    if rest:
        if timed:
            out += ["", "Others (from the notes):"]
        out += [f"- {r['note']}" for r in rest]
    return out + [""]


def _gain(r) -> float:
    ways = {w["way"]: w.get("ms") for w in r.get("ways", [])}
    try:
        return ways["gpu"] / ways[r["choice"]]
    except (KeyError, TypeError, ZeroDivisionError):
        return 0.0


def _tiles_section(rows) -> list[str]:
    out = ["## AI models by frame size", ""]
    by = defaultdict(list)
    for r in rows:
        if "size" in r:
            by[r["model"]].append(r)
    for m, rs in by.items():
        bits = []
        for r in rs:
            ways = {"whole": r.get("whole_ms"), "tiles": r.get("tiles_ms"), "tiles 8-bit weights": r.get("tiles_w8_ms"),
                    "tiles 8-bit": r.get("tiles_w8a8_ms")}
            ways = {k: v for k, v in ways.items() if v is not None}
            best = min(ways, key=ways.get) if ways else None
            txt = f"{r['size']}: GPU {r.get('gpu_ms')} ms"
            if best:
                txt += f", best Neural Engine way {best} {ways[best]} ms ({_x(r.get('gpu_ms'), ways[best])})"
            bits.append(txt)
        out.append(f"- **{m}**: " + "; ".join(bits))
    return out + [""]


def _neural_section(rows) -> list[str]:
    moved, slower, off, nope, notpt = [], [], [], [], []
    for r in rows:
        res = r.get("result", "")
        if res.startswith("not PyTorch"):
            notpt.append(r["label"])
        elif res.startswith("doesn't convert"):
            why = res.split(":", 1)[1].strip()
            why = "Core ML took too long" if "took over" in why else "Core ML couldn't" if "failed" in why \
                else "it depends on the picture" if "data-dependent" in why or "fixed network" in why else why[:60]
            nope.append(f"{r['label']} ({why})")
        elif "too far off" in res:
            off.append(f"{r['label']} ({r.get('values_off')}% of values off, up to {r.get('max_off')} levels)")
        elif "as fast or faster" in res or "Neural Engine faster" in res:
            moved.append(r)
        else:
            slower.append(f"{r['label']} ({_x(r.get('ne_ms'), r.get('now_ms'))} slower)")
    out = ["## Tools that aren't AI", ""]
    if moved:
        out.append(f"On the Neural Engine ({len(moved)}):")
        for r in sorted(moved, key=lambda r: -(r.get("now_ms") or 0) / (r.get("ne_ms") or 1)):
            mx = r.get("max_off")
            apart = "identical" if not mx else f"{r.get('values_off')}% of values up to {mx} level{'' if mx == 1 else 's'} apart"
            out.append(f"- {r['label']}: {_x(r.get('now_ms'), r.get('ne_ms'))} faster, {apart}")
        total = sum((r.get("now_ms") or 0) - (r.get("ne_ms") or 0) for r in moved)
        out.append(f"- together: {total:.2f} ms a frame off the GPU if a recipe used each once")
        out.append("")
    for title, items in (("Stay on the GPU, faster there", slower), ("Stay on the GPU, values too far off", off),
                         ("Don't convert", nope), ("Not PyTorch (codecs, C filters, ffmpeg)", notpt)):
        if items:
            out.append(f"{title} ({len(items)}): " + ", ".join(items))
            out.append("")
    return out


def summarize(report, choices: dict | None = None, name: str = "") -> str:
    kind = _kind(report)
    out = [f"# Speed test summary{': ' + name if name else ''}", ""]
    out += _choices_section(choices or {})
    parts = report if kind == "configure" else {kind: report}
    if parts.get("engines"):
        out += _engines_section(parts["engines"])
    if parts.get("tiles"):
        out += _tiles_section(parts["tiles"])
    if parts.get("neural"):
        out += _neural_section(parts["neural"])
    if kind != "other":
        out += outliers_section(outliers(report))
    if kind == "other":
        out.append("(not a report this can summarise)")
    return "\n".join(out).rstrip() + "\n"


def write(report_path: Path, choices_path: Path | None = None) -> tuple[Path, str]:
    """The summary of a report file, written next to it as .md."""
    report_path = Path(report_path)
    rep = json.loads(report_path.read_text())
    choices = {}
    if choices_path and Path(choices_path).exists():
        try:
            choices = json.loads(Path(choices_path).read_text())
        except Exception:  # noqa: BLE001
            choices = {}
    text = summarize(rep, choices, report_path.name)
    out = report_path.with_suffix(".md")
    out.write_text(text)
    if choices_path:   # the flagged ones, for the GUI, next to the choices
        try:
            save_outliers(Path(choices_path).with_name("outliers.json"), outliers(rep), report_path.name)
        except Exception:  # noqa: BLE001
            pass
    return out, text


def latest(state: Path) -> Path | None:
    """The newest report the summary can read."""
    files = [p for pat in ("configure-*.json", "engines-*.json", "tiles-*.json", "neural-*.json")
             for p in Path(state).glob(pat)]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


# ------------------------------------------------ outliers / stupidly slow
SLOW_MODEL = 4.0      # a model this many times the fastest one of its scale (per output pixel)
BROKEN = 255.0        # a way this many levels apart is broken, not just off
SLOW_TOOL = 10.0      # a tool this many times the median tool at its size
COLLAPSE = 10.0       # a Neural Engine way this many times slower than half precision there
SLOW_PREPARE = 120.0  # seconds preparing a model or tool for the Neural Engine
PULL_MS = 300.0       # ms a frame on the fastest way: over it, pulled (see below)


def _median(xs):
    xs = sorted(x for x in xs if x)
    return xs[len(xs) // 2] if xs else None


def outliers(report) -> list[dict]:
    """[{key, what, why}]: the stupidly slow ones in a report. key (for the
    GUI's flag) is the choices.json key of the model or tool, or None."""
    parts = report if isinstance(report, dict) else {_kind(report): report}
    out = []
    eng_rows = [r for r in parts.get("engines") or [] if r.get("ways")]
    per_px = {}
    for r in eng_rows:
        ms = next((w["ms"] for w in r["ways"] if w["way"] == r["choice"]), None)
        w, h = map(int, r.get("size", "1x1").split("x"))
        if ms:
            sc = r.get("scale") or 1
            per_px[r["model"]] = (ms, ms / (w * h * sc ** 2), sc)
        ways = {w_["way"]: w_ for w_ in r["ways"]}
        half = (ways.get("ne") or {}).get("ms")
        for w_ in r["ways"]:
            if (w_.get("diff") or 0) > BROKEN:
                out.append({"key": None, "what": f"{r['model']}, {WAY.get(w_['way'], w_['way'])}",
                            "why": f"broken: {w_['diff']:.0f}/255 apart, nothing like the picture (not chosen)"})
            if half and w_.get("ms") and w_["way"] != "ne" and w_["way"] != "gpu" and w_["ms"] > half * COLLAPSE:
                out.append({"key": None, "what": f"{r['model']}, {WAY.get(w_['way'], w_['way'])}",
                            "why": f"{w_['ms']} ms a frame against {half} ms in half precision: Core ML runs part of "
                                   "it off the Neural Engine (not chosen)"})
            if (w_.get("prepare_s") or 0) > SLOW_PREPARE:
                out.append({"key": None, "what": f"{r['model']}, {WAY.get(w_['way'], w_['way'])}",
                            "why": f"took {w_['prepare_s']:.0f} s to prepare for the Neural Engine (once; kept)"})
            if w_.get("ms") is None and "took over" in (w_.get("error") or ""):
                out.append({"key": None, "what": f"{r['model']}, {WAY.get(w_['way'], w_['way'])}",
                            "why": "Core ML didn't finish preparing it in time"})
    by_scale = defaultdict(list)
    for m, (ms, px, sc) in per_px.items():
        by_scale[sc].append((px, ms, m))
    for m, (ms, px, sc) in per_px.items():
        best_px, best_ms, best = min(by_scale[sc])
        if best != m and px > best_px * SLOW_MODEL:
            out.append({"key": f"model|{m}|small", "what": m,
                        "why": f"{ms} ms a frame at the loop size, even on its fastest way: {px / best_px:.0f}x "
                               f"{best} ({best_ms} ms), the fastest x{sc} model, for the pixels it makes"})
    for m, (ms, px, sc) in per_px.items():
        if ms > PULL_MS:
            out.append({"key": f"model|{m}|small", "what": m,
                        "why": f"pulled: {ms:.0f} ms a frame at the loop size, over {PULL_MS:.0f} ms"})
    for r in parts.get("tiles") or []:
        if r.get("error"):
            out.append({"key": None, "what": r["model"], "why": f"the tiles test failed: {r['error']}"})
            continue
        if str(r.get("gpu", "")).startswith("couldn't"):
            out.append({"key": None, "what": f"{r['model']} at {r['size']}",
                        "why": f"the GPU {r['gpu']}; bigger sizes not tried"})
        if r.get("pulled"):
            ms = r["pulled_ms"]
            t = f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"
            how = r.get("why") or "timed twice"
            out.append({"key": f"model|{r['model']}|big", "what": f"{r['model']} at {r['size']}",
                        "why": f"pulled: {t} a frame ({how}), over {PULL_MS:.0f} ms; bigger sizes not tried"})
    tools = [r for r in parts.get("neural") or [] if r.get("now_ms")]
    by_size = defaultdict(list)
    for r in tools:
        by_size[r.get("size")].append(r["now_ms"])
    for r in tools:
        med = _median(by_size[r.get("size")])
        if med and r["now_ms"] > med * SLOW_TOOL:
            out.append({"key": r.get("key"), "what": r["label"],
                        "why": f"{r['now_ms']} ms a frame on the {r.get('now', 'GPU')}: {r['now_ms'] / med:.0f}x the "
                               f"median tool at {r.get('size')}"})
        if r.get("ne_ms") and r["ne_ms"] > r["now_ms"] * COLLAPSE:
            out.append({"key": None, "what": f"{r['label']} on the Neural Engine",
                        "why": f"{r['ne_ms']} ms against {r['now_ms']} ms now (not moved)"})
    for r in parts.get("neural") or []:
        if "took over" in r.get("result", ""):
            out.append({"key": None, "what": r["label"], "why": "Core ML didn't finish preparing it in time"})
    return out


def outliers_section(items) -> list[str]:
    head = ["## Outliers / stupidly slow", "",
            f"Pulled: over {PULL_MS:.0f} ms a frame on the fastest way (timed twice, or estimated far over); "
            "the Build page warns on a step that would run one at that size or bigger (it still runs). "
            "Slow next to others of their kind (times are a frame's; next to an AI step's tens to hundreds of "
            "ms, a few ms is still little). The Build page flags the models and tools listed here.", ""]
    if not items:
        return head[:2] + ["None.", ""]
    return head + [f"- **{o['what']}**: {o['why']}" for o in items] + [""]


def save_outliers(path: Path, items, source: str) -> None:
    """The flagged models and tools for the GUI (weights/coreml/outliers.json):
    each key from this report replaces what an older report said about it."""
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        data = {}
    for o in items:
        if o.get("key"):
            data[o["key"]] = {"why": o["why"], "what": o["what"], "from": source}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


def flag(path: Path, key: str) -> str | None:
    """Why a model or tool is flagged as stupidly slow, or None."""
    try:
        got = json.loads(Path(path).read_text()).get(key)
    except Exception:  # noqa: BLE001
        return None
    return got.get("why") if got else None


# ------------------------------------------------ pulled: over 300 ms a frame
# A model or tool that takes longer than this a frame on its fastest way,
# timed twice so it isn't a one-off, is pulled at that size and bigger: the
# speed tests say so and don't try bigger sizes, and the Build page warns on
# a step that would run it there (engine.placement); it still runs. Sizes not
# timed are estimated from the nearest timed one, time growing with the pixels.


def frame_times(report) -> dict:
    """{key: [[input pixels, ms, "WxH"], ...]} from a report: each model's
    fastest way that counts (as its test chose), each tool as it runs now."""
    parts = report if isinstance(report, dict) else {_kind(report): report}
    out = defaultdict(list)
    for r in parts.get("engines") or []:
        ms = next((w["ms"] for w in r.get("ways") or [] if w["way"] == r.get("choice")), None)
        if ms:
            out[f"model|{r['model']}"].append([_px(r["size"]), ms, r["size"]])
    for r in parts.get("tiles") or []:
        if r.get("best_ms") is not None:
            out[f"model|{r['model']}"].append([_px(r["size"]), r["best_ms"], r["size"]])
        elif r.get("pulled"):
            out[f"model|{r['model']}"].append([_px(r["size"]), r.get("pulled_ms") or PULL_MS * 1000, r["size"]])
    for r in parts.get("neural") or []:
        if r.get("key") and r.get("now_ms"):
            out[r["key"]].append([_px(r["size"]), r["now_ms"], r["size"]])
    return dict(out)


def _px(size: str) -> int:
    w, h = map(int, size.lower().split("x"))
    return w * h


def save_frame_times(path: Path, times: dict) -> None:
    """Merge into weights/coreml/frametimes.json: a newer time at the same
    size replaces the older one."""
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        data = {}
    for k, rows in times.items():
        keep = {r[0]: r for r in data.get(k, [])}
        keep.update({r[0]: r for r in rows})
        data[k] = sorted(keep.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def estimate_ms(rows, px: int) -> tuple[float, str, bool] | None:
    """(ms a frame at px input pixels, the size it's from, measured there)
    from the nearest timed size, time growing with the pixels."""
    import math
    if not rows:
        return None
    p0, ms, size = min(rows, key=lambda r: abs(math.log(max(1, px) / r[0])))
    return ms * px / p0, size, p0 == px


def too_slow(path: Path, key: str, w: int, h: int) -> str | None:
    """Why a model or tool is pulled at w x h input, or None."""
    try:
        data = json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001
        return None
    got = estimate_ms(data.get(key), w * h)
    if got is None or got[0] <= PULL_MS:
        return None
    ms, size, exact = got
    t = f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"
    how = "timed" if exact else f"estimated from {size}"
    return f"{t} a frame at {w}x{h} ({how}), over {PULL_MS:.0f} ms"

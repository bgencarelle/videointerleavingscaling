"""Contact sheets.

The progression sheet (contact/progress.webp, made for every pass): a few
sample frames spread through the sequence (rows, SHEET_FRAMES by default),
as the source and as each saved loop has them (columns, at most PROG_COLS
saves: evenly spaced, the first and the latest always in). Thumbnails of
those frames are kept under <pass>/.contact/saves/ as each save is written,
and the sheet is drawn again at every save.

Step sheets (optional: run_pass(step_sheets=True)): what each step of a
cycle does, on the same frames.

Every saved loop (c25, c50, ...) gets its own set of sheets: for each cycle
of the pattern, its last run up to that save (for c25 with pattern A, B:
A from cycle 25, B from cycle 24). For those runs the cycle's input and
the result of every step are kept for a few fixed random frames (the same
frames for every pass of a source), stored as small PNGs under
<pass>/.contact/r<run>_<cycle>/ while batches run, and composed into
<pass>/contact/c<save>_<cycle>.png at each save. Old passes have
<pass>/contact_<cycle>.png instead (last runs only). A sheet has one
column per step and two rows per frame:
the whole frame, and a zoom on its most detailed spot (the same part of
the picture in every column).

Whole frames are shrunk to the row height, which hides most of what a step
does to the pixels. The zoom shows real pixels: a ZOOM-pixel square of the
biggest step's frame at 1:1 (or, when every step is small, enlarged a whole
number of times), and the same spot of every smaller step enlarged to match
with nearest, so its pixels show as blocks. The spot is where the frame has
most edges (eyes, hair, texture), not its middle, which is often flat.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROW_H = 240
PAD = 6
LABEL_H = 90
TITLE_H = 40
ZOOM = 320        # the zoom row: a square this many pixels of the biggest step's frame (1:1)
NAME_W = 150
BG = (24, 24, 24)
FG = (230, 230, 230)
DIM = (150, 150, 150)
SHEET_Q = 90      # the progression sheet is WebP at this quality
STEP_Q = 80       # the step sheets (big, mostly for a look at what each step does) at this
SHEET_FRAMES = 3  # progression sheet: sample frames (rows), 2..5
PROG_COLS = 40    # ... and at most this many saves (columns)
PROG_H = 180      # ... each this tall
KEEP_H = 360      # the thumbnails kept for it: at most this tall


def save_sheet(sheet: Image.Image, path: Path, quality: int = SHEET_Q) -> Path:
    """Write a sheet as WebP, all at once (a reader never sees half of one)."""
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    if sheet.width > 16383 or sheet.height > 16383:   # WebP's limit
        k = 16383 / max(sheet.width, sheet.height)
        sheet = sheet.resize((max(1, int(sheet.width * k)), max(1, int(sheet.height * k))), Image.LANCZOS)
    sheet.save(tmp, "WEBP", quality=quality, method=4)
    tmp.replace(path)
    return path


def sample_indices(n_frames: int, k: int = SHEET_FRAMES) -> list[int]:
    """k frames spread evenly through the sequence (the middle of each k-th)."""
    k = max(1, min(int(k), n_frames))
    return sorted({min(n_frames - 1, int((i + 0.5) * n_frames / k)) for i in range(k)})


def pick_columns(saves: list[int], cap: int = PROG_COLS) -> list[int]:
    """At most cap of the saves, evenly spaced, the first and the last always in."""
    saves = sorted(saves)
    if len(saves) <= cap:
        return saves
    return sorted({saves[round(i * (len(saves) - 1) / (cap - 1))] for i in range(cap)})


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def step_label(s: dict) -> str:
    w = s.get("width")
    ws = {"source": "source", "loop": "loop", None: ""}.get(w, str(w))
    op = s.get("op")
    if op == "resize":
        extra = []
        if s.get("antialias") is False:
            extra.append("no-AA")
        if s.get("fixed_point"):
            extra.append("fixed")
        if s["method"] == "dpid":
            extra.append(f"λ{s.get('lambda', 1.0):g}")
        if s["method"] == "drop":
            if s.get("keep") == "last":
                extra.append("last")
            if s.get("band", 1) != 1:
                extra.append(f"bands of {s['band']}")
            if s.get("drop_lines", "both") != "both":
                extra.append(f"{s['drop_lines']} only")
        if s["method"] == "gaps":
            extra.append(("" if s.get("width") is not None else f"every {s.get('cell', 3)}px, ") + f"{s.get('gap', 1)}px" + ({"grid": "", "rows": " rows", "columns": " columns"}[s.get("gap_lines", "grid")])
                         + (" picture colour" if s.get("gap_level") == "picture" else f" level {s['gap_level']}" if s.get("gap_level") else "")
                         + ("" if not s.get("transparent") else ", see-through" if s["transparent"] in (True, 100)
                            else f", {s['transparent']}% see-through")
                         + (", gap first" if s.get("gap_at") == "start" else ""))
        if s["method"] == "gaussian":
            extra.append(f"σ{s.get('sigma', 0.5):g}")
        if s.get("blur", 1.0) != 1.0:
            extra.append(("sharper" if s["blur"] < 1 else "softer") + f" x{s['blur']:g}")
        if s.get("gradual"):
            g = s["gradual"]
            extra.append("~" + {"px": f"{g['amount']:g}px", "pct": f"{g['amount']:g}%", "steps": f"{g['amount']:g}x"}[g["by"]]
                         + ("" if g.get("round", True) else " float"))
        return f"{s['method']}{' ' + ' '.join(extra) if extra else ''}->{ws}"
    if op == "model":
        return f"{s['model']}->{ws or 'native'}"
    if op == "xbr":
        return f"xBR x{s['scale']}->{ws or 'native'}"
    if op == "edi":
        return f"{s['method']} x{s['scale']}->{ws or 'native'}"
    if op == "slice":
        from .recipe import slice_text
        return slice_text(s)
    if op == "preset":
        from .recipe import preset_recipe
        sub = preset_recipe(s)
        return f"preset {s.get('name') or sub.name or '?'} x{s['cycles']}" + (" once" if s.get("once") else "")
    if op == "gaps":
        from .recipe import gaps_text
        return gaps_text(s) + (f"->{ws}" if ws else "")
    if op == "chroma":
        return f"chroma {s.get('mode', '420')}"
    if op == "colour":
        from .recolour import describe
        return describe(s)
    if op == "rotate":
        return f"turn {s['angle']}°"
    if op == "mirror":
        return "mirror " + ("left-right" if s.get("axis", "x") == "x" else "top-bottom")   # the sheet font has no arrows
    if op == "compress":
        from .compress import describe
        return describe(s)
    if op == "enhance":
        from .enhance import describe as enhance_describe
        return enhance_describe(s)
    if op == "vsr":
        mem = s.get("memory", 1)
        return f"{s.get('model', 'basicvsr-reds4')} x4{' mem ' + str(mem) if mem != 1 else ''}->{ws or 'native'}"
    if op == "video":
        if s.get("mode") == "fields":
            return f"fields {s.get('field', 'alternate')} {s.get('rebuild', 'linear')}"
        return f"squash {s.get('axis', 'x')} x{s.get('factor')}"
    if op == "irn":
        v = {"plus": "IRN+", "finetune": "IRN-ft"}.get(s.get("variant", "standard"), "IRN")
        return f"{v} {'shrink' if s['direction'] == 'down' else 'enlarge'} x{s['scale']}->{ws or 'native'}"
    return op or "?"


def sheet_label(s: dict) -> str:
    """A step's column heading: what it does; the size is on each picture."""
    return step_label(s).split("->")[0].strip()


def _wrap(text: str, width: int, font, draw, lines_max: int = 2) -> list[str]:
    """Up to `lines_max` lines that fit `width` pixels; the last is cut with ... ."""
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    if len(lines) > lines_max:
        lines = lines[:lines_max - 1] + [" ".join(lines[lines_max - 1:])]
    if draw.textlength(lines[-1], font=font) > width:
        while lines[-1] and draw.textlength(lines[-1] + "...", font=font) > width:
            lines[-1] = lines[-1][:-1]
        lines[-1] += "..."
    return lines


def sheet_runs(recipe) -> dict[int, dict[str, int]]:
    """{save point: {cycle name: the run (cycle number) its sheet shows}}:
    each cycle's last run up to that save."""
    out, last = {}, {}
    saves = set(recipe.save_points())
    for i in range(1, recipe.iterations + 1):
        last[recipe.cycle_at(i)] = i
        if i in saves:
            out[i] = dict(last)
    return out


def capture_runs(recipe) -> set[int]:
    """The cycle runs whose steps are captured for sheets."""
    return {r for per in sheet_runs(recipe).values() for r in per.values()}


CHECK = 8   # see-through parts on the sheets: a checkerboard of this many pixels


def on_checks(im: Image.Image) -> Image.Image:
    """RGB: a frame with alpha over a grey checkerboard, so its see-through
    parts show as such; one without, as it is."""
    if im.mode not in ("RGBA", "LA", "PA") and "transparency" not in im.info:
        return im.convert("RGB")
    im = im.convert("RGBA")
    y, x = np.mgrid[:im.height, :im.width]
    board = np.where(((y // CHECK + x // CHECK) % 2)[..., None] == 0, 104, 152).astype(np.uint8).repeat(3, -1)
    bg = Image.fromarray(board, "RGB")
    bg.paste(im, mask=im.getchannel("A"))
    return bg


class ContactRecorder:
    """Pass to run_pass(on_contact=...). Keeps captures on disk across batches."""
    per_run = True   # run_pass passes run=<cycle number> with each capture

    def __init__(self, folder: Path, recipe, step_sheets: bool = True, sources: dict | None = None):
        self.folder = Path(folder)
        self.recipe = recipe
        self.dir = self.folder / ".contact"
        self.step_sheets = step_sheets
        self.sources = dict(sources or {})   # progression sheet: {frame stem: its source file}
        self.cycles = recipe.cycles  # the cycles as run (may start with the lead-in)
        self.auto: set = set()
        self.n_lead = 0
        self._io = None        # captures are written in the background, so the GPU doesn't wait for them
        self._pending: list = []
        self._lock = threading.Lock()

    def __call__(self, cycle: str, step_i: int, names: list[str], imgs: np.ndarray, run: int = 0):
        def write(names=list(names), imgs=imgs, d=self.dir / f"r{run:04d}_{cycle}", k=step_i + 1):
            d.mkdir(parents=True, exist_ok=True)
            for name, img in zip(names, imgs):
                Image.fromarray(img).save(d / f"{name}__{k:02d}.png", compress_level=1)
        self._submit(write)

    def _submit(self, fn) -> None:
        if self._io is None:
            from concurrent.futures import ThreadPoolExecutor
            self._io = ThreadPoolExecutor(max_workers=2)
        with self._lock:   # (finished ones dropped, unless they failed: flush raises that)
            self._pending = [f for f in self._pending if not f.done() or f.exception()] + [self._io.submit(fn)]

    def keep_saved(self, save: int, stem: str, img: np.ndarray) -> None:
        """Keep a thumbnail of a sample frame as saved loop `save` has it."""
        def write(img=img, d=self.dir / "saves" / stem):
            d.mkdir(parents=True, exist_ok=True)
            _thumb(Image.fromarray(img)).save(d / f"{save:04d}.png", compress_level=1)
        self._submit(write)

    def _keep_sources(self) -> None:
        for stem, src in self.sources.items():
            d = self.dir / "saves" / stem
            if not (d / "source.png").exists():
                d.mkdir(parents=True, exist_ok=True)
                with Image.open(src) as im:
                    _thumb(im.convert("RGBA" if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
                                      else "RGB")).save(d / "source.png", compress_level=1)

    def build_progress(self, upto: int | None = None) -> Path | None:
        """The progression sheet, with the saves kept so far (up to `upto`)."""
        self.flush()
        try:
            self._keep_sources()
        except OSError:
            pass   # (a source moved away: the sheet goes without that column)
        sheet = build_progress_sheet(self.dir / "saves", upto,
                                     f"{self.folder.name}  ·  sample frames, from the source through each saved loop")
        return None if sheet is None else save_sheet(sheet, self.folder / "contact" / "progress.webp")

    def flush(self) -> None:
        """Wait for the captures written so far (raising what went wrong)."""
        with self._lock:
            pending, self._pending = self._pending, []
        for f in pending:
            f.result()

    def close(self) -> None:
        if self._io is not None:
            self._io.shutdown(wait=True)
            self._io = None

    def labels(self, cycle: str) -> list[str]:
        steps = self.cycles[cycle]
        labels = [sheet_label(s) for s in steps]
        if cycle in self.auto:
            labels = ["(lead-in) " + lab for lab in labels[:self.n_lead]] + labels[self.n_lead:]
        from .engine import revert_label
        back = revert_label(steps)
        return ["cycle start"] + labels + ([back] if back else [])

    def build(self, save: int, progress: bool = True) -> list[Path]:
        """The progression sheet, and the step sheets of saved loop `save`
        (one per cycle of the pattern) when they're made."""
        self.flush()
        out = []
        p = self.build_progress(save) if progress else None
        if p is not None:
            out.append(p)
        if not self.step_sheets:
            return out
        for cyc, run in sorted(sheet_runs(self.recipe).get(save, {}).items()):
            cdir = self.dir / f"r{run:04d}_{cyc}"
            if not cdir.is_dir():
                continue
            title = (f"saved loop c{save}  ·  cycle {cyc}, as it ran in cycle {run}"
                     + ("" if run == save else f" (its last run before c{save})"))
            sheet = build_sheet(cdir, self.labels(cyc) if cyc in self.recipe.cycles else None, title)
            if sheet is not None:
                out.append(save_sheet(sheet, self.folder / "contact" / f"c{save:04d}_{cyc}.webp", STEP_Q))
                old = self.folder / "contact" / f"c{save:04d}_{cyc}.png"   # (made by an older version)
                if old.exists():
                    old.unlink()
        return out


def _thumb(im: Image.Image) -> Image.Image:
    if im.height > KEEP_H:
        im = im.resize((max(1, round(im.width * KEEP_H / im.height)), KEEP_H), Image.LANCZOS)
    return im


def build_progress_sheet(sdir: Path, upto: int | None = None, title: str = "") -> Image.Image | None:
    """Rows: the sample frames kept under sdir/<frame>/; columns: the source,
    then the saved loops (at most PROG_COLS of them)."""
    if not sdir.is_dir():
        return None
    rows = {}
    for d in sorted(p for p in sdir.iterdir() if p.is_dir()):
        got = {}
        for f in d.glob("*.png"):
            if f.stem == "source":
                got[0] = f
            elif f.stem.isdigit() and (upto is None or int(f.stem) <= upto):
                got[int(f.stem)] = f
        if any(k > 0 for k in got):
            rows[d.name] = got
    if not rows:
        return None
    saves = pick_columns(sorted({k for g in rows.values() for k in g if k > 0}))
    cols = ([0] if any(0 in g for g in rows.values()) else []) + saves
    ims = {n: {c: on_checks(Image.open(g[c])) for c in cols if c in g} for n, g in rows.items()}
    widths = {c: max(round(ims[n][c].width * PROG_H / ims[n][c].height) for n in ims if c in ims[n]) for c in cols}
    f_lab, f_small = _font(20), _font(17)
    top, lab_h, name_w = (TITLE_H if title else 0), 30, 130
    W = name_w + sum(widths[c] + PAD for c in cols) + PAD
    H = top + lab_h + len(ims) * (PROG_H + PAD) + PAD
    sheet = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((6, 6), title + ("" if len(saves) == len({k for g in rows.values() for k in g if k > 0})
                                   else f"  ({len(saves)} of the saves, evenly spaced)"), fill=FG, font=_font(24))
    x = name_w
    for c in cols:
        draw.text((x + 2, top + 4), "source" if c == 0 else f"c{c}", fill=FG, font=f_lab)
        x += widths[c] + PAD
    y = top + lab_h
    for n, per in ims.items():
        draw.text((6, y + 4), n[:12], fill=DIM, font=f_small)
        x = name_w
        for c in cols:
            im = per.get(c)
            if im is not None:
                w = round(im.width * PROG_H / im.height)
                sheet.paste(im.resize((w, PROG_H), Image.LANCZOS), (x, y))
            x += widths[c] + PAD
        y += PROG_H + PAD
    for per in ims.values():
        for im in per.values():
            im.close()
    return sheet


def busiest(im: Image.Image, size: int) -> tuple[int, int]:
    """Top-left of the size x size square of `im` with the most edges (sum
    of gradient magnitude, measured on the full-size frame so the finest
    detail counts)."""
    w, h = im.size
    if size >= w and size >= h:
        return 0, 0
    g = np.asarray(im.convert("L"), np.float32)
    e = np.zeros_like(g)
    e[:, 1:] += np.abs(np.diff(g, axis=1))
    e[1:, :] += np.abs(np.diff(g, axis=0))
    ii = np.pad(e.cumsum(0, dtype=np.float64).cumsum(1), ((1, 0), (1, 0)))
    sw, sh = min(size, w), min(size, h)
    tot = ii[sh:, sw:] - ii[:-sh, sw:] - ii[sh:, :-sw] + ii[:-sh, :-sw]
    y, x = np.unravel_index(int(np.argmax(tot)), tot.shape)
    return int(x), int(y)


class Zoom:
    """One frame's zoom: a spot given as a share of the picture, so every
    step shows the same part of it whatever its size."""

    def __init__(self, ims: list[Image.Image], size: int = ZOOM):
        big = max(ims, key=lambda im: im.width * im.height)
        self.W, self.H = big.size
        self.zw, self.zh = min(size, self.W), min(size, self.H)          # in the biggest frame's pixels
        self.k = max(1, size // max(self.zw, self.zh))                    # small frames: whole-number enlargement
        self.x, self.y = busiest(ims[-1].resize(big.size, Image.BILINEAR) if ims[-1].size != big.size else ims[-1],
                                 max(self.zw, self.zh))
        self.out = (self.zw * self.k, self.zh * self.k)

    def label(self) -> str:
        return "zoom, 1:1" if self.k == 1 else f"zoom, x{self.k}"

    def crop(self, im: Image.Image) -> Image.Image:
        sx, sy = im.width / self.W, im.height / self.H
        box = (round(self.x * sx), round(self.y * sy), round((self.x + self.zw) * sx), round((self.y + self.zh) * sy))
        box = (box[0], box[1], max(box[2], box[0] + 1), max(box[3], box[1] + 1))
        return im.crop(box).resize(self.out, Image.NEAREST)


def build_sheet(cdir: Path, labels: list[str] | None, title: str = "") -> Image.Image | None:
    files = {}
    for p in cdir.glob("*.png"):
        m = re.match(r"(.+)__(\d+)\.png$", p.name)
        if m:
            files.setdefault(m.group(1), {})[int(m.group(2))] = p
    if not files:
        return None
    names = sorted(files)
    cols = sorted({k for v in files.values() for k in v})
    ims = {n: {c: on_checks(Image.open(files[n][c])) for c in cols if c in files[n]} for n in names}
    zooms = {n: Zoom([ims[n][c] for c in sorted(ims[n])]) for n in names}
    # column widths from the frames that have each column, and the zooms
    widths = {}
    for c in cols:
        for n in names:
            if c in ims[n]:
                im = ims[n][c]
                widths[c] = max(widths.get(c, 0), round(im.width * ROW_H / im.height), zooms[n].out[0])
    W = NAME_W + sum(widths[c] + PAD for c in cols) + PAD
    top = TITLE_H if title else 0
    H = top + LABEL_H + sum(ROW_H + zooms[n].out[1] + 2 * PAD for n in names) + PAD
    sheet = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(sheet)
    f_lab, f_small = _font(22), _font(19)   # big enough to read when the sheet is shown at half size
    if title:
        draw.text((6, 6), title, fill=FG, font=_font(26))
    x = NAME_W
    for c in cols:
        lab = labels[c] if labels and c < len(labels) else f"step {c}"
        for k, line in enumerate(_wrap(lab, widths[c], f_lab, draw, 3)):
            draw.text((x + 2, top + 4 + k * 27), line, fill=FG, font=f_lab)
        x += widths[c] + PAD
    y = top + LABEL_H
    for n in names:
        z = zooms[n]
        for part in (0, 1):
            h = ROW_H if part == 0 else z.out[1]
            draw.multiline_text((6, y + 4), n[:13] if part == 0 else z.label().replace(", ", ",\n") + "\n(most detail)",
                                fill=DIM, font=f_small, spacing=4)
            x = NAME_W
            for c in cols:
                im = ims[n].get(c)
                if im is not None:
                    if part == 0:
                        w = round(im.width * ROW_H / im.height)
                        sheet.paste(im.resize((w, ROW_H), Image.NEAREST), (x, y))
                        draw.text((x + 4, y + ROW_H - 24), f"{im.width}x{im.height}", fill=FG, font=f_small,
                                  stroke_width=2, stroke_fill=(0, 0, 0))
                    else:
                        sheet.paste(z.crop(im), (x, y))
                        k = z.out[0] / max(1, round(z.zw * im.width / z.W))
                        if abs(k - 1) > 0.01:
                            draw.text((x + 4, y + h - 24), f"x{k:.3g}", fill=FG, font=f_small,
                                      stroke_width=2, stroke_fill=(0, 0, 0))
                x += widths[c] + PAD
            y += h + PAD
    for per in ims.values():
        for im in per.values():
            im.close()
    return sheet


def rebuild(folder: Path, recipe) -> list[Path]:
    """Make a finished pass's sheets again from its kept captures
    (<pass>/.contact), e.g. after the sheet layout changed. Whether a cycle
    ran with the lead-in added is read from how many steps were captured."""
    rec = ContactRecorder(folder, recipe, step_sheets=True)
    n_lead = len(recipe.lead_in or [])
    if n_lead and rec.dir.is_dir():
        for d in rec.dir.iterdir():
            m = re.match(r"r\d{4}_(.+)$", d.name)
            if m and m.group(1) in recipe.cycles:
                cols = {int(x.group(1)) for p in d.glob("*.png") if (x := re.search(r"__(\d+)\.png$", p.name))}
                if cols and max(cols) > len(recipe.cycles[m.group(1)]):
                    rec.auto.add(m.group(1))
        rec.n_lead = n_lead
        rec.cycles = {k: (list(recipe.lead_in) + list(v) if k in rec.auto else v) for k, v in recipe.cycles.items()}
    out = []
    for save in sorted(sheet_runs(recipe)):
        rec.step_sheets = any((rec.dir / f"r{r:04d}_{c}").is_dir() for c, r in sheet_runs(recipe)[save].items())
        out += rec.build(save, progress=False)
    p = rec.build_progress()
    return out + ([p] if p is not None else [])

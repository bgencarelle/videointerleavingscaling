"""Contact sheets: what each step of a cycle does, on the same frames.

Every saved loop (c25, c50, ...) gets its own set of sheets: for each cycle
of the pattern, its last run up to that save (for c25 with pattern A, B:
A from cycle 25, B from cycle 24). For those runs the cycle's input and
the result of every step are kept for a few fixed random frames (the same
frames for every pass of a source), stored as small PNGs under
<pass>/.contact/r<run>_<cycle>/ while batches run, and composed into
<pass>/contact/c<save>_<cycle>.png at each save. Old passes have
<pass>/contact_<cycle>.png instead (last runs only). A sheet has one
column per step and two rows per frame:
the whole frame, and the middle of it enlarged (the same part of the
picture in every column).

Every image is scaled to the same row height with nearest. Whole frames
are usually shrunk to fit the row, which hides most of what a step does
to the pixels; the enlarged middle shows a quarter of the width, so a
small frame's real pixels show as blocks and a big frame is near 1:1.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROW_H = 240
PAD = 6
LABEL_H = 90
TITLE_H = 40
DETAIL = 0.25     # the enlarged middle: this share of the width and height
NAME_W = 150
BG = (24, 24, 24)
FG = (230, 230, 230)
DIM = (150, 150, 150)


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
    if op == "chroma":
        return f"chroma {s.get('mode', '420')}"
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
    if op == "sensor":
        from .camera import describe as sensor_describe
        return sensor_describe(s)
    if op in ("composite", "levels"):
        from .analog import describe as analog_describe
        return analog_describe(s)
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


class ContactRecorder:
    """Pass to run_pass(on_contact=...). Keeps captures on disk across batches."""
    per_run = True   # run_pass passes run=<cycle number> with each capture

    def __init__(self, folder: Path, recipe):
        self.folder = Path(folder)
        self.recipe = recipe
        self.dir = self.folder / ".contact"
        self.cycles = recipe.cycles  # the cycles as run (may start with the lead-in)
        self.auto: set = set()
        self.n_lead = 0

    def __call__(self, cycle: str, step_i: int, names: list[str], imgs: np.ndarray, run: int = 0):
        d = self.dir / f"r{run:04d}_{cycle}"
        d.mkdir(parents=True, exist_ok=True)
        for name, img in zip(names, imgs):
            Image.fromarray(img).save(d / f"{name}__{step_i + 1:02d}.png", compress_level=1)

    def labels(self, cycle: str) -> list[str]:
        steps = self.cycles[cycle]
        labels = [sheet_label(s) for s in steps]
        if cycle in self.auto:
            labels = ["(lead-in) " + lab for lab in labels[:self.n_lead]] + labels[self.n_lead:]
        return ["cycle start"] + labels

    def build(self, save: int) -> list[Path]:
        """The sheets of saved loop `save`, one per cycle of the pattern."""
        out = []
        for cyc, run in sorted(sheet_runs(self.recipe).get(save, {}).items()):
            cdir = self.dir / f"r{run:04d}_{cyc}"
            if not cdir.is_dir():
                continue
            title = (f"saved loop c{save}  ·  cycle {cyc}, as it ran in cycle {run}"
                     + ("" if run == save else f" (its last run before c{save})"))
            sheet = build_sheet(cdir, self.labels(cyc) if cyc in self.recipe.cycles else None, title)
            if sheet is not None:
                path = self.folder / "contact" / f"c{save:04d}_{cyc}.png"
                path.parent.mkdir(exist_ok=True)
                tmp = path.with_name("." + path.name + ".tmp")
                sheet.save(tmp, "PNG", compress_level=3)
                tmp.replace(path)
                out.append(path)
        return out


def _detail(im: Image.Image) -> Image.Image:
    """The middle DETAIL of the frame (same share of the picture at any size)."""
    w, h = im.size
    cw, ch = max(1, round(w * DETAIL)), max(1, round(h * DETAIL))
    left, top = (w - cw) // 2, (h - ch) // 2
    return im.crop((left, top, left + cw, top + ch))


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
    # column widths from the frames that have each column
    widths = {}
    for c in cols:
        for n in names:
            if c in files[n]:
                with Image.open(files[n][c]) as im:
                    widths[c] = max(widths.get(c, 0), round(im.width * ROW_H / im.height))
    W = NAME_W + sum(widths[c] + PAD for c in cols) + PAD
    top = TITLE_H if title else 0
    H = top + LABEL_H + len(names) * 2 * (ROW_H + PAD) + PAD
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
    for r, n in enumerate(names):
        for part in (0, 1):
            y = top + LABEL_H + (2 * r + part) * (ROW_H + PAD)
            draw.multiline_text((6, y + 4), n[:13] if part == 0 else "middle,\nenlarged", fill=DIM, font=f_small, spacing=4)
            x = NAME_W
            for c in cols:
                p = files[n].get(c)
                if p is not None:
                    with Image.open(p) as im:
                        im = im.convert("RGB")
                        size_txt = f"{im.width}x{im.height}"
                        if part:
                            im = _detail(im)
                        w = round(im.width * ROW_H / im.height)
                        sheet.paste(im.resize((w, ROW_H), Image.NEAREST), (x, y))
                    if part == 0:
                        draw.text((x + 4, y + ROW_H - 24), size_txt, fill=FG, font=f_small,
                                  stroke_width=2, stroke_fill=(0, 0, 0))
                x += widths[c] + PAD
    return sheet

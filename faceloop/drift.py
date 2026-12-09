"""How far a pass's saved loops have moved from their source: drift readings.

At every save, a few frames spread through the sequence (up to SAMPLE) are
compared with their source frame, both area-scaled to ANALYSIS_W pixels wide.
Colours are compared in OKLab (a perceptual colour space: equal steps look
about equally different), assuming the stored values are sRGB.

The readings, per frame and as an average over the frames read:
- colour: how far the coarse colour (hue and saturation: OKLab a and b) moved,
  ×100, between block averages about 1/16 of the width: `colour` the average
  block, `colour_worst` the 95th percentile (the worst areas). Under 1 can't
  be seen; about 2 starts to show side by side.
- tone: the same for the blocks' lightness (OKLab L ×100): how far light and
  dark areas moved, whichever way.
- lightness: the average lightness change, OKLab L ×100 (+ brighter, - darker).
- saturation: average chroma, % of the source's (under 100: paler).
- contrast: spread of lightness over the frame, % of the source's.
- detail: spread of the finest detail (lightness minus a blur of it), % of
  the source's: under 100 softer, over 100 sharper or noisier. A loop
  smaller than the source can't keep detail finer than its own pixels.
- texture: the same for mid-sized detail (local contrast: a light blur minus
  a stronger one, about 2 to 8 pixels of a 512-wide frame).
- ssim: structural similarity of the lightness (1 = the same).
- shift_x, shift_y, shift: where the picture moved, in source pixels (phase
  correlation, to a fraction of a pixel).

They're kept in drift.json in the pass folder: per save, per frame read, and
the average; written after every frame read, so a pass that stops and resumes
keeps what it had.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ANALYSIS_W = 512
SAMPLE = 16
GRID = 16          # colour blocks: about 1/16 of the width
DETAIL_SIGMA = 2.0
TEXTURE_SIGMAS = (2.0, 8.0)
KEYS = ("colour", "colour_worst", "tone", "lightness", "saturation", "contrast", "detail", "texture", "ssim", "shift_x", "shift_y", "shift")


def sample_indices(n: int, k: int = SAMPLE) -> list[int]:
    """Up to k frame positions spread evenly through n frames, first and last included."""
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


# ---------------------------------------------------------------- colour
def _lin(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def oklab(rgb: torch.Tensor) -> torch.Tensor:
    """(3, h, w) sRGB stored values 0..1 -> (3, h, w) OKLab (L 0..1)."""
    r, g, b = _lin(rgb.clamp(0, 1))
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = (t.clamp_min(0) ** (1 / 3) for t in (l, m, s))
    return torch.stack([0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s])


def _gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """(c, h, w) blurred by a Gaussian (edges replicated)."""
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=x.dtype)
    k = torch.exp(-t * t / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[0]
    y = F.pad(x[None], (r, r, 0, 0), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = F.pad(y, (0, 0, r, r), mode="replicate")
    return F.conv2d(y, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)[0]


def _ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    """(h, w) lightness 0..1: SSIM with the usual 11-tap Gaussian (sigma 1.5)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    x = torch.stack([a, b, a * a, b * b, a * b])
    m = _gauss(x, 1.5)
    ma, mb = m[0], m[1]
    va, vb, cov = m[2] - ma * ma, m[3] - mb * mb, m[4] - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s.mean())


def _shift(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """How far b's picture sits from a's, (dx, dy) in pixels: phase
    correlation, its peak smoothed to a Gaussian (a low-pass on the cross
    power) so a Gaussian through the peak and its neighbours finds it to a
    small fraction of a pixel."""
    h, w = a.shape
    win = torch.outer(torch.hann_window(h, periodic=False, dtype=torch.float64),
                      torch.hann_window(w, periodic=False, dtype=torch.float64))
    fa = torch.fft.rfft2((a.double() - a.double().mean()) * win)
    fb = torch.fft.rfft2((b.double() - b.double().mean()) * win)
    cross = fb * fa.conj()
    cross = cross / cross.abs().clamp_min(1e-12)
    fy = torch.fft.fftfreq(h, dtype=torch.float64)[:, None]
    fx = torch.fft.rfftfreq(w, dtype=torch.float64)[None, :]
    sig = 1.5   # the peak's width in pixels
    cross = cross * torch.exp(-2 * (math.pi * sig) ** 2 * (fx * fx + fy * fy))
    r = torch.fft.irfft2(cross, s=(h, w))
    k = int(torch.argmax(r))
    py, px = divmod(k, w)
    floor = float(r.min())

    def sub(m1, m0, p1):   # a Gaussian through three points: a parabola through their logs
        m1, m0, p1 = (math.log(max(v - floor, 1e-12)) for v in (m1, m0, p1))
        d = m1 - 2 * m0 + p1
        return 0.0 if abs(d) < 1e-12 else max(-0.5, min(0.5, 0.5 * (m1 - p1) / d))

    dy = py + sub(float(r[(py - 1) % h, px]), float(r[py, px]), float(r[(py + 1) % h, px]))
    dx = px + sub(float(r[py, (px - 1) % w]), float(r[py, px]), float(r[py, (px + 1) % w]))
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    return dx, dy


# ---------------------------------------------------------------- readings
def _small(rgb_u8: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    """(H, W, 3) uint8 -> (3, h, w) float, area-scaled to size (w, h)."""
    x = torch.from_numpy(np.ascontiguousarray(rgb_u8[..., :3])).permute(2, 0, 1).float()[None] / 255.0
    w, h = size
    if x.shape[-1] != w or x.shape[-2] != h:
        x = F.interpolate(x, size=(h, w), mode="area")
    return x[0]


class Reference:
    """One source frame, scaled and read once."""

    def __init__(self, rgb_u8: np.ndarray):
        H, W = rgb_u8.shape[:2]
        self.w = min(ANALYSIS_W, W)
        self.h = max(8, round(self.w * H / W))
        self.scale = W / self.w     # analysis pixels -> source pixels
        self.lab = oklab(_small(rgb_u8, (self.w, self.h)))
        self.feat = _features(self.lab)


def _features(lab: torch.Tensor) -> dict:
    L = lab[0]
    cw = max(1, lab.shape[-1] // GRID)
    ch = max(1, round(cw * lab.shape[-2] / lab.shape[-1]))
    return {"blocks": F.interpolate(lab[None], size=(ch, cw), mode="area")[0],
            "L": float(L.mean()), "C": float(torch.sqrt(lab[1] ** 2 + lab[2] ** 2).mean()),
            "contrast": float(L.std()), "detail": float((L - _gauss(L[None], DETAIL_SIGMA)[0]).std()),
            "texture": float((_gauss(L[None], TEXTURE_SIGMAS[0])[0] - _gauss(L[None], TEXTURE_SIGMAS[1])[0]).std())}


def measure(ref: Reference, out_u8: np.ndarray) -> dict:
    """The readings of one saved frame against its source."""
    lab = oklab(_small(out_u8, (ref.w, ref.h)))
    f, r = _features(lab), ref.feat
    d = f["blocks"] - r["blocks"]
    de = torch.sqrt((d[1:] ** 2).sum(0)).flatten() * 100
    dx, dy = _shift(ref.lab[0], lab[0])
    pct = lambda a, b: 100.0 * a / b if b > 1e-6 else 100.0   # noqa: E731
    return {"colour": float(de.mean()), "colour_worst": float(torch.quantile(de, 0.95)),
            "tone": float(d[0].abs().mean()) * 100,
            "lightness": (f["L"] - r["L"]) * 100, "saturation": pct(f["C"], r["C"]),
            "contrast": pct(f["contrast"], r["contrast"]), "detail": pct(f["detail"], r["detail"]),
            "texture": pct(f["texture"], r["texture"]),
            "ssim": _ssim(ref.lab[0], lab[0]),
            "shift_x": dx * ref.scale, "shift_y": dy * ref.scale, "shift": math.hypot(dx, dy) * ref.scale}


def summary(frames: dict) -> dict:
    """The average over the frames read; colour_worst and ssim from the worst frame too."""
    if not frames:
        return {}
    vals = list(frames.values())
    out = {k: float(np.mean([v[k] for v in vals])) for k in KEYS if all(k in v for v in vals)}
    out["colour_worst"] = float(max(v["colour_worst"] for v in vals))
    out["ssim_worst"] = float(min(v["ssim"] for v in vals))
    out["frames"] = len(vals)
    return out


def describe(s: dict) -> str:
    """One line for the log."""
    if not s:
        return "no frames read"
    return (f"colour ΔE {s['colour']:.1f} (worst areas {s['colour_worst']:.1f}) · tone {s.get('tone', 0):.1f} · lightness {s['lightness']:+.1f} · "
            f"saturation {s['saturation']:.0f}% · contrast {s['contrast']:.0f}% · texture {s.get('texture', 100):.0f}% · detail {s['detail']:.0f}% · "
            f"SSIM {s['ssim']:.3f} · shift {s['shift']:.2f} px ({s['frames']} frames)")


# ---------------------------------------------------------------- the pass
class Meter:
    """Drift readings for one pass: the sample frames' references (read from
    the source at the start), then each save's frames measured as they are
    saved, into folder/drift.json."""

    def __init__(self, folder: Path, frames: list[Path], load):
        self.path = Path(folder) / "drift.json"
        self.idx = sample_indices(len(frames))
        self.refs: dict[int, Reference] = {}
        for i in self.idx:
            try:
                self.refs[i] = Reference(load(frames[i]))
            except Exception:  # noqa: BLE001  (a frame that can't be read is left out)
                pass
        self._lock = threading.Lock()
        self.data = {"version": 1, "frames": sorted(self.refs), "analysis_width": ANALYSIS_W, "saves": {}}
        try:
            old = json.loads(self.path.read_text(encoding="utf-8"))
            if old.get("frames") == self.data["frames"]:
                self.data["saves"] = old.get("saves", {})
        except (OSError, ValueError):
            pass

    def wants(self, i: int, j: int) -> bool:
        """Any sample frame among positions i..j-1?"""
        return any(i <= k < j for k in self.refs)

    def take(self, cycle: int, first: int, u8: np.ndarray) -> None:
        """Measure the sample frames among u8 (frames first.., as saved)."""
        got = {}
        for k in range(u8.shape[0]):
            ref = self.refs.get(first + k)
            if ref is not None:
                try:
                    got[str(first + k)] = measure(ref, u8[k])
                except Exception:  # noqa: BLE001  (a reading must never stop a pass)
                    pass
        if not got:
            return
        with self._lock:
            s = self.data["saves"].setdefault(str(cycle), {"frames": {}})
            s["frames"].update(got)
            s["summary"] = summary(s["frames"])
            self._write()

    def line(self, cycle: int) -> str | None:
        s = self.data["saves"].get(str(cycle))
        return describe(s["summary"]) if s else None

    def _write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        tmp.replace(self.path)


def read(folder: Path) -> dict:
    """{cycle: summary} from a pass folder's drift.json ({} if it has none)."""
    try:
        d = json.loads((Path(folder) / "drift.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {int(c): s.get("summary", {}) for c, s in sorted(d.get("saves", {}).items(), key=lambda kv: int(kv[0]))
            if s.get("summary")}

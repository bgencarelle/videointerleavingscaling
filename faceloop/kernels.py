"""Plain resize kernels, built as one weight matrix per axis.

Convention (the same everywhere, so nothing drifts): output pixel i covers
the input interval [i*s, (i+1)*s) with s = n_in / n_out, and its centre sits
at (i + 0.5) * s in input pixel units. Input pixel j has its centre at j+0.5.

A resize is   out = Wh @ img @ Ww^T   (horizontal first, then vertical).

Methods
-------
nearest    the input pixel under the output centre
drop       removes pixels, keeping the others untouched: output pixel i is
           input pixel floor(i * s) (keep="first", the first of each group)
           or the last of its group (keep="last"), the same choice for every
           group. Unlike nearest, which alternates at even factors so the
           picture stays put, a halving always keeps the same one of each
           pair, so repeated drops creep: keep="first" moves the picture
           toward the bottom-right, "last" toward the top-left, half an
           input pixel per halving (each kept pixel is shown at the centre
           of the group it came from). Enlarging repeats
           pixels as nearest does. band=N keeps or drops whole bands of N
           pixels (a halving: keep N, drop N); drop_lines "columns" or
           "rows" drops along one axis only (the width sets the factor; the
           other side keeps its size, so the picture is squashed until a
           later resize, or the landing, sizes it back).
gaps       enlarges with gaps between the pixels: each input pixel becomes
           a block of its colour with `gap` pixels of `gap_level` (a stored
           value, 0 black) along its right and bottom edges, like a
           display's pixel grid; gap_lines "rows" or "columns" leaves gaps
           only between rows (scanlines) or only between columns. A block
           always keeps at least one pixel of its colour, so where a pixel
           becomes only one pixel there's no gap (shrinking: nearest-like).
           gap_level "picture" leaves the picture's colour in the gaps
           (for see-through gaps: "transparent" true, or a percentage).
           A gaps step with no size keeps the frame's size and draws the
           gaps every `cell` pixels over it instead (grid_gaps). gap_at
           "start" puts the gaps before the pixels (left and top edges).
area       exact area-weighted average of the covered input (pixel mixing);
           works both ways and invents nothing
bilinear   triangle filter
bicubic    Keys cubic, a = -0.5 (same as Pillow)
lanczos    Lanczos-3; lanczos2 / lanczos4 / lanczos8 with that many lobes
mitchell   Mitchell-Netravali BC-spline (B = C = 1/3)
bspline    cubic B-spline (B = 1, C = 0): very soft
hermite    Hermite (B = C = 0)
gaussian   exp(-x^2 / 2 sigma^2), sigma in input pixels (default 0.5)
magic      Magic Kernel Sharp 2021 (Costella): the magic kernel convolved
           with the Sharp 2021 taps [-1, 6, -35, 204, -35, 6, -1] / 144
ewa_lanczos, ewa_robidoux, ewa_robidouxsharp
           elliptical weighted averages (round, 2-D filters, as mpv and
           ImageMagick's distort resize use): jinc-windowed jinc (3 lobes;
           "sharp" with mpv's blur 0.9812505644269356), and ImageMagick's
           Robidoux / RobidouxSharp cylindrical cubics
dct        resize in the frequency domain: the frame's DCT-II, cut or
           padded with zeros to the new size, transformed back (what
           "spectral" resizing in image codecs does). Shrinking keeps every
           frequency the new size can hold and drops the rest at once: the
           sharpest possible shrink, with ringing at hard edges. Mirror-
           symmetric at the borders, so no wrap-around.
fft        the same with the plain Fourier transform (zero-padding the FFT):
           the frame is treated as periodic, so the left edge bleeds into
           the right and the top into the bottom
wavelet53, wavelet97
           JPEG 2000's wavelets (LeGall 5/3, CDF 9/7): each halving keeps
           the low band of one wavelet level, each doubling runs the inverse
           with the detail bands empty. What's left of the factor after the
           whole halvings/doublings (e.g. x1.5) is done the dct way, which
           also moves the result back by the wavelets' quarter-pixel offset,
           so the picture doesn't drift. Each halving's low band already
           removes the finest detail, so antialias=False changes little

fit_bicubic, fit_lanczos
           the sharpest faithful shrink: the small picture that, enlarged
           again with that filter (bicubic or Lanczos-3), comes back closest
           to the original (least squares, with a light smoothness term so
           it doesn't ring wildly). It keeps every frequency the small size
           can carry, sits exactly on the source's pixel grid, and keeps
           flat areas exactly. Enlarging with it is the filter itself.

Variants (params)
-----------------
antialias=False   shrink without prefiltering: the filter is not widened
                  when downscaling (old games / browsers: shimmer, moire)
fixed_point=True  low-precision maths like old hardware scalers: filter
                  phase quantised to `phase_bits`, weights to `coef_bits`,
                  and the intermediate rounded to 8 bits between passes
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch

SEPARABLE = ("bilinear", "bicubic", "lanczos", "lanczos2", "lanczos4", "lanczos8", "mitchell", "bspline",
             "hermite", "gaussian", "magic")
EWA = ("ewa_lanczos", "ewa_robidoux", "ewa_robidouxsharp")
# dropped as twins of another filter; recipes naming one get the twin (recipe.TWINS)
FREQUENCY = ("dct", "fft", "wavelet53", "wavelet97")
FIT = ("fit_bicubic", "fit_lanczos")
PIXEL = ("drop", "gaps")   # copy pixels: drop removes some, gaps enlarges with gaps between them
METHODS = ("nearest", "area") + PIXEL + SEPARABLE + EWA + FREQUENCY + FIT
GAP_LINES = ("grid", "rows", "columns")
DROP_LINES = ("both", "columns", "rows")
SLICE_STRETCH = ("nearest", "bilinear", "bicubic", "lanczos", "lanczos2", "lanczos4", "lanczos8", "mitchell", "bspline",
                 "hermite", "magic")   # what a cut-and-stretch step stretches with
SLICE_LINES = ("columns", "rows", "both")
SLICE_SEAMS = ("blend", "clean")   # drop: both ways, or only columns (the width shrinks) or only rows
SLICE_FILL = ("stretch", "holes")  # what's cut: stretched over, or left where it was as holes
FIT_SMOOTH = 1e-4   # a touch of smoothness, for numerical safety only: more lets a loop wear edges down (see fit_weights)


def _triangle(x):
    x = abs(x)
    return 1.0 - x if x < 1.0 else 0.0


def _keys(x, a=-0.5):
    x = abs(x)
    if x < 1.0:
        return (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1
    if x < 2.0:
        return a * x ** 3 - 5 * a * x ** 2 + 8 * a * x - 4 * a
    return 0.0


def _sinc(x):
    if x == 0.0:
        return 1.0
    x *= math.pi
    return math.sin(x) / x


def _lanczos3(x):
    if -3.0 < x < 3.0:
        return _sinc(x) * _sinc(x / 3.0)
    return 0.0


def _lanczos_n(n):
    def f(x):
        return _sinc(x) * _sinc(x / n) if -n < x < n else 0.0
    return f


def _bc(B, C):
    def f(x):
        x = abs(x)
        if x < 1.0:
            return ((12 - 9 * B - 6 * C) * x ** 3 + (-18 + 12 * B + 6 * C) * x ** 2 + (6 - 2 * B)) / 6.0
        if x < 2.0:
            return ((-B - 6 * C) * x ** 3 + (6 * B + 30 * C) * x ** 2 + (-12 * B - 48 * C) * x + (8 * B + 24 * C)) / 6.0
        return 0.0
    return f








def _magic(x):
    x = abs(x)
    if x <= 0.5:
        return 0.75 - x * x
    if x <= 1.5:
        return 0.5 * (x - 1.5) ** 2
    return 0.0


_SHARP2021 = (-1 / 144, 6 / 144, -35 / 144, 204 / 144, -35 / 144, 6 / 144, -1 / 144)


def _magic_sharp(x):
    return sum(t * _magic(x - k) for k, t in zip(range(-3, 4), _SHARP2021))


_FILTERS = {
    "bilinear": (_triangle, 1.0),
    "bicubic": (_keys, 2.0),
    "lanczos": (_lanczos3, 3.0),
    "lanczos2": (_lanczos_n(2), 2.0),
    "lanczos4": (_lanczos_n(4), 4.0),
    "lanczos8": (_lanczos_n(8), 8.0),
    "mitchell": (_bc(1 / 3, 1 / 3), 2.0),
    "bspline": (_bc(1.0, 0.0), 2.0),
    "hermite": (_bc(0.0, 0.0), 1.0),
    "magic": (_magic_sharp, 4.5),
}


def _quant(v: float, bits: int) -> float:
    q = 1 << bits
    return round(v * q) / q


# weights_1d's matrices are dense float64, (n_out, n_in): one between two
# full sizes is 10-40 MB, and a run whose sizes change a little every cycle
# (gradual resizes: ~10 px in 71 resizes) makes a new pair each time. 512 of
# them could hold several GB for good; these few cover a pass's sizes in turn,
# and the GUI forgets them all between runs (forget()).
WEIGHTS_CACHE = 48


@lru_cache(maxsize=WEIGHTS_CACHE)
def weights_1d(n_in: int, n_out: int, method: str, antialias: bool = True,
               fixed_point: bool = False, phase_bits: int = 4, coef_bits: int = 6,
               sigma: float = 0.5, blur: float = 1.0, keep: str = "first", band: int = 1) -> torch.Tensor:
    """Dense (n_out, n_in) float64 matrix whose rows sum to 1. `blur`
    stretches the filter (ImageMagick's filter:blur): below 1 sharper, with
    tighter, stronger halos; above 1 softer."""
    if method not in METHODS or method in EWA:
        raise ValueError(f"unknown kernel {method!r}; choose from {METHODS}")
    if method in FREQUENCY:
        if fixed_point:
            raise ValueError("fixed-point isn't available for the frequency methods")
        return frequency_weights(n_in, n_out, method, antialias)
    if method in FIT:
        if fixed_point:
            raise ValueError("fixed-point isn't available for the fitted shrinks")
        return fit_weights(n_in, n_out, method[4:])
    s = n_in / n_out
    W = torch.zeros(n_out, n_in, dtype=torch.float64)

    if method == "nearest":
        for i in range(n_out):
            pos = (i + 0.5) * s
            r = round(pos)
            if abs(pos - r) < 1e-9 and 0 < r < n_in:
                # centre falls exactly between two input pixels (even
                # factors). Any fixed choice shifts the picture half a pixel
                # per resize; alternating left/right cancels that out.
                j = r - 1 if i % 2 == 0 else r
            else:
                j = int(math.floor(pos))
            W[i, min(n_in - 1, max(0, j))] = 1.0
        return W

    if method in ("drop", "gaps"):   # gaps: the pixels; the gaps are put in by gaps()
        # drop with band N: whole bands of N pixels are kept or dropped (band
        # b of the output is band floor(b * s) of the input, pixel for pixel)
        for i in range(n_out):
            b, o = divmod(i, band)
            if keep == "last" and n_in > n_out:
                j = int(math.floor((b + 1) * s - 1e-9))
            else:
                j = int(math.floor(b * s + 1e-9))
            W[i, min(n_in - 1, max(0, j * band + o))] = 1.0
        return W

    if method == "area":
        for i in range(n_out):
            a, b = i * s, (i + 1) * s
            j0, j1 = int(math.floor(a)), min(n_in, int(math.ceil(b)))
            for j in range(j0, j1):
                ov = min(b, j + 1) - max(a, j)
                if ov > 0:
                    W[i, j] = ov / s
        return W

    if method == "gaussian":
        f, support = (lambda t: math.exp(-t * t / (2 * sigma * sigma))), max(1.0, 3.0 * sigma)
    else:
        f, support = _FILTERS[method]
    scale = (max(s, 1.0) if antialias else 1.0) * blur  # widen filter when shrinking
    radius = support * scale
    for i in range(n_out):
        centre = (i + 0.5) * s  # in input units; input j centre = j + 0.5
        if fixed_point:
            # sub-pixel phase quantised, as an old scaler's phase accumulator
            centre = math.floor(centre - 0.5) + 0.5 + _quant((centre - 0.5) % 1.0, phase_bits)
        lo = int(math.floor(centre - radius))
        hi = int(math.ceil(centre + radius))
        row = {}
        for j in range(lo, hi + 1):
            w = f((j + 0.5 - centre) / scale)
            if w == 0.0:
                continue
            jj = min(max(j, 0), n_in - 1)  # replicate edges
            row[jj] = row.get(jj, 0.0) + w
        total = sum(row.values())
        for jj, w in row.items():
            W[i, jj] = w / total
        if fixed_point:
            # integer weights that still sum to exactly 1
            q = 1 << coef_bits
            ints = {jj: round(float(W[i, jj]) * q) for jj in row}
            err = q - sum(ints.values())
            if err:
                big = max(ints, key=lambda k: abs(ints[k]))
                ints[big] += err
            for jj, v in ints.items():
                W[i, jj] = v / q
    return W


# ===================================================================== cut and stretch
def slice_kept(n: int, band: int, cut: int, of: int, keep: str, shift: int) -> list[int]:
    """The lines a cut keeps: the line grid in bands of `band` lines from
    `shift` (a band may start before the edge), in groups of `of` bands; of
    each group `cut` bands go, the last ones (keep "first") or the first ones
    (keep "last"). Everything if the cut would leave nothing."""
    kept = []
    for j in range(n):
        p = ((j + shift) // band) % of
        if not (p >= of - cut if keep == "first" else p < cut):
            kept.append(j)
    return kept or list(range(n))


def slice_shown(step: dict, h: int, w: int, device=None) -> torch.Tensor:
    """(h, w) bool: what a cut leaves showing, the same grid as the stretch
    (slice_kept); False in the bands it cuts (both: where either is cut)."""
    kw = dict(band=int(step.get("band", 8)), cut=int(step.get("cut", 1)), of=int(step.get("of", 2)),
              keep=step.get("keep", "first"), shift=int(step.get("shift", 0)))
    lines = step.get("lines", "columns")
    mx = torch.zeros(w, dtype=torch.bool)
    my = torch.zeros(h, dtype=torch.bool)
    if lines in ("columns", "both"):
        mx[slice_kept(w, **kw)] = True
    else:
        mx[:] = True
    if lines in ("rows", "both"):
        my[slice_kept(h, **kw)] = True
    else:
        my[:] = True
    return (my[:, None] & mx[None, :]).to(device) if device is not None else my[:, None] & mx[None, :]


def slice_holes(x: torch.Tensor, step: dict) -> torch.Tensor:
    """A cut that leaves holes (fill "holes"): the cut bands become `level`
    (0-255, a stored value) where they are; level "picture" keeps the
    picture there (see-through holes over its own colour: slice_alpha)."""
    level = step.get("level", 0)
    if level == "picture":
        return x
    shown = slice_shown(step, *x.shape[-2:], device=x.device)
    return torch.where(shown, x, torch.full_like(x, level / 255.0))


def slice_alpha(step: dict, h: int, w: int) -> torch.Tensor:
    """(h, w) float: the alpha holes give, 1 where the picture shows, 1 - see_through in the holes."""
    shown = slice_shown(step, h, w).float()
    return shown + (1 - shown) * (1 - see_through(step))


@lru_cache(maxsize=WEIGHTS_CACHE)
def slice_weights(n: int, band: int = 8, cut: int = 1, of: int = 2, keep: str = "first", shift: int = 0,
                  method: str = "lanczos", seams: str = "blend") -> torch.Tensor:
    """Dense (n, n) float64 matrix, rows summing to 1: the lines slice_kept
    keeps, put side by side and stretched back to n with `method`, in one go
    (no in-between picture, so nothing is rounded or resized twice). seams
    "blend": the filter reaches across the cuts, as a plain resize of the cut
    picture would (soft joins, ringing where they meet); "clean": each run of
    kept lines is stretched on its own, edges repeated, so the joins are hard
    and nothing from one side bleeds into the other."""
    kept = slice_kept(n, band, cut, of, keep, shift)
    m = len(kept)
    W = torch.zeros(n, n, dtype=torch.float64)
    if m == n:
        return W.fill_diagonal_(1.0)
    lo, hi, start = [0] * m, [0] * m, 0
    for k in range(1, m + 1):   # runs of kept lines next to each other
        if k == m or kept[k] != kept[k - 1] + 1:
            for t in range(start, k):
                lo[t], hi[t] = start, k - 1
            start = k
    s = m / n
    for i in range(n):
        u = (i + 0.5) * s   # in kept lines; line k's centre is k + 0.5
        k0 = min(m - 1, int(math.floor(u)))
        if method == "nearest":
            W[i, kept[k0]] = 1.0
            continue
        f, support = _FILTERS[method]
        a, b = (lo[k0], hi[k0]) if seams == "clean" else (0, m - 1)
        row = {}
        for k in range(int(math.floor(u - support)), int(math.ceil(u + support)) + 1):
            w = f(k + 0.5 - u)
            if w:
                kk = kept[min(max(k, a), b)]
                row[kk] = row.get(kk, 0.0) + w
        total = sum(row.values())
        for kk, w in row.items():
            W[i, kk] = w / total
    return W


# ===================================================================== frequency
def _trig(n_in: int, q: torch.Tensor, keep: int, kind: str) -> torch.Tensor:
    """(len(q), n_in) matrix evaluating the band-limited interpolant of a
    length-n_in signal at fractional sample positions q (sample j at j),
    keeping the lowest `keep` frequencies. dct: the DCT-II basis (mirror
    edges); fft: the DFT basis (periodic), with the Nyquist bin split in
    half when `keep` is even so the result stays real."""
    j = torch.arange(n_in, dtype=torch.float64)
    q = q.to(torch.float64)
    if kind == "dct":
        k = torch.arange(keep, dtype=torch.float64)
        a = torch.full((keep,), 2.0 / n_in, dtype=torch.float64)
        a[0] = 1.0 / n_in
        out_b = torch.cos(math.pi * torch.outer(q + 0.5, k) / n_in)        # (n_q, keep)
        in_b = torch.cos(math.pi * torch.outer(k, j + 0.5) / n_in)         # (keep, n_in)
        return (out_b * a) @ in_b
    half = keep // 2
    k = torch.arange(0, half + 1, dtype=torch.float64)
    c = torch.full((half + 1,), 2.0, dtype=torch.float64)
    c[0] = 1.0
    if keep % 2 == 0 and half > 0:
        c[-1] = 1.0                               # +-Nyquist, half each
    aq = 2 * math.pi * torch.outer(q, k) / n_in    # cos(a(q-j)) = cos aq cos aj + sin aq sin aj
    aj = 2 * math.pi * torch.outer(k, j) / n_in
    return ((torch.cos(aq) * c) @ torch.cos(aj) + (torch.sin(aq) * c) @ torch.sin(aj)) / n_in


_WAVELETS = {
    # (analysis low-pass, synthesis low-pass), both odd and symmetric
    "wavelet53": ([-1, 2, 6, 2, -1], [1, 2, 1]),
    "wavelet97": ([0.026748757411, -0.016864118443, -0.078223266529, 0.266864118443, 0.602949018236,
                   0.266864118443, -0.078223266529, -0.016864118443, 0.026748757411],
                  [-0.091271763114, -0.057543526229, 0.591271763114, 1.115087052457, 0.591271763114,
                   -0.057543526229, -0.091271763114]),
}


def _mirror(i: int, n: int) -> int:
    """Whole-sample symmetric extension (JPEG 2000's)."""
    if n == 1:
        return 0
    p = 2 * (n - 1)
    i %= p
    return p - i if i >= n else i


def _wavelet_down(n: int, h) -> torch.Tensor:
    h = [v / sum(h) for v in h]
    c = len(h) // 2
    m = (n + 1) // 2
    W = torch.zeros(m, n, dtype=torch.float64)
    for k in range(m):
        for t, v in enumerate(h):
            W[k, _mirror(2 * k + t - c, n)] += v
    return W


def _wavelet_up(n: int, g) -> torch.Tensor:
    g = [2 * v / sum(g) for v in g]
    c = len(g) // 2
    L = 2 * n - 1                                  # the zero-stuffed signal, originals at even places
    W = torch.zeros(2 * n, n, dtype=torch.float64)
    for p in range(2 * n):
        for t, v in enumerate(g):
            u = _mirror(p + t - c, L)
            if u % 2 == 0:
                W[p, u // 2] += v
    return W


def fit_weights(n_in: int, n_out: int, up: str, smooth: float = FIT_SMOOTH) -> torch.Tensor:
    """(n_out, n_in): the shrink d of a row x that minimises
    |U d - x|^2 + smooth |differences of d|^2, U being the `up` filter's
    enlargement back to n_in. The smoothness term only weighs differences,
    so a flat row stays exactly flat (rows of the result sum to 1). One
    matrix per size pair, cached; on the CPU in float64."""
    if n_out >= n_in:
        return weights_1d(n_in, n_out, up)
    U = weights_1d(n_out, n_in, up)                                # (n_in, n_out)
    L = torch.zeros(max(n_out - 1, 0), n_out, dtype=torch.float64)
    idx = torch.arange(n_out - 1)
    L[idx, idx], L[idx, idx + 1] = -1.0, 1.0
    s = n_in / n_out                                               # each small pixel stands for s large ones
    A = U.t() @ U + smooth * s * (L.t() @ L)
    D = torch.linalg.solve(A, U.t())
    # the weights die away fast (35-60 matter): drop the negligible ones so
    # big frames get a banded matrix, and keep each row summing to 1
    D = torch.where(D.abs() > D.abs().amax(1, keepdim=True) * 1e-6, D, torch.zeros_like(D))
    return D / D.sum(1, keepdim=True)


def frequency_weights(n_in: int, n_out: int, method: str, antialias: bool = True) -> torch.Tensor:
    """(n_out, n_in) matrix for dct / fft / wavelet53 / wavelet97. Output
    pixel i is centred at input position t_i = (i + 0.5) n_in / n_out - 0.5
    (sample j at j), the same convention as the other kernels."""
    t = (torch.arange(n_out, dtype=torch.float64) + 0.5) * (n_in / n_out) - 0.5
    if method in ("dct", "fft"):
        keep = min(n_in, n_out) if antialias else n_in
        return _trig(n_in, t, keep, method)
    h, g = _WAVELETS[method]
    W = torch.eye(n_in, dtype=torch.float64)
    n, step = n_in, 1.0                            # sample k of the current signal sits at input k * step
    while n >= 2 * n_out and n >= 2:
        W = _wavelet_down(n, h) @ W
        n, step = (n + 1) // 2, step * 2
    while 2 * n <= n_out:
        W = _wavelet_up(n, g) @ W
        n, step = 2 * n, step / 2
    keep = min(n, n_out) if antialias else n
    return _trig(n, t / step, keep, "dct") @ W


def forget() -> None:
    """Drop the cached weight matrices and plans (the GUI, between runs)."""
    weights_1d.cache_clear()
    slice_weights.cache_clear()
    ewa_plan.cache_clear()
    _axis_plan.cache_clear()


class KernelResizer:
    """Applies 1-D weight matrices on a device, caching float32 copies."""

    def __init__(self):
        self._cache: dict = {}

    # Above this many input pixels an axis is resized in blocks of output
    # rows, each multiplying only the input columns its weights touch (a
    # Lanczos row uses 6-24 of them, not all 1440). 2.5-4x faster at full
    # size; float sums come out in a different order, so about one value in
    # 20 million can land one 8-bit step apart. Loop sizes stay below it.
    BAND_FROM = 512
    BAND_ROWS = 64

    def _mat(self, n_in, n_out, method, device, **kw):
        return self._prepared((n_in, n_out, method, str(device), tuple(sorted(kw.items()))),
                              lambda: weights_1d(n_in, n_out, method, **kw), n_in, n_out, device)

    def _prepared(self, key, build, n_in, n_out, device):
        """A weight matrix as float32 on the device, cached; wide ones as
        blocks of output rows with only the input columns they touch."""
        m = self._cache.get(key)
        if m is None:
            m = build().float()
            if n_in >= self.BAND_FROM:
                blocks = []
                for r0 in range(0, n_out, self.BAND_ROWS):
                    blk = m[r0:r0 + self.BAND_ROWS]
                    cols = (blk != 0).any(0).nonzero().flatten()
                    c0, c1 = (int(cols.min()), int(cols.max()) + 1) if len(cols) else (0, 1)
                    blocks.append((c0, c1, blk[:, c0:c1].contiguous().to(device)))
                if sum(c1 - c0 for c0, c1, _ in blocks) * 2 <= n_in * len(blocks):   # worth it
                    self._cache[key] = m = ("band", blocks)
                    return m
            self._cache[key] = m = m.to(device)
        return m

    @staticmethod
    def _apply_w(x, m):
        if isinstance(m, tuple):
            return torch.cat([torch.matmul(x[..., c0:c1], w.t()) for c0, c1, w in m[1]], -1)
        return torch.matmul(x, m.t())

    @staticmethod
    def _apply_h(x, m):
        if isinstance(m, tuple):
            return torch.cat([torch.matmul(w, x[..., c0:c1, :]) for c0, c1, w in m[1]], -2)
        return torch.matmul(m, x)

    def cut_stretch(self, x: torch.Tensor, step: dict) -> torch.Tensor:
        """A cut-and-stretch step (op "slice"; slice_weights) on x (N, C, H, W):
        the same size back."""
        if step.get("fill", "stretch") == "holes":
            return slice_holes(x, step)
        h, w = x.shape[-2:]
        lines = step.get("lines", "columns")
        kw = dict(band=int(step.get("band", 8)), cut=int(step.get("cut", 1)), of=int(step.get("of", 2)),
                  keep=step.get("keep", "first"), shift=int(step.get("shift", 0)),
                  method=step.get("stretch", "lanczos"), seams=step.get("seams", "blend"))
        old = [k for k in self._cache if k[0] == "slice"]
        for k in old[:max(0, len(old) - 8)]:   # a ramped step makes new ones every cycle
            del self._cache[k]
        mat = lambda n: self._prepared(("slice", n, str(x.device), tuple(sorted(kw.items()))),   # noqa: E731
                                       lambda: slice_weights(n, **kw), n, n, x.device)
        if lines in ("columns", "both"):
            x = self._apply_w(x, mat(w))
        if lines in ("rows", "both"):
            x = self._apply_h(x, mat(h))
        return x

    def resize(self, x: torch.Tensor, width: int, height: int, method: str,
               antialias: bool = True, fixed_point: bool = False,
               phase_bits: int = 4, coef_bits: int = 6, sigma: float = 0.5, blur: float = 1.0,
               keep: str = "first", gap: int = 1, gap_level: int = 0, gap_lines: str = "grid",
               band: int = 1, gap_at: str = "end") -> torch.Tensor:
        """x: (N, C, H, W) float. Returns (N, C, height, width)."""
        n, c, h, w = x.shape
        if method in EWA:
            return self._ewa(x, width, height, method, antialias)
        kw = {}
        if method in FREQUENCY:
            kw = dict(antialias=antialias)
        elif method in FIT:
            kw = {}
        elif method == "drop":
            kw = dict(keep=keep, band=int(band))
        elif method == "gaps":
            return gaps(x, width, height, gap, gap_level, gap_lines, gap_at)
        elif method not in ("nearest", "area"):
            kw = dict(antialias=antialias, fixed_point=fixed_point,
                      phase_bits=phase_bits, coef_bits=coef_bits)
            if method == "gaussian":
                kw["sigma"] = float(sigma)
            if blur != 1.0:
                kw["blur"] = float(blur)
        if w != width:
            x = self._apply_w(x, self._mat(w, width, method, x.device, **kw))
            if fixed_point:
                x = torch.round(x.clamp(0, 1) * 255.0) / 255.0
        if h != height:
            x = self._apply_h(x, self._mat(h, height, method, x.device, **kw))
        return x


# ===================================================================== EWA
JINC_ZERO1 = 1.2196698912665045   # first zero of jinc(x) = 2 J1(pi x) / (pi x)
JINC_ZERO3 = 3.2383154841662362   # third zero: mpv's ewa_lanczos radius
_EWA_FILTERS = {  # name -> (radius, blur)
    "ewa_lanczos": (JINC_ZERO3, 1.0),
    "ewa_robidoux": (2.0, 1.0),
    "ewa_robidouxsharp": (2.0, 1.0),
}
_ROBIDOUX = (0.37821575509399867, 0.31089212245300067)
_ROBIDOUX_SHARP = (0.2620145123990142, 0.3689927438004929)


def _jinc(r: torch.Tensor) -> torch.Tensor:
    pr = math.pi * r
    return torch.where(r.abs() < 1e-12, torch.ones_like(r), 2 * torch.special.bessel_j1(pr) / pr.clamp(min=1e-30))


def _ewa_weight(method: str, r: torch.Tensor) -> torch.Tensor:
    radius, blur = _EWA_FILTERS[method]
    r = r / blur
    if method.startswith("ewa_lanczos"):
        w = _jinc(r) * _jinc(r * JINC_ZERO1 / radius)
    else:
        B, C = _ROBIDOUX if method == "ewa_robidoux" else _ROBIDOUX_SHARP
        x = r.abs()
        w = torch.where(x < 1, ((12 - 9 * B - 6 * C) * x ** 3 + (-18 + 12 * B + 6 * C) * x ** 2 + (6 - 2 * B)) / 6,
                        ((-B - 6 * C) * x ** 3 + (6 * B + 30 * C) * x ** 2 + (-12 * B - 48 * C) * x + (8 * B + 24 * C)) / 6)
    return torch.where(r < radius, w, torch.zeros_like(w))


@lru_cache(maxsize=64)
def ewa_plan(h_in: int, w_in: int, h_out: int, w_out: int, method: str, antialias: bool = True):
    """(row index (h_out, ky), column index (w_out, kx), normalised weights
    (h_out, w_out, ky, kx)) for an elliptical weighted average: every output
    pixel is a radial filter over the input pixels around its centre
    (stretched by the shrink factor on each axis when antialiasing). Edges
    replicate, like the separable kernels."""
    radius, blur = _EWA_FILTERS[method]
    sx, sy = w_in / w_out, h_in / h_out
    fx = max(sx, 1.0) if antialias else 1.0
    fy = max(sy, 1.0) if antialias else 1.0
    reach_x, reach_y = radius * blur * fx, radius * blur * fy

    def axis(n_in, n_out, s, reach):
        c = (torch.arange(n_out, dtype=torch.float64) + 0.5) * s
        lo = torch.floor(c - reach).long()
        k = int(math.ceil(2 * reach)) + 2
        idx = lo.view(-1, 1) + torch.arange(k).view(1, -1)
        d = idx.double() + 0.5 - c.view(-1, 1)
        return idx.clamp(0, n_in - 1), d

    iy, dy = axis(h_in, h_out, sy, reach_y)
    ix, dx = axis(w_in, w_out, sx, reach_x)
    r = torch.sqrt((dy.view(h_out, 1, -1, 1) / fy) ** 2 + (dx.view(1, w_out, 1, -1) / fx) ** 2)
    wgt = _ewa_weight(method, r)
    wgt = wgt / wgt.sum((-1, -2), keepdim=True)
    return iy, ix, wgt


def _ewa(self, x: torch.Tensor, width: int, height: int, method: str, antialias: bool = True) -> torch.Tensor:
    n, c, h, w = x.shape
    key = ("ewa", h, w, height, width, method, antialias, str(x.device), x.dtype)
    plan = self._cache.get(key)
    if plan is None:
        iy, ix, wgt = ewa_plan(h, w, height, width, method, antialias)
        live = [a for a in range(iy.shape[1]) if bool((wgt[:, :, a] != 0).any())]   # on the CPU, once
        plan = (iy.to(x.device), ix.to(x.device), wgt.to(x.device, x.dtype), live)
        self._cache[key] = plan
    iy, ix, wgt, live = plan
    out = torch.zeros((n, c, height, width), dtype=x.dtype, device=x.device)
    # one tap row at a time, all its column taps at once (no per-tap launches
    # or GPU syncs); in slices of frames so the gathered copy stays small
    per = max(1, int(self.EWA_BYTES // max(1, c * height * width * ix.shape[1] * x.element_size())))
    for a in live:
        rows = x[:, :, iy[:, a]]                             # (n, c, height, w)
        wa = wgt[:, :, a, :]                                 # (height, width, kx)
        for i in range(0, n, per):
            g = rows[i:i + per][..., ix]                     # (k, c, height, width, kx)
            out[i:i + per] += torch.einsum("nchwk,hwk->nchw", g, wa)
    return out


KernelResizer._ewa = _ewa
KernelResizer.EWA_BYTES = 256 * 1024 ** 2


# ------------------------------------------------------------- anti-ringing
@lru_cache(maxsize=64)
def _axis_plan(n_in: int, n_out: int) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """_axis_ranges as plain numbers, and the widest range: worked out in
    Python, not with tensors, so capturing a step for the Neural Engine
    (torch.export, nesteps.py) sees fixed numbers, not a value it would have
    to read off a tensor (which it can't). Python floats are float64, so the
    same sums as before give the same indices."""
    s = n_in / n_out
    a, b = [], []
    for o in range(n_out):
        if n_out < n_in:
            lo, hi = math.floor(o * s), math.ceil((o + 1) * s) - 1
        else:
            lo = math.floor((o + 0.5) * s - 0.5)
            hi = lo + 1
        a.append(min(max(lo, 0), n_in - 1))
        b.append(min(max(hi, 0), n_in - 1))
    return tuple(a), tuple(b), max(j - i for i, j in zip(a, b)) + 1


def _axis_ranges(n_in: int, n_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For each output position along one axis, the first and last input
    positions it draws on: shrinking, the input pixels it covers; enlarging,
    the two around it. Exact for any size (worked out in float64, on the
    CPU: Apple's GPU has no float64); only the indices go to the frames'
    device."""
    a, b, _ = _axis_plan(n_in, n_out)
    return torch.tensor(a, dtype=torch.long), torch.tensor(b, dtype=torch.long)


def _axis_minmax(lo: torch.Tensor, hi: torch.Tensor, n_out: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    a, b = _axis_ranges(lo.shape[dim], n_out)
    span = _axis_plan(lo.shape[dim], n_out)[2]
    mn = mx = None
    for k in range(span):
        idx = torch.minimum(a + k, b).to(lo.device)
        l, h = lo.index_select(dim, idx), hi.index_select(dim, idx)
        mn = l if mn is None else torch.minimum(mn, l)
        mx = h if mx is None else torch.maximum(mx, h)
    return mn, mx


def antiring(y: torch.Tensor, x: torch.Tensor, strength: float) -> torch.Tensor:
    """y (a resize of x) with its overshoot taken back: each output pixel
    clamped between the darkest and brightest input pixels it draws on (the
    two around it each way when enlarging, the ones it covers when
    shrinking), by `strength` (0..1), as mpv / libplacebo's antiringing.
    Halos and dark rims at edges come from sharp filters (Lanczos, the
    cubics, EWA) overshooting; in a loop they compound and eat contrast."""
    if strength <= 0:
        return y
    lo, hi = _axis_minmax(x, x, y.shape[-1], -1)
    lo, hi = _axis_minmax(lo, hi, y.shape[-2], -2)
    c = torch.minimum(torch.maximum(y, lo), hi)
    return c if strength >= 1 else y + (c - y) * strength


def gap_mask(n_in: int, n_out: int, gap: int, start: bool = False) -> list[bool]:
    """Along one axis: True for output pixels that show their input pixel,
    False for the `gap` last pixels of each input pixel's block (the first
    ones with start=True; fewer if the block is smaller: a block keeps at
    least one pixel)."""
    out = []
    for j in range(n_in):
        a, b = math.ceil(j * n_out / n_in - 1e-9), math.ceil((j + 1) * n_out / n_in - 1e-9)
        size = b - a
        g = min(gap, max(0, size - 1))
        out += [False] * g + [True] * (size - g) if start else [True] * (size - g) + [False] * g
    return out[:n_out] + [True] * max(0, n_out - len(out))


def _grid_axis(n: int, cell: int, g: int, start: bool, device=None) -> torch.Tensor:
    """Along one axis of a gaps grid: True where the picture shows; in each
    `cell` pixels the last `g` are gaps (the first with start=True)."""
    p = torch.arange(n, device=device) % cell
    return p >= g if start else p < cell - g


def grid_gaps(x: torch.Tensor, cell: int = 3, gap: int = 1, level: int = 0, lines: str = "grid",
              gap_at: str = "end") -> torch.Tensor:
    """Gaps at the frame's own size: in every `cell` pixels (from the
    top-left), the last `gap` (gap_at "start": the first) become `level`
    (0-255, a stored value)."""
    if level == "picture":   # see-through gaps over the picture's own colour
        return x
    h, w = x.shape[-2:]
    g, st = min(gap, cell - 1), gap_at == "start"
    mx = _grid_axis(w, cell, g if lines in ("grid", "columns") else 0, st, x.device)
    my = _grid_axis(h, cell, g if lines in ("grid", "rows") else 0, st, x.device)
    return torch.where(my[:, None] & mx[None, :], x, torch.full_like(x, level / 255.0))


def see_through(step: dict) -> float:
    """How see-through a gaps step's gaps are, 0 (solid) to 1 (clear):
    "transparent" true (1), false or absent (0), or a percentage."""
    t = step.get("transparent", False)
    return (1.0 if t else 0.0) if isinstance(t, bool) else float(t) / 100


def gap_alpha(step: dict, h_in: int, w_in: int, h_out: int, w_out: int) -> torch.Tensor:
    """(h_out, w_out) float: the alpha a gaps step gives, 1 where it shows a
    pixel, 1 - see_through in its gaps."""
    shown = gap_shown(step, h_in, w_in, h_out, w_out)
    return shown + (1 - shown) * (1 - see_through(step))


def gap_shown(step: dict, h_in: int, w_in: int, h_out: int, w_out: int) -> torch.Tensor:
    """(h_out, w_out) float, 1 where a gaps step shows a pixel, 0 in its gaps."""
    gap, lines = int(step.get("gap", 1)), step.get("gap_lines", "grid")
    gx, gy = (gap if lines in ("grid", "columns") else 0), (gap if lines in ("grid", "rows") else 0)
    st = step.get("gap_at", "end") == "start"
    if step.get("width") is None:
        cell = int(step.get("cell", 3))
        mx, my = _grid_axis(w_out, cell, min(gx, cell - 1), st), _grid_axis(h_out, cell, min(gy, cell - 1), st)
    else:
        mx, my = torch.tensor(gap_mask(w_in, w_out, gx, st)), torch.tensor(gap_mask(h_in, h_out, gy, st))
    return (my[:, None] & mx[None, :]).float()


def gaps(x: torch.Tensor, width: int, height: int, gap: int = 1, level: int = 0, lines: str = "grid",
         gap_at: str = "end") -> torch.Tensor:
    """The gaps method (see the module notes): pixels copied into blocks,
    `gap` pixels of `level` (0-255, a stored value) between them; level
    "picture": the gaps keep the picture's colour (see-through gaps whose
    colour is the block's, for steps after them to blend)."""
    n, c, h, w = x.shape
    cols = weights_1d(w, width, "gaps").argmax(1).to(x.device)
    rows = weights_1d(h, height, "gaps").argmax(1).to(x.device)
    y = x.index_select(-1, cols).index_select(-2, rows)
    if level == "picture":
        return y
    st = gap_at == "start"
    keep_x = gap_mask(w, width, gap if lines in ("grid", "columns") else 0, st)
    keep_y = gap_mask(h, height, gap if lines in ("grid", "rows") else 0, st)
    if all(keep_x) and all(keep_y):
        return y
    mx = torch.tensor(keep_x, device=x.device)
    my = torch.tensor(keep_y, device=x.device)
    mask = (my[:, None] & mx[None, :])
    return torch.where(mask, y, torch.full_like(y, level / 255.0))

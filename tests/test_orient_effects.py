"""What the GUI's ↻ lines claim: which steps work the same on turned or
mirrored frames (turn back the result and it matches the upright one) and
which don't. See turnEffect in web/index.html."""
import torch

from faceloop.colour import Transfer
from faceloop.engine import StepContext, _orient, apply_step
from faceloop.kernels import KernelResizer
from faceloop.sizes import Size

MX, MY = {"op": "mirror", "axis": "x"}, {"op": "mirror", "axis": "y"}
Q, H = {"op": "rotate", "angle": 90}, {"op": "rotate", "angle": 180}


def _face(h=48, w=48):
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    g = torch.Generator().manual_seed(5)
    base = torch.stack([0.5 + 0.3 * torch.sin(9 * xx + 4 * yy), 0.4 + 0.3 * yy * xx, 0.6 - 0.3 * torch.cos(7 * yy)])
    return (base + 0.06 * torch.rand(3, h, w, generator=g)).clamp(0, 1)[None]


def _diff(step, t, h=48, w=48):
    ctx = StepContext(src=Size(w, h), transfer=Transfer(), light="encoded", rounding="srgb",
                      resizer=KernelResizer(), models=None)
    ctx.colour_hold = False
    x = _face(h, w)
    ref = apply_step(x, dict(step), ctx)
    y = _orient(apply_step(_orient(x, t), dict(step), ctx), t, back=True)
    return ((y - ref).abs() * 255).mean().item()


SAME, DIFF = 0.05, 0.3   # a stray level from rounding is "the same"   # mean 8-bit levels


def test_same_either_way():
    for st in ({"op": "resize", "method": "bicubic", "width": 21}, {"op": "resize", "method": "lanczos", "width": 112},
               {"op": "resize", "method": "area", "width": 21}, {"op": "resize", "method": "nearest", "width": 96},
               {"op": "edi", "method": "scale2x", "scale": 2}, {"op": "chroma", "mode": "420", "matrix": "601"},
               {"op": "compress", "format": "gif", "colours": 32}):
        for t in (MX, MY, Q, H):
            assert _diff(st, t) < SAME, (st, t)


def test_different_way_round():
    for st in ({"op": "resize", "method": "nearest", "width": 21}, {"op": "resize", "method": "wavelet97", "width": 24},
               {"op": "edi", "method": "dcci", "scale": 2}, {"op": "compress", "format": "jpeg", "quality": 30}):
        # JPEG on a frame whose blocks happen to fall the same either way up
        # comes back the same mirrored (a DCT block flips cleanly), so give it a
        # size that isn't a whole number of blocks, as a face crop rarely is
        size = (50, 46) if st["op"] == "compress" else (48, 48)
        for t in (MX, MY, Q, H):
            # DCCI's creep is small on a smooth picture (0.08 here, 0.2 on a real face) but well above rounding
            assert _diff(st, t, *size) > (0.06 if st.get("method") == "dcci" else DIFF), (st, t)


def test_only_some_ways_round():
    c422 = {"op": "chroma", "mode": "422", "matrix": "601"}
    squash = {"op": "video", "mode": "squash", "axis": "x", "factor": 0.5, "down": "area", "up": "bicubic"}
    for st in (c422, squash):   # sideways-only: a quarter turn changes them, flips don't
        assert _diff(st, Q) > DIFF and max(_diff(st, MX), _diff(st, MY), _diff(st, H)) < SAME
    fields = {"op": "video", "mode": "fields", "field": "alternate", "rebuild": "linear"}
    assert _diff(fields, MX) < SAME and min(_diff(fields, MY), _diff(fields, Q), _diff(fields, H)) > DIFF


def test_dithers_depend_on_the_way_round():
    gif = {"op": "compress", "format": "gif", "colours": 16, "dither": True}
    rgb = {"op": "compress", "format": "palette", "set": "win16", "dither": "bayer"}
    for st in (gif, rgb):
        assert min(_diff(st, t) for t in (MX, MY, Q, H)) > DIFF / 3, st

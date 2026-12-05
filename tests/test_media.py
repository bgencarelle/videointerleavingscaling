"""More real media: codecs, fixed palettes and fax. Each must keep the picture in place and
treat every frame on its own."""
import numpy as np
import pytest
import torch

from faceloop.colour import Transfer
from faceloop.compress import PALETTE_DITHERS, PALETTES_FIXED, available, compress_frame
from faceloop.engine import StepContext, _orient, apply_step
from faceloop.kernels import KernelResizer
from faceloop.recipe import Recipe, RecipeError
from faceloop.sizes import Size


def _frame(h=96, w=72):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([np.sin(xx / 4 + yy / 7) * 110 + 128, xx * 255 / w, yy * 255 / h], -1).clip(0, 255).astype(np.uint8)


def _psnr(a, y):
    return 10 * np.log10(255 ** 2 / ((y.astype(float) - a) ** 2).mean())


def _ctx(w=72, h=96):
    c = StepContext(src=Size(w, h), transfer=Transfer(), light="encoded", rounding="srgb", resizer=KernelResizer(), models=None)
    c.hold_method = "off"
    return c


def _t(a):
    return torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255


def _square(h=96, w=72):
    x = torch.full((1, 3, h, w), 0.15)
    x[..., 30:66, 20:52] = 0.85
    return x


def _centre(t):
    """Where the bright square sits, weighted by brightness above the
    background, so ringing either side of an edge counts both ways."""
    m = (t.mean(1)[0] - 0.15).clamp(min=0)
    yy, xx = torch.meshgrid(torch.arange(m.shape[0]).float(), torch.arange(m.shape[1]).float(), indexing="ij")
    return ((m * yy).sum() / m.sum()).item(), ((m * xx).sum() / m.sum()).item()


@pytest.mark.parametrize("fmt", ["mpeg2", "mpeg4", "msmpeg4v2", "msmpeg4v3", "wmv7", "wmv8", "mjpeg", "vp8", "vp9", "av1", "avif"])
def test_codec_quality(fmt):
    if fmt not in available():
        pytest.skip(f"{fmt} not here")
    a = _frame()
    lo, hi = (compress_frame(a, {"format": fmt, "quality": q}) for q in (5, 95))
    assert _psnr(a, hi) > _psnr(a, lo) + 1


def test_wmv8_decodes():
    """Windows Media 8 needs its encoder's extradata to decode at all."""
    if "wmv8" not in available():
        pytest.skip("no wmv2 here")
    a = _frame()
    assert _psnr(a, compress_frame(a, {"format": "wmv8", "quality": 90})) > 25


def test_jpeg2000_and_apple_video():
    a = _frame()
    if "jpeg2000" in available():
        assert _psnr(a, compress_frame(a, {"format": "jpeg2000", "ratio": 5})) > \
            _psnr(a, compress_frame(a, {"format": "jpeg2000", "ratio": 200})) + 3
    if "rpza" in available():
        assert _psnr(a, compress_frame(a, {"format": "rpza"})) > _psnr(a, compress_frame(a, {"format": "rpza", "threshold": 24}))


def test_av1_small_frames():
    if "av1" not in available():
        pytest.skip("no AV1 here")
    a = _frame(40, 30)
    assert compress_frame(a, {"format": "av1", "quality": 50}).shape == a.shape


@pytest.mark.parametrize("pal", list(PALETTES_FIXED))
def test_fixed_palettes(pal):
    a = _frame()
    if "palette" not in available():
        pytest.skip("no ffmpeg paletteuse")
    cols = {tuple(c) for c in PALETTES_FIXED[pal]}
    outs = {d: compress_frame(a, {"format": "palette", "set": pal, "dither": d}) for d in PALETTE_DITHERS}
    for y in outs.values():                                    # only the palette's own colours
        assert {tuple(c) for c in y.reshape(-1, 3)} <= cols
    assert not np.array_equal(outs["floyd_steinberg"], outs["none"])
    assert not np.array_equal(outs["bayer"], outs["floyd_steinberg"])


def test_websafe_and_mac_palettes_exact():
    web = {tuple(c) for c in PALETTES_FIXED["websafe"]}
    assert len(web) == 216 and (51, 102, 153) in web
    mac = PALETTES_FIXED["mac8"]
    assert len(mac) == 256 and len(set(mac)) == 256 and mac[0] == (255, 255, 255) and mac[-1] == (0, 0, 0)
    assert len(PALETTES_FIXED["win20"]) == 20 and len(PALETTES_FIXED["cga"]) == 4


def test_fax():
    if "fax" not in available():
        pytest.skip("no libtiff")
    from faceloop.compress import fax_size
    # a quarter of the page's 1728 dots across; standard rows are 98 per inch to 204 dots, fine 196
    assert fax_size(810, 1080, {}) == (432, 277)
    assert fax_size(810, 1080, {"resolution": "fine", "page": 0.5}) == (864, 1107)
    ctx = _ctx()
    x = _t(_frame())
    for st in ({"op": "compress", "format": "fax"}, {"op": "compress", "format": "fax", "mode": "text", "page": 0.05}):
        y = apply_step(x, dict(st), ctx)
        assert y.shape == x.shape
        assert set(torch.unique((y * 255).round()).tolist()) <= {0.0, 255.0}   # black and white only
    with pytest.raises(RecipeError):
        _recipe({"op": "compress", "format": "fax", "at": {"percent": 50}}).validate()


@pytest.mark.parametrize("st", [
    {"op": "compress", "format": "palette", "set": "ega"}, {"op": "compress", "format": "rgb16"},
    {"op": "enhance"}, {"op": "enhance", "mode": "gblur", "sigma": 2}, {"op": "enhance", "mode": "cas"}, {"op": "compress", "format": "fax", "mode": "text"},
    {"op": "compress", "format": "mpeg2", "quality": 20}, {"op": "compress", "format": "jpeg2000", "ratio": 20},
])
def test_picture_stays_put(st):
    if st.get("format") and st["format"] not in available():
        pytest.skip("not here")
    x = _square()
    y = apply_step(x, dict(st), _ctx())
    cy, cx = _centre(y)
    assert abs(cy - 47.5) < 0.1 and abs(cx - 35.5) < 0.1


@pytest.mark.parametrize("st", [
    {"format": "webp", "quality": 30}, {"format": "h264", "quality": 30}, {"format": "mpeg1", "quality": 30},
    {"format": "jpeg", "quality": 20}, {"format": "vp8", "quality": 30}, {"format": "jpeg2000", "ratio": 30},
])
def test_no_drift_over_cycles(st):
    """Fed back into itself, a codec that predicts from above and to the left
    walks the picture down-right a little each pass. The turned-over odd
    cycles and the back-and-forth grid keep it in place: before them WebP
    walked 3.5 px in 32 cycles, H.264 1.2 and VP8 3.7. A hard-edged square
    wobbles a few tenths as the grid moves, so the margin is wider than that."""
    if st["format"] not in available():
        pytest.skip("not here")
    ctx = _ctx()
    y = _square()
    for c in range(1, 33):
        ctx.cycle = c
        y = apply_step(y, {"op": "compress", **st}, ctx)
    cy, cx = _centre(y)
    assert abs(cy - 47.5) < 0.75 and abs(cx - 35.5) < 0.75, (cy, cx)


def _diff(st, t):
    ctx = _ctx()
    x = _t(_frame())
    ref = apply_step(x, dict(st), ctx)
    return ((_orient(apply_step(_orient(x, t), dict(st), ctx), t, back=True) - ref).abs() * 255).mean().item()


def test_the_way_round():
    q, mx = {"op": "rotate", "angle": 90}, {"op": "mirror", "axis": "x"}
    assert _diff({"op": "compress", "format": "palette", "dither": "none"}, q) < 0.05
    assert _diff({"op": "compress", "format": "palette"}, mx) > 0.3
    assert _diff({"op": "compress", "format": "palette", "dither": "bayer"}, mx) > 0.3


def _recipe(step):
    return Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 32}], "finish": [],
                             "cycles": {"A": [step, {"op": "resize", "method": "bicubic", "width": "loop"}]},
                             "pattern": ["A"], "iterations": 2, "save_every": 2})


def test_recipe_checks_and_names():
    names = {
        "palwebsafe": {"op": "compress", "format": "palette"}, "palegabayer3": {"op": "compress", "format": "palette", "set": "ega", "dither": "bayer", "bayer_scale": 3},
        "palcgaatkinson": {"op": "compress", "format": "palette", "set": "cga", "dither": "atkinson"},
        "fax0p25": {"op": "compress", "format": "fax"}, "m2v30": {"op": "compress", "format": "mpeg2", "quality": 30},
        "mp4330": {"op": "compress", "format": "msmpeg4v3", "quality": 30}, "jp2r40": {"op": "compress", "format": "jpeg2000", "ratio": 40},
        "rpzat8": {"op": "compress", "format": "rpza", "threshold": 8},
    }
    for want, st in names.items():
        assert want in _recipe(st).slug(), (want, _recipe(st).slug())
    for bad in ({"op": "compress", "format": "palette", "dither": "atkinsn"}, {"op": "compress", "format": "palette", "bayer_scale": 2},
                {"op": "compress", "format": "rgb16", "depth": "444"},
                {"op": "compress", "format": "palette", "set": "amiga"}, {"op": "compress", "format": "fax", "page": 2},
                {"op": "compress", "format": "jpeg2000", "ratio": 1}, {"op": "compress", "format": "rpza", "threshold": 40},
                {"op": "compress", "format": "mpeg2", "quality": 0}):
        with pytest.raises(RecipeError):
            _recipe(bad).validate()


def test_colour_hold_leaves_colour_steps_alone():
    """A cycle ending on a palette, fax, GIF or 16-bit colour isn't held
    (it would get colours back it doesn't have); other cycles are."""
    x = _t(_frame(192, 144))

    def run(st, hold, method="curves"):
        c = _ctx(144, 192)
        c.hold_method, c.cycle = (method if hold else "off"), 1
        from faceloop.engine import run_cycle
        return run_cycle(x, [dict(st)], c)
    for st in ({"op": "compress", "format": "palette", "set": "cga"},
               {"op": "compress", "format": "fax"}, {"op": "compress", "format": "rgb16"},
               {"op": "compress", "format": "gif", "colours": 16}):
        for method in ("classic", "curves", "grey", "grayworld"):
            assert torch.equal(run(st, True, method), run(st, False)), (st, method)
    pal = run({"op": "compress", "format": "palette", "set": "cga"}, True)
    assert len(torch.unique((pal * 255).round().reshape(3, -1).T, dim=0)) <= 4
    assert not torch.equal(run({"op": "compress", "format": "jpeg", "quality": 20}, True),
                           run({"op": "compress", "format": "jpeg", "quality": 20}, False))
    r = Recipe.from_dict({"lead_in": [], "finish": [], "cycles": {"A": [{"op": "compress", "format": "fax"}]}, "pattern": ["A"],
                          "iterations": 2, "save_every": 2})
    assert not r.holds_colour()


def test_taken_out_steps_become_their_nearest_tool():
    """Recipes saved with steps since taken out load with the nearest
    existing-tool match, or without the step if there is none."""
    from faceloop.recipe import to_existing_tools
    assert to_existing_tools([{"op": "levels"}, {"op": "composite"}, {"op": "sensor", "method": "vng"}]) == []
    assert to_existing_tools([{"op": "compress", "format": "palette", "dither": "ordered", "set": "ega"}]) == \
        [{"op": "compress", "format": "palette", "dither": "bayer", "set": "ega"}]
    assert to_existing_tools([{"op": "compress", "format": "palette", "dither": "fs"}]) == [{"op": "compress", "format": "palette"}]
    assert to_existing_tools([{"op": "compress", "format": "rgb16", "dither": "ordered"}]) == [{"op": "compress", "format": "rgb16"}]
    r = Recipe.from_dict({"lead_in": [], "finish": [], "pattern": ["A"], "iterations": 2, "save_every": 2,
                          "cycles": {"A": [{"op": "levels"}, {"op": "compress", "format": "rgb16", "dither": "ordered"},
                                           {"op": "resize", "method": "bicubic", "width": "loop"}]}})
    r.validate()
    assert [st["op"] for st in r.cycles["A"]] == ["compress", "resize"]

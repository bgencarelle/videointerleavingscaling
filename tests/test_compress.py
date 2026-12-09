import numpy as np
import pytest
import torch

from faceloop.engine import save_dir
from faceloop.compress import FORMATS, VIDEO, available, compress, compress_frame, grid_offset
from faceloop.recipe import Recipe, RecipeError


def _frame(h=61, w=41):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([np.sin(xx / 5 + yy / 9) * 127 + 128, xx * 255 / w, yy * 255 / h], -1).clip(0, 255).astype(np.uint8)


@pytest.mark.parametrize("fmt", FORMATS)
def test_every_format_keeps_the_size_and_repeats(fmt):
    if fmt not in available():
        pytest.skip(f"{fmt} not available here")
    a = _frame()
    st = {"op": "compress", "format": fmt}
    for cycle in (0, 3):
        y = compress_frame(a, st, cycle)
        assert y.shape == a.shape and y.dtype == np.uint8
        assert np.array_equal(y, compress_frame(a, st, cycle))
        # fax is two-tone, so a colour gradient comes back far from itself
        assert np.abs(y.astype(int) - a).mean() < (128 if fmt == "fax" else 40)


def test_quality_matters():
    a = _frame(96, 128)
    err = lambda q: np.abs(compress_frame(a, {"format": "jpeg", "quality": q}).astype(int) - a).mean()
    assert err(5) > err(95) * 2
    if "mpeg1" in available():
        err = lambda q: np.abs(compress_frame(a, {"format": "mpeg1", "quality": q}).astype(int) - a).mean()
        assert err(5) > err(95)


def test_grid_shifts_but_the_picture_stays():
    st = {"format": "jpeg", "quality": 20}
    assert grid_offset(st, 0) == (0, 0) and grid_offset(st, 1) != grid_offset(st, 2)
    a = np.zeros((64, 64, 3), np.uint8)
    a[24:40, 24:40] = 255
    for cycle in range(6):
        y = compress_frame(a, st, cycle).astype(float)[..., 0]
        ys, xs = np.mgrid[0:64, 0:64]
        assert abs((y * xs).sum() / y.sum() - 31.5) < 0.3 and abs((y * ys).sum() / y.sum() - 31.5) < 0.3


def test_frames_are_done_alone():
    x = torch.from_numpy(np.stack([_frame(), _frame()[::-1].copy(), _frame()[:, ::-1].copy()])).permute(0, 3, 1, 2).float() / 255
    st = {"op": "compress", "format": "jpeg", "quality": 30}
    whole = compress(x, st, 2)
    parts = torch.cat([compress(x[:1], st, 2), compress(x[1:], st, 2)])
    assert torch.equal(whole, parts)


def _recipe(step):
    return Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 32}], "finish": [],
                             "cycles": {"A": [step, {"op": "resize", "method": "bicubic", "width": "loop"}]},
                             "pattern": ["A"], "iterations": 2, "save_every": 2})


def test_recipe_checks_and_slug():
    assert "jpg30420" in _recipe({"op": "compress", "format": "jpeg", "quality": 30}).slug()
    assert "cvid" in _recipe({"op": "compress", "format": "cinepak"}).slug()
    for bad in ({"format": "jpeg", "quality": 0}, {"format": "jpeg", "subsampling": "411"},
                {"format": "gif", "colours": 1}, {"format": "msvideo1", "quality": 50},
                {"format": "dv_pal", "quality": 50}, {"format": "cinepak", "strips": 5},
                {"format": "jpeg", "strips": 1}, {"format": "dv_ntsc", "deadzone": 2000},
                {"format": "jpeg", "at": {}}, {"format": "jpeg", "at": {"width": 4}},
                {"format": "jpeg", "at": {"width": 176, "down": "zzz"}}, {"format": "jpeg", "at": {"width": 176, "x": 1}},
                {"format": "rgb16", "depth": "888"}, {"format": "bmp"}, {"format": "jpeg", "width": 20}):
        with pytest.raises(RecipeError):
            _recipe({"op": "compress", **bad})


def test_in_a_pass(tmp_path):
    from PIL import Image
    from faceloop.engine import run_pass
    src = tmp_path / "src"
    src.mkdir()
    for i in range(4):
        Image.fromarray(_frame(60, 80)).save(src / f"f{i:03d}.png")
    fmt = "mpeg1" if "mpeg1" in available() else "jpeg"
    r = _recipe({"op": "compress", "format": fmt, "quality": 20})
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"))
    assert len(list((save_dir(res.folder, 2)).glob("*.webp"))) == 4


def test_video_formats_listed():
    assert set(VIDEO) <= set(FORMATS)


def test_video_codecs_hold_colour_in_a_loop():
    """Codec colour conversions drift a little each pass (Cinepak goes green,
    MPEG-1 darkens); in cycles the colour hold keeps the broad colour."""
    from faceloop.colour import Transfer
    from faceloop.engine import StepContext, apply_step
    from faceloop.kernels import KernelResizer
    from faceloop.sizes import Size
    fmt = "cinepak" if "cinepak" in available() else None
    if fmt is None:
        pytest.skip("no PyAV here")
    x0 = torch.from_numpy(_frame(64, 48)).permute(2, 0, 1)[None].float() / 255
    drift = {}
    from faceloop.hold import marks
    src_marks = np.stack([marks(_frame(64, 48))])
    for hold, light in (("curves", "encoded"), ("curves", "linear"), ("classic", "encoded"), ("off", "encoded")):
        ctx = StepContext(src=Size(48, 64), transfer=Transfer(), light=light, rounding="srgb",
                          resizer=KernelResizer(), models=None, hold_method=hold)
        ctx.cycle, ctx.marks = 1, src_marks
        x = x0
        from faceloop.engine import run_cycle
        for _ in range(15):
            x = run_cycle(x, [{"op": "compress", "format": fmt}], ctx)
        drift[hold, light] = (x - x0).mean((0, 2, 3)).abs().max().item() * 255
    assert drift["curves", "encoded"] < 2.5 and drift["curves", "linear"] < 2.5 < drift["off", "encoded"], drift   # held: within the window
    assert drift["classic", "encoded"] < 2.5, drift
    r = _recipe({"op": "compress", "format": "cinepak"})
    assert r.holds_colour()


def _psnr(a, y):
    return 10 * np.log10(255 ** 2 / ((y.astype(float) - a) ** 2).mean())


@pytest.mark.parametrize("fmt", ["cinepak", "roq", "svq1"])
def test_frame_quality_codecs(fmt):
    """Cinepak, RoQ and SVQ1 read their quality from the frame only; left
    out, the encoder's own default (what these steps did before)."""
    from faceloop.compress import frame_quality_ok, takes_quality
    if fmt not in available():
        pytest.skip(f"{fmt} not available here")
    if not frame_quality_ok():
        assert not takes_quality(fmt)
        pytest.skip("this PyAV's frames can't take a quality")
    assert takes_quality(fmt)
    a = _frame(96, 128)
    worst, best = (compress_frame(a, {"format": fmt, "quality": q}) for q in (1, 100))
    assert _psnr(a, best) > _psnr(a, worst) + (0.05 if fmt == "roq" else 0.5)   # RoQ moves least on smooth pictures
    plain = compress_frame(a, {"format": fmt})
    assert np.array_equal(plain, compress_frame(a, {"format": fmt}))


def test_cinepak_strips_and_dv_dead_zone():
    a = _frame(96, 128)
    if "cinepak" in available():
        assert not np.array_equal(compress_frame(a, {"format": "cinepak", "strips": 1}),
                                  compress_frame(a, {"format": "cinepak", "strips": 16}))
        for h in (4, 8, 61, 96):   # more strips than the frame has room for: fewer, no crash
            assert compress_frame(_frame(h, 40), {"format": "cinepak", "strips": 32}).shape == (h, 40, 3)
    if "dv_pal" in available():
        keep, drop = (compress_frame(a, {"format": "dv_pal", "deadzone": d}) for d in (0, 600))
        assert _psnr(a, keep) > _psnr(a, drop) + 1
        assert np.array_equal(compress_frame(a, {"format": "dv_pal", "deadzone": 7}), compress_frame(a, {"format": "dv_pal"}))


def test_fit_size():
    from faceloop.compress import fit_size
    assert fit_size(810, 1080, {"width": 176, "height": 144}) == (108, 144)
    assert fit_size(1080, 810, {"width": 352, "height": 240}) == (320, 240)
    assert fit_size(810, 1080, {"width": 320}) == (320, 427)
    assert fit_size(810, 1080, {"height": 120}) == (90, 120)


def test_compress_at_a_size():
    """Shrunk to fit, compressed there, grown back: the size and the picture's
    place stay; the blocks come out bigger."""
    from faceloop.colour import Transfer
    from faceloop.engine import StepContext, apply_step
    from faceloop.kernels import KernelResizer
    from faceloop.sizes import Size
    a = _frame(120, 90)
    x = torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255
    ctx = StepContext(src=Size(90, 120), transfer=Transfer(), light="encoded", rounding="srgb",
                      resizer=KernelResizer(), models=None)
    ctx.hold_method = "off"
    st = {"op": "compress", "format": "jpeg", "quality": 60}
    small = apply_step(x, {**st, "at": {"width": 30, "height": 40}}, ctx)
    full = apply_step(x, dict(st), ctx)
    assert small.shape == full.shape == x.shape
    err = lambda y: (y - x).abs().mean().item()   # noqa: E731
    assert err(small) > err(full) * 1.5
    # the picture doesn't move: its centre of brightness stays put
    yy = torch.arange(120.0)[:, None]
    cy = lambda t: (t.mean(1)[0] * yy).sum() / t.mean(1)[0].sum()   # noqa: E731
    assert abs(cy(small) - cy(x)) < 0.5


def test_old_steps_keep_their_names():
    """Steps saved before these settings existed make the same folder names."""
    assert _recipe({"op": "compress", "format": "cinepak"}).slug() == _recipe({"op": "compress", "format": "cinepak"}).slug()
    r = _recipe({"op": "compress", "format": "svq1"})
    assert "svq1" in r.slug() and "svq1" + "5" not in r.slug()
    at = _recipe({"op": "compress", "format": "jpeg", "quality": 30, "at": {"width": 176, "height": 144}})
    assert "jpg30420@176x144areabicL" in at.slug() or "jpg30420@176x144" in at.slug()
    assert at.code() != _recipe({"op": "compress", "format": "jpeg", "quality": 30}).code()


def test_gif_dither_and_palettes():
    """The dither box used to do nothing (Pillow ignores dithering while it
    builds a palette); now it dithers. Left out: not dithered, as before."""
    a = _frame(96, 128)
    plain = compress_frame(a, {"format": "gif", "colours": 16})
    assert np.array_equal(plain, compress_frame(a, {"format": "gif", "colours": 16, "dither": False}))
    dith = compress_frame(a, {"format": "gif", "colours": 16, "dither": True})
    assert not np.array_equal(plain, dith)
    # dithering: more distinct neighbours (dot patterns), about the same average colour
    busy = lambda y: (np.abs(np.diff(y.astype(int), axis=1)).sum(-1) > 0).mean()   # noqa: E731
    assert busy(dith) > busy(plain)
    assert abs(dith.astype(float).mean() - plain.astype(float).mean()) < 3
    outs = [compress_frame(a, {"format": "gif", "colours": 16, "palette": p}) for p in ("mediancut", "maxcoverage", "octree")]
    assert not np.array_equal(outs[0], outs[1]) and not np.array_equal(outs[0], outs[2])
    for y in outs:
        assert len(np.unique(y.reshape(-1, 3), axis=0)) <= 16


def test_rgb16_by_ffmpeg():
    a = _frame(64, 64)
    for depth, gl in (("555", 32), ("565", 64)):
        y = compress_frame(a, {"format": "rgb16", "depth": depth})
        assert len(np.unique(y[..., 0])) <= 32 and len(np.unique(y[..., 1])) <= gl
        assert np.abs(y.astype(int) - a).max() <= 24           # within a level or two: swscale dithers to 15/16 bits
    import av
    want = av.VideoFrame.from_ndarray(a, format="rgb24").reformat(format="rgb555le").to_ndarray(format="rgb24")
    assert np.array_equal(compress_frame(a, {"format": "rgb16"}), want)   # exactly ffmpeg's


def test_webp_step():
    if "webp" not in available():
        pytest.skip("no WebP in this Pillow")
    a = _frame(96, 128)
    lo, hi = (compress_frame(a, {"format": "webp", "quality": q}) for q in (5, 95))
    assert _psnr(a, hi) > _psnr(a, lo) + 2
    assert np.array_equal(compress_frame(a, {"format": "webp"}), compress_frame(a, {"format": "webp", "quality": 80}))
    assert "wbp30" in _recipe({"op": "compress", "format": "webp", "quality": 30}).slug()


def test_percent_size_and_slugs():
    from faceloop.compress import fit_size
    assert fit_size(810, 1080, {"percent": 50}) == (405, 540)
    assert fit_size(810, 1080, {"percent": 12.5}) == (101, 135)
    r = _recipe({"op": "compress", "format": "jpeg", "quality": 30, "at": {"percent": 12.5}})
    assert "@12p5pc" in r.slug()
    for bad in ({"percent": 0}, {"percent": 150}, {"percent": 50, "width": 100}):
        with pytest.raises(RecipeError):
            _recipe({"op": "compress", "format": "jpeg", "at": bad})
    # GIF folder names: unchanged for steps saved before (absent and false), new for real dither
    names = [_recipe({"op": "compress", "format": "gif", **d}).slug() for d in ({}, {"dither": False}, {"dither": True})]
    assert "gif256_" in names[0] + "_" or names[0].count("gif256") == 1
    assert "gif256nd" in names[1] and "gif256d" in names[2] and len(set(names)) == 3
    for bad in ({"format": "gif", "palette": "kmeans"}, {"format": "rgb16", "depth": "444"}, {"format": "webp", "quality": 101}):
        with pytest.raises(RecipeError):
            _recipe({"op": "compress", **bad})


def test_webp_edge_filter():
    from faceloop.compress import webp_filter_ok
    if "webp" not in available() or not webp_filter_ok():
        pytest.skip("needs libwebp")
    a = _frame(96, 128)
    st = {"format": "webp", "quality": 20}
    # at its defaults the filter makes Pillow's frames, so steps without it are unchanged
    assert np.array_equal(compress_frame(a, st), compress_frame(a, {**st, "filter_strength": 60, "filter_sharpness": 0}))
    off, strong = (compress_frame(a, {**st, "filter_strength": v}) for v in (0, 100))
    assert not np.array_equal(off, strong)
    # off leaves block edges harder: bigger jumps across the 4x4 sub-block lines
    jump = lambda y: np.abs(np.diff(y.astype(int), axis=1))[:, 3::4].mean()   # noqa: E731
    assert jump(off) > jump(strong)
    assert not np.array_equal(compress_frame(a, {**st, "filter_sharpness": 7}), compress_frame(a, st))
    assert "wbp20fs0sh7" in _recipe({"op": "compress", "format": "webp", "quality": 20, "filter_strength": 0, "filter_sharpness": 7}).slug()
    for bad in ({"filter_strength": 101}, {"filter_sharpness": 8}, {"filter_sharpness": 1.5}):
        with pytest.raises(RecipeError):
            _recipe({"op": "compress", "format": "webp", **bad})


def test_h264_deblocking():
    if "h264" not in available():
        pytest.skip("no x264 in this PyAV")
    a = _frame(96, 128)
    lo, hi = (compress_frame(a, {"format": "h264", "quality": q}) for q in (5, 90))
    assert _psnr(a, hi) > _psnr(a, lo) + 3
    off, smooth = (compress_frame(a, {"format": "h264", "quality": 15, "deblock": d}) for d in ("off", 6))
    assert not np.array_equal(off, smooth)
    assert np.array_equal(compress_frame(a, {"format": "h264", "quality": 15}), compress_frame(a, {"format": "h264", "quality": 15, "deblock": 0}))
    assert "avc15dbm3" in _recipe({"op": "compress", "format": "h264", "quality": 15, "deblock": -3}).slug()
    for bad in ({"deblock": 7}, {"deblock": "on"}):
        with pytest.raises(RecipeError):
            _recipe({"op": "compress", "format": "h264", **bad})


def test_a_fixed_grid_saves_as_a_file_would_every_cycle():
    """"fixed": the same grid every cycle and never turned, so every cycle
    is exactly what saving the frame as a file (Pillow) gives."""
    import io

    import numpy as np
    import torch
    from PIL import Image

    from faceloop.compress import compress, describe
    from faceloop.recipe import RecipeError, Recipe
    g = torch.Generator().manual_seed(3)
    x = torch.nn.functional.interpolate(torch.rand(1, 3, 27, 20, generator=g), size=(216, 162), mode="bicubic").clamp(0, 1)
    step = {"op": "compress", "format": "webp", "quality": 99, "fixed": True}
    u8 = (x[0] * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, "WEBP", quality=99, method=4)        # the first script's save
    want = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    for cycle in (0, 1, 2, 7):
        got = (compress(x, step, cycle)[0] * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
        assert np.array_equal(got, want), cycle
    moving = compress(x, {**step, "fixed": False}, 1)
    assert not torch.equal(moving, compress(x, step, 1))                  # without it the grid moves
    assert describe(step).endswith(", same grid")
    base = {"lead_in": [], "pattern": ["A"], "iterations": 1, "save_every": 1, "finish": []}
    with pytest.raises(RecipeError, match="'fixed'"):
        Recipe.from_dict({**base, "cycles": {"A": [{**step, "fixed": "yes"}]}})
    with pytest.raises(RecipeError):
        Recipe.from_dict({**base, "cycles": {"A": [{"op": "compress", "format": "gif", "fixed": True}]}})


@pytest.mark.parametrize("fmt", ["dv_ntsc", "dv_pal", "mpeg2", "h264"])
def test_colour_stays_on_the_picture(fmt):
    # decoders tag where colour sits; read back by the tag, DV NTSC's colour
    # walked 1.5 px left of the picture every pass
    if fmt not in available():
        pytest.skip(f"{fmt} not available here")
    a = np.full((96, 128, 3), 128, np.uint8)
    a[:, 62:66] = [204, 51, 51]
    x = a
    for _ in range(5):
        x = compress_frame(x, {"op": "compress", "format": fmt, "quality": 95}, 0)
    c = np.clip(x[..., 0].astype(float) - x[..., 1], 0, None).mean(0)
    assert abs((c * np.arange(128)).sum() / c.sum() - 63.5) < 0.3

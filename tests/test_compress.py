import numpy as np
import pytest
import torch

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
        assert np.abs(y.astype(int) - a).mean() < 40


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
                {"format": "gif", "colours": 1}, {"format": "cinepak", "quality": 50},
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
    assert len(list((res.folder / "c0002").glob("*.webp"))) == 4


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
    for hold, light in ((True, "encoded"), (True, "linear"), (False, "encoded")):
        ctx = StepContext(src=Size(48, 64), transfer=Transfer(), light=light, rounding="srgb",
                          resizer=KernelResizer(), models=None, colour_hold=hold)
        ctx.cycle = 1
        x = x0
        for _ in range(15):
            x = apply_step(x, {"op": "compress", "format": fmt}, ctx)
        drift[hold, light] = (x - x0).mean((0, 2, 3)).abs().max().item() * 255
    assert drift[True, "encoded"] < 1.5 and drift[True, "linear"] < 1.5 < drift[False, "encoded"]
    r = _recipe({"op": "compress", "format": "cinepak"})
    assert r.holds_colour()

"""Cut and stretch (op "slice"): bands cut out and the rest stretched back to
the size it was, in one go (kernels.slice_weights)."""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import faceloop.engine as E
from faceloop.colour import Transfer
from faceloop.kernels import KernelResizer, slice_kept, slice_weights
from faceloop.recipe import Recipe, RecipeError, _ident_step, _step_slug, unheld
from faceloop.sizes import Size

H, W = 24, 40


def _ctx():
    return E.StepContext(src=Size(W, H), transfer=Transfer(), light="encoded", rounding="srgb",
                         resizer=KernelResizer(), models=None, hold_method="off")


def _x(c=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, c, H, W, generator=g).mul(255).round().div(255)


def test_which_lines_stay():
    assert slice_kept(12, 2, 1, 2, "first", 0) == [0, 1, 4, 5, 8, 9]
    assert slice_kept(12, 2, 1, 2, "last", 0) == [2, 3, 6, 7, 10, 11]
    assert slice_kept(12, 2, 1, 2, "first", 1) == [0, 3, 4, 7, 8, 11]       # the grid moved one line
    assert slice_kept(12, 1, 2, 3, "first", 0) == [0, 3, 6, 9]              # 2 of every 3 go
    assert slice_kept(3, 8, 1, 2, "first", 8) == [0, 1, 2]                  # nothing would stay: all of it


@pytest.mark.parametrize("stretch", ["nearest", "bilinear", "lanczos"])
def test_the_same_as_cutting_then_resizing_in_one_go(stretch):
    """Blended seams: what the script's np.delete then a resize back gives
    (without its 8-bit rounding in between)."""
    x = _x()
    kept = slice_kept(W, 4, 1, 2, "first", 0)
    want = KernelResizer().resize(x[..., kept], W, H, stretch)
    got = KernelResizer().cut_stretch(x, {"lines": "columns", "band": 4, "stretch": stretch})
    assert got.shape == x.shape and torch.allclose(got, want, atol=1e-5)
    rows = KernelResizer().cut_stretch(x, {"lines": "rows", "band": 4, "stretch": stretch})
    assert torch.allclose(rows, KernelResizer().resize(x[..., slice_kept(H, 4, 1, 2, "first", 0), :], W, H, stretch),
                          atol=1e-5)


def test_clean_seams_keep_the_pieces_apart():
    x = torch.zeros(1, 1, 4, 32)
    for j in slice_kept(32, 4, 1, 2, "first", 0)[4::8]:   # every other kept band white
        x[..., j:j + 4] = 1
    blend = KernelResizer().cut_stretch(x, {"band": 4, "stretch": "lanczos"})
    clean = KernelResizer().cut_stretch(x, {"band": 4, "stretch": "lanczos", "seams": "clean"})
    vals = set(clean.round(decimals=5).unique().tolist())
    assert vals == {0.0, 1.0}                              # nothing blended across a cut
    assert ((blend > 0.01) & (blend < 0.99)).any() and (blend < 0).any()   # soft joins, ringing
    for w in (slice_weights(32, 4, 1, 2, "first", 0, "lanczos", s) for s in ("blend", "clean")):
        assert torch.allclose(w.sum(1), torch.ones(32, dtype=torch.float64))   # no colour added or lost


def test_a_step_keeps_the_size_and_the_alpha_follows():
    ctx = _ctx()
    x = _x(4)
    x[:, 3] = (x[:, 3] > 0.5).float()
    st = {"op": "slice", "lines": "both", "band": 3, "stretch": "nearest"}
    y = E.apply_step(x.clone(), st, ctx)
    assert y.shape == x.shape
    cols, rows = slice_weights(W, 3, 1, 2, "first", 0, "nearest").argmax(1), slice_weights(H, 3, 1, 2, "first", 0, "nearest").argmax(1)
    assert torch.equal(y[:, 3], x[:, 3][:, rows][:, :, cols])    # the alpha cut and stretched with the picture
    assert E.step_size(st, Size(W, H), Size(W, H), None, lambda s: None)[0] == Size(W, H)


def test_the_recipe():
    ok = {"op": "slice", "lines": "rows", "band": 6, "cut": 2, "of": 3, "keep": "last", "shift": 2,
          "stretch": "bicubic", "seams": "clean"}
    base = {"lead_in": [], "finish": [], "pattern": ["A"], "cycles": {"A": [ok]}, "iterations": 2, "save_every": 1}
    Recipe.from_dict(base)
    for bad in ({"cut": 3}, {"band": 0}, {"lines": "diagonal"}, {"stretch": "area"}, {"width": 20}, {"seams": "x"}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "cycles": {"A": [{**ok, **bad}]}})
    assert _step_slug(ok) == "cut6r2o3Ls2bicC" and _step_slug({"op": "slice"}) == "cut8c"
    assert _ident_step({"op": "slice", "band": 8, "lines": "columns", "keep": "first"}) == {"op": "slice"}
    assert unheld(ok)
    assert "cut 2 of 3 bands of 6 rows" in E._describe_step(ok)


def _src(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(d / "f0.png")
    return d


def test_a_sweep_over_the_run(tmp_path):
    """The band width ramps from 8 lines to 1 over the cycles: the script's
    sweep, inside one pass."""
    st = {"op": "slice", "band": 8, "ramp": {"band": {"to": 1, "cycles": 3}}}
    r = Recipe.from_dict({"lead_in": [], "finish": [], "pattern": ["A"], "cycles": {"A": [st]}, "iterations": 3,
                          "save_every": 1, "hold_method": "source", "output": {"format": "png"}})
    res = E.run_pass(r, _src(tmp_path), tmp_path / "o", device=torch.device("cpu"))
    saves = sorted(p for p in Path(res.folder).iterdir() if p.is_dir() and "_c0" in p.name)
    assert len(saves) == 3
    with Image.open(tmp_path / "src" / "f0.png") as im:
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255
    for n, band in enumerate((8, 4, 1)):   # 8, half way, 1
        x = (KernelResizer().cut_stretch(x, {"band": band}).clamp(0, 1) * 255).round() / 255
        with Image.open(saves[n] / "f0.png") as im:
            got = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255
        assert torch.equal(got, x), band       # the hold left it alone

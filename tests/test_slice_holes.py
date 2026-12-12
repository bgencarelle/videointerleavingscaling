"""Cut & stretch, left as holes (fill "holes"): the same band grid, the cut
bands blanked where they are instead of stretched over."""
import pytest
import torch

import faceloop.engine as E
from faceloop.kernels import slice_kept, slice_shown
from faceloop.recipe import Recipe, RecipeError, _ident_step, _step_slug, slice_text
from tests.test_slice import H, W, _ctx, _x


def _recipe(step):
    return Recipe.from_dict({"lead_in": [], "finish": [], "pattern": ["A"], "iterations": 1, "save_every": 1,
                             "cycles": {"A": [step]}})


def test_the_holes_are_the_cut_bands():
    st = {"op": "slice", "fill": "holes", "band": 4, "level": 255}
    x = _x()
    y = E.apply_step(x, st, _ctx())
    kept = slice_kept(W, 4, 1, 2, "first", 0)
    cut = [j for j in range(W) if j not in kept]
    assert torch.equal(y[..., kept], x[..., kept]) and bool((y[..., cut] == 1).all())
    both = slice_shown({**st, "lines": "both"}, H, W)
    assert both.sum() == len(kept) * len(slice_kept(H, 4, 1, 2, "first", 0))


def test_see_through_holes_make_alpha():
    st = {"op": "slice", "fill": "holes", "band": 2, "lines": "rows", "level": "picture", "transparent": 50}
    x = _x()
    assert E.makes_alpha(st) and _recipe(st).makes_alpha()
    y = E.apply_step(x, st, _ctx())
    assert y.shape[1] == 4 and torch.equal(y[:, :3], x)
    kept = slice_kept(H, 2, 1, 2, "first", 0)
    cut = [j for j in range(H) if j not in kept]
    assert bool((y[:, 3, kept] == 1).all()) and bool(((y[:, 3, cut] - 128 / 255).abs() < 1 / 255).all())
    # an alpha already there goes on as it was where the picture shows (not cut and stretched)
    a = torch.rand(1, 1, H, W).mul(255).round().div(255)
    z = E.apply_step(torch.cat([x, a], 1), {**st, "transparent": True}, _ctx())
    assert torch.equal(z[:, 3:, kept], a[:, :, kept]) and bool((z[:, 3, cut] == 0).all())


def test_checks_slug_and_ident():
    with pytest.raises(RecipeError, match="see-through"):
        _recipe({"op": "slice", "fill": "holes", "level": "picture"})
    with pytest.raises(RecipeError, match="for holes"):
        _recipe({"op": "slice", "level": 3})
    with pytest.raises(RecipeError, match="level"):
        _recipe({"op": "slice", "fill": "holes", "level": 300})
    with pytest.raises(RecipeError):
        _recipe({"op": "slice", "fill": "gone"})
    st = {"op": "slice", "fill": "holes", "band": 4, "level": 0, "stretch": "nearest"}
    assert _ident_step(st) == {"op": "slice", "fill": "holes", "band": 4}    # the stretch isn't used
    assert _ident_step({"op": "slice", "band": 4, "transparent": False}) == {"op": "slice", "band": 4}
    assert _step_slug({"op": "slice", "fill": "holes", "band": 8}) == "cut8cH"
    assert _step_slug({"op": "slice", "fill": "holes", "band": 8, "level": "picture", "transparent": 50}) == "cut8cHvPt50"
    assert _step_slug({"op": "slice", "band": 8}) == "cut8c"
    assert "left as holes of black" in slice_text({"op": "slice", "fill": "holes"})


def test_a_pass_with_holes(tmp_path):
    from PIL import Image
    d = tmp_path / "src"
    d.mkdir()
    for i in range(2):
        Image.fromarray((_x(seed=i)[0].permute(1, 2, 0).numpy() * 255).astype("uint8")).save(d / f"f{i}.png")
    r = _recipe({"op": "slice", "fill": "holes", "band": 2, "transparent": True})
    r.output = {"format": "png"}
    res = E.run_pass(r, d, tmp_path / "o", device=torch.device("cpu"))
    (save,) = [p for p in res.folder.iterdir() if p.name.endswith("c0001")]
    im = Image.open(save / "f0.png")
    assert im.mode == "RGBA" and im.getchannel("A").getextrema() == (0, 255)

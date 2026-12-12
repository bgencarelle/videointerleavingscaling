"""Turns by any angle: resampled onto a frame big enough for the whole turned
picture, turned back and cut to size at the part's end."""
import numpy as np
import pytest
import torch

import faceloop.engine as E
from faceloop.colour import Transfer
from faceloop.kernels import KernelResizer
from faceloop.recipe import Recipe, RecipeError, _step_slug
from faceloop.sizes import Size

H, W = 24, 36


def _ctx(hold="off"):
    return E.StepContext(src=Size(W, H), transfer=Transfer(), light="encoded", rounding="srgb",
                         resizer=KernelResizer(), models=None, hold_method=hold)


def _smooth(c=3):
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    x = torch.stack([0.2 + 0.6 * xx, 0.3 + 0.4 * yy, 0.5 + 0.3 * xx * yy] + ([torch.ones_like(xx)] if c == 4 else []))
    return (x[None] * 255).round() / 255


def test_a_quarter_by_resampling_is_the_lossless_turn():
    x = torch.rand(1, 3, H, W)
    assert torch.equal(E._free_turn(x, 90.0, H, W, "nearest"), torch.rot90(x, 1, (-2, -1)))


def test_turned_and_back_at_the_parts_end():
    ctx = _ctx()
    x = _smooth(4)
    st = {"op": "rotate", "angle": 30}
    mid = E.apply_step(x.clone(), st, ctx)
    assert mid.shape[-2:] == E.free_box(W, H, 30)[::-1] and mid.shape[-1] > W   # nothing cut off
    ctx.undo, ctx.turn = [], 0
    y = E.run_steps(x.clone(), [st], ctx, None)
    assert y.shape == x.shape
    assert ((y - x).abs()[..., 3:-3, 3:-3].mean() * 255) < 1.5      # there and back: a little softer
    assert torch.equal(y, (y * 255).round() / 255)                  # whole levels again
    assert y[:, 3].min() == 1                                       # the alpha back where it was


def test_the_cuts_run_at_the_angle():
    """A cut and stretch between a free turn and its undoing cuts slanted lines."""
    ctx = _ctx()
    x = _smooth()
    straight = E.run_steps(x.clone(), [{"op": "slice", "band": 3}], ctx, None)
    slanted = E.run_steps(x.clone(), [{"op": "rotate", "angle": 45}, {"op": "slice", "band": 3}], ctx, None)
    assert slanted.shape == x.shape and not torch.allclose(slanted, straight, atol=2 / 255)


def test_sizes_and_the_hold_follow(tmp_path):
    from PIL import Image
    d = tmp_path / "src"
    d.mkdir()
    Image.fromarray((_smooth()[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(d / "f0.png")
    st = {"op": "rotate", "angle": -22.5, "resample": "bilinear"}
    r = Recipe.from_dict({"lead_in": [], "finish": [], "pattern": ["A"], "save_every": 1, "iterations": 2,
                          "cycles": {"A": [st, {"op": "slice", "band": 2}]}, "hold_method": "source",
                          "output": {"format": "png"}})
    plan = E.plan_sizes(r, Size(W, H))
    rows = plan["cycles"]["A"]
    assert [rows[0]["width"], rows[0]["height"]] == list(E.free_box(W, H, -22.5)) and rows[0]["error"] == 0
    b = rows[1]["back"]
    assert [b["width"], b["height"]] == [W, H] and "turn -22.5° undone" in b["note"] and plan["saved"] == [W, H]
    res = E.run_pass(r, d, tmp_path / "o", device=torch.device("cpu"))   # the hold's reference turns with the frames
    (save,) = [p for p in res.folder.iterdir() if p.name.endswith("c0002")]
    assert Image.open(save / "f0.png").size == (W, H)


def test_the_recipe():
    base = {"lead_in": [], "finish": [], "pattern": ["A"], "iterations": 1, "save_every": 1}
    ok = {"op": "rotate", "angle": 12.5, "ramp": {"angle": {"to": -40, "cycles": 10}}}
    Recipe.from_dict({**base, "cycles": {"A": [ok, {"op": "slice"}]}})
    for bad in ({"angle": 0}, {"angle": 360}, {"angle": 450}, {"angle": 12.345}, {"angle": 10, "resample": "lanczos"}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "cycles": {"A": [{"op": "rotate", **bad}]}})
    with pytest.raises(RecipeError, match="sets a size"):
        Recipe.from_dict({**base, "cycles": {"A": [{"op": "rotate", "angle": 10},
                                                   {"op": "resize", "method": "area", "width": 12}]}})
    Recipe.from_dict({**base, "cycles": {"A": [{"op": "rotate", "angle": 90}, {"op": "resize", "method": "area", "width": 12}]}})
    assert _step_slug({"op": "rotate", "angle": -12.5, "resample": "nearest"}) == "tm12p5nn"
    assert _step_slug({"op": "rotate", "angle": 90}) == "t90"


def test_the_gpu_bicubic_is_pytorchs():
    """On the Mac's GPU (no bicubic grid_sample) free turns gather the 16
    pixels themselves: the same as grid_sample's bicubic."""
    import math
    import torch.nn.functional as F
    x = torch.rand(2, 3, 30, 44)
    for deg in (30.0, -12.5, 137.0):
        w, h = E.free_box(44, 30, deg)
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        yo, xo = (torch.arange(h) + 0.5 - h / 2)[:, None], (torch.arange(w) + 0.5 - w / 2)[None, :]
        g = torch.stack(((xo * c - yo * s) * (2 / 44), (xo * s + yo * c) * (2 / 30)), -1)
        want = F.grid_sample(x, g.expand(2, h, w, 2), mode="bicubic", padding_mode="border", align_corners=False)
        assert torch.allclose(E._bicubic_at(x, g), want, atol=1e-5)

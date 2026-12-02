"""Sharpen, soften and edge enhance (op "enhance"), and resize filters made
sharper or softer (resize "blur")."""
import pytest
import torch

from faceloop.colour import Transfer
from faceloop.engine import StepContext, _orient, apply_step
from faceloop.enhance import enhance
from faceloop.kernels import KernelResizer
from faceloop.recipe import Recipe, RecipeError
from faceloop.sizes import Size


def _face(h=64, w=48):
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    g = torch.Generator().manual_seed(2)
    base = torch.stack([0.5 + 0.3 * torch.sin(11 * xx + 5 * yy), 0.45 + 0.3 * yy * xx, 0.55 - 0.25 * torch.cos(9 * yy)])
    return (base + 0.04 * torch.rand(3, h, w, generator=g)).clamp(0, 1)[None]


def _ctx(w=48, h=64):
    c = StepContext(src=Size(w, h), transfer=Transfer(), light="encoded", rounding="srgb",
                    resizer=KernelResizer(), models=None)
    c.colour_hold = False
    return c


def _hf(t):
    return ((t[..., :, 1:] - t[..., :, :-1]).abs().mean() + (t[..., 1:, :] - t[..., :-1, :]).abs().mean()).item()


def test_modes_sharpen_or_soften():
    x = _face()
    for mode in ("edge", "unsharp", "cas"):
        assert _hf(enhance(x, {"mode": mode})) > _hf(x) * 1.15, mode
    assert _hf(enhance(x, {"mode": "soften"})) < _hf(x) * 0.8
    assert torch.allclose(enhance(x, {"mode": "soften", "amount": 0}), x)
    assert torch.allclose(enhance(x, {"mode": "edge", "amount": 0}), x)
    more = enhance(x, {"mode": "edge", "amount": 3})
    assert _hf(more) > _hf(enhance(x, {"mode": "edge"}))


def test_edge_enhance_is_video_like():
    """Brightness only (no colour fringes) and across the scan lines only."""
    x = _face()
    y = enhance(x, {"mode": "edge"})
    d = y - x
    # the same change in every colour wherever nothing clipped
    inside = ((y > 0.01) & (y < 0.99)).all(1)[0]
    dd = d[0].permute(1, 2, 0)[inside]
    assert len(dd) > 100 and (dd - dd[:, :1]).abs().max() < 1e-6
    # a horizontal edge (bright top, dark bottom) is left alone across scan lines only
    stripes = torch.zeros(1, 3, 32, 32)
    stripes[..., :16, :] = 0.8
    assert torch.allclose(enhance(stripes, {"mode": "edge"}), stripes)
    assert not torch.allclose(enhance(stripes, {"mode": "edge", "axis": "both"}), stripes)


def test_threshold_spares_small_differences():
    x = _face()
    y = enhance(x, {"mode": "unsharp", "amount": 2, "threshold": 64})
    assert (y - x).abs().max() * 255 < 64 * 2 + 1
    assert (y != x).float().mean() < (enhance(x, {"mode": "unsharp", "amount": 2}) != x).float().mean()


def test_in_the_engine_and_the_way_round():
    ctx = _ctx()
    x = _face()
    y = apply_step(x, {"op": "enhance", "mode": "unsharp"}, ctx)
    assert y.shape == x.shape
    q = {"op": "rotate", "angle": 90}
    for st, same in (({"op": "enhance", "mode": "unsharp"}, True), ({"op": "enhance", "mode": "cas"}, True),
                     ({"op": "enhance", "mode": "edge"}, False)):
        turned = _orient(apply_step(_orient(x, q), dict(st), ctx), q, back=True)
        diff = ((turned - apply_step(x, dict(st), ctx)).abs() * 255).mean().item()
        assert (diff < 0.05) == same, (st, diff)


def _recipe(step):
    return Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 32}], "finish": [],
                             "cycles": {"A": [step, {"op": "resize", "method": "bicubic", "width": "loop"}]},
                             "pattern": ["A"], "iterations": 2, "save_every": 2})


def test_recipe_checks_and_names():
    assert "-ee-" in "-" + _recipe({"op": "enhance", "mode": "edge"}).slug().replace("_", "-") + "-"
    r = _recipe({"op": "enhance", "mode": "unsharp", "amount": 1.5, "radius": 2})
    r.validate()
    assert "usma1p5r2" in r.slug()
    assert _recipe({"op": "enhance", "mode": "edge"}).code() == _recipe({"op": "enhance", "mode": "edge"}).code()
    for bad in ({"mode": "glow"}, {"mode": "edge", "amount": 9}, {"mode": "soften", "amount": 2},
                {"mode": "cas", "radius": 2}, {"mode": "edge", "axis": "z"}, {"mode": "edge", "threshold": 1.5},
                {"mode": "unsharp", "channels": "cmyk"}, {"mode": "edge", "width": 20}):
        with pytest.raises(RecipeError):
            _recipe({"op": "enhance", **bad}).validate()


def test_resize_sharper_or_softer():
    ctx = _ctx()
    x = _face()
    up = {"op": "resize", "method": "lanczos", "width": 96}
    plain = apply_step(x, dict(up), ctx)
    sharper = apply_step(x, {**up, "blur": 0.7}, ctx)
    softer = apply_step(x, {**up, "blur": 1.4}, ctx)
    assert _hf(sharper) > _hf(plain) > _hf(softer)
    assert torch.equal(apply_step(x, {**up, "blur": 1.0}, ctx), plain)
    r = _recipe({**up, "width": 64, "blur": 0.75})
    r.validate()
    assert "lancb0p75" in r.slug() or "b0p75" in r.slug()
    for bad in ({"op": "resize", "method": "nearest", "width": 20, "blur": 0.8},
                {"op": "resize", "method": "lanczos", "width": 20, "blur": 3}):
        with pytest.raises(RecipeError):
            _recipe(bad).validate()

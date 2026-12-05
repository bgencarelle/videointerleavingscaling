"""Sharpen and soften through ffmpeg's filters (op "enhance"), and resize
filters made sharper or softer (resize "blur")."""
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
    c.hold_method = "off"
    return c


def _hf(t):
    return ((t[..., :, 1:] - t[..., :, :-1]).abs().mean() + (t[..., 1:, :] - t[..., :-1, :]).abs().mean()).item()


def test_ffmpeg_filters_sharpen_or_soften():
    x = _face()
    for st in ({"mode": "unsharp"}, {"mode": "cas"}, {"mode": "unsharp", "la": 2.5, "lx": 7, "ly": 7}):
        assert _hf(enhance(x, st)) > _hf(x) * 1.1, st
    assert _hf(enhance(x, {"mode": "unsharp", "la": 2.5})) > _hf(enhance(x, {"mode": "unsharp"}))
    assert _hf(enhance(x, {"mode": "gblur", "sigma": 1.5})) < _hf(x) * 0.8
    assert _hf(enhance(x, {"mode": "unsharp", "la": -1.5})) < _hf(x)          # below 0 unsharp blurs


def test_the_filters_are_ffmpegs():
    """Exactly what the ffmpeg filter gives for the same frame."""
    import numpy as np
    from faceloop.ffilter import run
    x = _face()
    a = (x[0].permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
    for mode, o in (("unsharp", {"lx": 5, "ly": 5, "la": 1.0, "cx": 5, "cy": 5, "ca": 0.0}), ("gblur", {"sigma": 2, "sigmaV": -1, "steps": 1}),
                    ("cas", {"strength": 0.5})):
        y = enhance(x, {"mode": mode, **o})
        want = run(a, [(mode, o)])
        assert np.array_equal((y[0].permute(1, 2, 0) * 255).round().to(torch.uint8).numpy(), want), mode


def test_in_the_engine_and_the_way_round():
    ctx = _ctx()
    x = _face()
    y = apply_step(x, {"op": "enhance", "mode": "unsharp"}, ctx)
    assert y.shape == x.shape
    q = {"op": "rotate", "angle": 90}
    for st, same in (({"op": "enhance", "mode": "unsharp"}, True), ({"op": "enhance", "mode": "gblur", "sigma": 1}, True),
                     ({"op": "enhance", "mode": "unsharp", "lx": 13, "ly": 3, "la": 2}, False)):
        turned = _orient(apply_step(_orient(x, q), dict(st), ctx), q, back=True)
        diff = ((turned - apply_step(x, dict(st), ctx)).abs() * 255).mean().item()
        assert (diff < 0.6) == same, (st, diff)


def _recipe(step):
    return Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 32}], "finish": [],
                             "cycles": {"A": [step, {"op": "resize", "method": "bicubic", "width": "loop"}]},
                             "pattern": ["A"], "iterations": 2, "save_every": 2})


def test_recipe_checks_and_names():
    assert "usm" in _recipe({"op": "enhance"}).slug()
    r = _recipe({"op": "enhance", "mode": "unsharp", "la": 1.5, "lx": 7})
    r.validate()
    assert "usmla1p5lx7" in r.slug()
    assert "gblursigma2" in _recipe({"op": "enhance", "mode": "gblur", "sigma": 2}).slug()
    for bad in ({"mode": "glow"}, {"mode": "unsharp", "la": 9}, {"mode": "unsharp", "lx": 4},
                {"mode": "unsharp", "lx": 23, "ly": 5}, {"mode": "cas", "strength": 2},
                {"mode": "gblur", "steps": 7}, {"mode": "gblur", "sigmaV": -2}, {"mode": "unsharp", "width": 20}):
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


def test_old_modes_become_ffmpeg_filters():
    """edge, unsharp and soften as they were (written here) load as ffmpeg's
    nearest filter: the matrix sized from the old radius (unsharp blurs with
    size // 2 passes of [1 2 1] / 4), along the old direction."""
    from faceloop.recipe import to_existing_tools
    t = lambda st: to_existing_tools([{"op": "enhance", **st}])[0]   # noqa: E731
    assert t({"mode": "edge"}) == {"op": "enhance", "mode": "unsharp", "lx": 11, "ly": 3}        # radius 1.5, across, brightness
    assert t({"mode": "edge", "axis": "both", "radius": 1, "amount": 2, "channels": "rgb"}) == \
        {"op": "enhance", "mode": "unsharp", "la": 2.0, "ca": 2.0}
    assert t({"mode": "unsharp", "amount": 0.5, "radius": 1, "threshold": 3}) == {"op": "enhance", "mode": "unsharp", "la": 0.5, "ca": 0.5}
    assert t({"mode": "soften", "axis": "x", "radius": 2}) == {"op": "enhance", "mode": "gblur", "sigma": 2.0, "sigmaV": 0.0}
    assert t({"mode": "cas", "amount": 0.8, "channels": "luma"}) == {"op": "enhance", "mode": "cas", "strength": 0.8}
    assert t({"mode": "unsharp", "lx": 7}) == {"op": "enhance", "mode": "unsharp", "lx": 7}             # new steps as they are
    for st in ({"mode": "edge", "radius": 10}, {"mode": "edge", "radius": 10, "axis": "both"}, {"mode": "soften", "amount": 0}):
        _recipe(t(st)).validate()


def test_a_graph_that_ends_without_a_frame_says_what_it_was(monkeypatch):
    """PyAV's EOFError (seen once on a Mac in a quick try): the error says
    which filter, with which options, on what size of frame."""
    import av
    import numpy as np
    import pytest

    import faceloop.ffilter as ff

    def broken(a, chain, second):
        raise av.error.EOFError(541478725, "End of file")
    monkeypatch.setattr(ff, "_run_once", broken)
    a = np.zeros((24, 16, 3), np.uint8)
    with pytest.raises(RuntimeError, match=r"cas\(strength=0.5\) ended without a frame for a 16x24 frame"):
        ff.run(a, [("cas", {"strength": 0.5})])


def test_filters_in_ffmpegs_order():
    """Frame in, output asked for; the end of input only when the graph asks
    for it: every filter this uses gives its frame back."""
    import numpy as np

    from faceloop.ffilter import run
    a = np.random.default_rng(1).integers(0, 255, (40, 30, 3), dtype=np.uint8)
    for chain in ([("unsharp", {"lx": 5, "ly": 5, "la": 1.0})], [("gblur", {"sigma": 0.5})], [("cas", {"strength": 0.5})],
                  [("curves", {"red": "0/0 0.5/0.6 1/1"})], [("colorchannelmixer", {"rr": 0.9})], [("grayworld", {})]):
        assert run(a, chain).shape == a.shape, chain
    pal = np.random.default_rng(2).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    assert run(a, [("paletteuse", {})], second=pal).shape == a.shape

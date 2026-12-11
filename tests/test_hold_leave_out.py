"""The colour hold can leave out source pixels: see-through ones (hold_alpha,
sources with an alpha channel) and black ones (hold_black, what a matte
leaves where it cut). They're not counted in the block averages and not
changed, so a background doesn't pull the picture's colour."""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import faceloop.engine as E
from faceloop.colour import Transfer
from faceloop.kernels import KernelResizer
from faceloop.recipe import Recipe, RecipeError
from faceloop.sizes import Size

W, H, EDGE = 64, 32, 36   # the picture left of EDGE, background right of it (mid-block at 8 px blocks)


def _ctx(seen=None, **kw):
    src = torch.zeros(1, 3, H, W)
    src[..., :EDGE] = 100 / 255   # the source: grey picture, black background
    ctx = E.StepContext(src=Size(W, H), transfer=Transfer(), light="encoded", rounding="srgb",
                        resizer=KernelResizer(), models=None, hold_method="source", **kw)
    ctx.src_ref = src.numpy()
    ctx.src_seen = seen
    return ctx


def _drifted():
    y = torch.zeros(1, 3, H, W)
    y[..., :EDGE] = 120 / 255   # the picture drifted up 20
    y[..., EDGE:] = 50 / 255    # the background was lifted (a model, a codec)
    return y


@pytest.mark.parametrize("how", ["alpha", "black"])
def test_the_background_is_left_out(how):
    y = _drifted()
    plain = E.hold_colour(y.clone(), y, _ctx()) * 255
    assert abs(plain[0, 0, 4, EDGE + 1].item() - 50) > 20     # without: the background is pulled toward black
    if how == "alpha":
        a = np.zeros((1, 1, H, W), np.uint8)
        a[..., :EDGE] = 255
        ctx = _ctx(a, hold_alpha=50)
    else:
        src = np.zeros((H, W, 3), np.uint8)
        src[:, :EDGE] = 100
        ctx = _ctx(E.source_seen(src, None, 1)[None, None], hold_black=1)
    held = E.hold_colour(y.clone(), y, ctx) * 255
    assert torch.allclose(held[..., :EDGE], torch.full_like(held[..., :EDGE], 100), atol=1)   # all the way back, up to the edge
    assert torch.allclose(held[..., EDGE:], torch.full_like(held[..., EDGE:], 50), atol=1e-3)  # untouched


def test_seen_from_a_source_frame():
    a = np.array([[[0, 0, 0], [0, 0, 3], [10, 0, 0]]], np.uint8)
    assert E.source_seen(a, None, 0).tolist() == [[255, 255, 255]]
    assert E.source_seen(a, None, 1).tolist() == [[0, 255, 255]]
    assert E.source_seen(a, None, 4).tolist() == [[0, 0, 255]]
    assert E.source_seen(a, np.array([[9, 200, 255]], np.uint8), 1).tolist() == [[0, 200, 255]]


def _src(tmp_path, alpha):
    d = tmp_path / "src"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i in range(2):
        a = np.zeros((H, W, 4 if alpha else 3), np.uint8)
        a[:, :EDGE, :3] = rng.integers(60, 200, (H, EDGE, 3))
        if alpha:
            a[:, :EDGE, 3] = 255
        Image.fromarray(a).save(d / f"f{i}.png")
    return d


@pytest.mark.parametrize("alpha", [True, False])
def test_a_pass_leaving_out_the_background(tmp_path, alpha):
    src = _src(tmp_path, alpha)
    base = {"lead_in": [], "finish": [], "hold_method": "source", "pattern": ["A"], "iterations": 2, "save_every": 2,
            "cycles": {"A": [{"op": "resize", "method": "bicubic", "width": 32}, {"op": "resize", "method": "bicubic", "width": 64}]},
            "output": {"format": "png"}}
    r = Recipe.from_dict({**base, **({"hold_alpha": 50} if alpha else {"hold_black": 1})})
    assert ("a50" if alpha else "k1") in r.slug()
    assert r.code() != Recipe.from_dict(base).code()
    logs = []
    res = E.run_pass(r, src, tmp_path / "out", models=None, device=torch.device("cpu"), log=logs.append)
    assert any("leaving out source pixels" in m for m in logs)
    out = np.asarray(Image.open(sorted(Path(res.folder).rglob("f0.png"))[-1]).convert("RGB"))
    assert out.shape == (H, W, 3)


def test_checked():
    base = {"lead_in": [], "finish": [], "pattern": ["A"], "iterations": 1, "save_every": 1,
            "cycles": {"A": [{"op": "resize", "method": "area", "width": 32}]}}
    for bad in ({"hold_alpha": 101}, {"hold_alpha": -1}, {"hold_black": 33}, {"hold_black": True}, {"hold_alpha": 5.5}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, **bad})
    r = Recipe.from_dict({**base, "hold_alpha": 0, "hold_black": 0})   # off: the same recipe as without
    assert r.code() == Recipe.from_dict(base).code()

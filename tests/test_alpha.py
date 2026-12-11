"""Sources with an alpha channel keep it through a pass (alpha "keep", the
default): every step works on the colour, as always, and the alpha follows
the step's size (engine.follow_alpha)."""
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import faceloop.engine as E
from faceloop.colour import Transfer
from faceloop.kernels import KernelResizer
from faceloop.recipe import Recipe
from faceloop.sizes import Size

H, W = 32, 48


def _ctx():
    return E.StepContext(src=Size(W, H), transfer=Transfer(), light="encoded", rounding="srgb",
                         resizer=KernelResizer(), models=None, hold_method="off")


def _frames(n=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 4, H, W, generator=g).mul(255).round().div(255)
    x[:, 3] = (torch.rand(n, H, W, generator=g) > 0.5).float()   # alpha 0 or 1
    return x


def test_steps_work_on_the_colour_and_the_alpha_follows():
    ctx = _ctx()
    x = _frames()
    for step, want in (({"op": "resize", "method": "drop", "width": 24}, lambda a: a[..., ::2, ::2]),
                       ({"op": "resize", "method": "drop", "width": 24, "keep": "last"}, lambda a: a[..., 1::2, 1::2]),
                       ({"op": "resize", "method": "nearest", "width": 96}, lambda a: a.repeat_interleave(2, -1).repeat_interleave(2, -2)),
                       ({"op": "rotate", "angle": 90}, lambda a: E._orient(a, {"op": "rotate", "angle": 90})),
                       ({"op": "enhance", "mode": "unsharp"}, lambda a: a)):
        y = E.apply_step(x.clone(), step, ctx)
        assert y.shape[1] == 4
        assert torch.equal(y[:, 3:], want(x[:, 3:])), step
        ctx.undo, ctx.turn = [], 0
        if step["op"] != "enhance":   # pixel-copying steps: the colour as without alpha, where any of it shows
            shown = (y[:, 3:] > 0).expand_as(y[:, :3])   # (filters that look around see filled-in colour there)
            assert torch.equal(y[:, :3][shown], E.apply_step(x[:, :3].clone(), step, ctx)[shown]), step
        ctx.undo, ctx.turn = [], 0
    # smooth resizes and the like: the alpha scaled smoothly, in whole levels
    y = E.apply_step(x.clone(), {"op": "resize", "method": "lanczos", "width": 24}, ctx)
    a = y[:, 3]
    assert torch.equal(a, (a * 255).round() / 255) and 0 < a.mean().item() < 1
    assert torch.allclose(a, KernelResizer().resize(x[:, 3:], 24, 16, "area")[:, 0], atol=1 / 255)


def test_transparent_gaps_make_or_add_to_the_alpha():
    ctx = _ctx()
    x = _frames()
    g = {"op": "resize", "method": "gaps", "width": None, "cell": 4, "gap": 1, "transparent": True}
    y = E.apply_step(x[:, :3].clone(), g, ctx)   # colour only: the alpha starts here
    assert y.shape[1] == 4 and (y[:, 3, 3::4] == 0).all() and (y[:, 3, 0::4, 0::4] == 1).all()
    z = E.apply_step(x.clone(), g, ctx)          # with an alpha: multiplied in
    assert torch.equal(z[:, 3], x[:, 3] * y[:, 3])


def _src(tmp_path, alpha=True, n=2):
    d = tmp_path / ("src" if alpha else "rgb")
    d.mkdir()
    rng = np.random.default_rng(1)
    for i in range(n):
        a = np.zeros((H, W, 4), np.uint8)
        a[..., :3] = rng.integers(40, 220, (H, W, 3))
        a[:, : W // 2, 3] = 255
        a[: H // 2, W // 2:, 3] = 128
        Image.fromarray(a if alpha else a[..., :3]).save(d / f"f{i}.png")
    return d


BASE = {"lead_in": [], "finish": [], "land_on_source": False, "hold_method": "off", "pattern": ["A"],
        "cycles": {"A": [{"op": "resize", "method": "drop", "width": 24}, {"op": "resize", "method": "nearest", "width": W}]},
        "iterations": 2, "save_every": 1, "output": {"format": "png"}}


def _saved(res, cycle, name="f0.png"):
    (d,) = [p for p in Path(res.folder).iterdir() if p.is_dir() and p.name.endswith(f"c{cycle:04d}")]
    with Image.open(d / name) as im:
        return im.mode, np.asarray(im)


def test_a_pass_keeps_the_alpha_and_says_so(tmp_path):
    src = _src(tmp_path)
    keep = E.run_pass(Recipe.from_dict(BASE), src, tmp_path / "k", device=torch.device("cpu"))
    drop = E.run_pass(Recipe.from_dict({**BASE, "alpha": "drop"}), src, tmp_path / "d", device=torch.device("cpu"))
    assert "rgba" in keep.folder.name and "rgba" not in drop.folder.name and keep.folder.name != drop.folder.name
    (mk, k), (md, d) = _saved(keep, 2), _saved(drop, 2)
    assert (mk, md) == ("RGBA", "RGB")
    shown = k[..., 3] > 0
    assert np.array_equal(k[..., :3][shown], d[shown])       # the same colour where it shows (under the rest: filled in)
    a = np.asarray(Image.open(src / "f0.png"))[..., 3]
    assert np.array_equal(k[..., 3], a[::2, ::2].repeat(2, 0).repeat(2, 1))   # the alpha went the same way
    # sources without alpha: the same folder as before, keep or drop
    rgb = _src(tmp_path, alpha=False)
    r1 = E.run_pass(Recipe.from_dict(BASE), rgb, tmp_path / "r1", device=torch.device("cpu"))
    r2 = E.run_pass(Recipe.from_dict({**BASE, "alpha": "drop"}), rgb, tmp_path / "r2", device=torch.device("cpu"))
    assert r1.folder.name == r2.folder.name and "rgba" not in r1.folder.name and _saved(r1, 2)[0] == "RGB"


def test_continuing_from_saved_loops_keeps_the_alpha(tmp_path):
    src = _src(tmp_path)
    straight = E.run_pass(Recipe.from_dict({**BASE, "iterations": 4}), src, tmp_path / "s", device=torch.device("cpu"))
    E.run_pass(Recipe.from_dict(BASE), src, tmp_path / "c", device=torch.device("cpu"))
    logs = []
    cont = E.run_pass(Recipe.from_dict({**BASE, "iterations": 4}), src, tmp_path / "c", device=torch.device("cpu"),
                      log=logs.append)
    assert any("exact" in m or "continu" in m for m in logs)
    assert _saved(cont, 4)[0] == "RGBA" and np.array_equal(_saved(cont, 4)[1], _saved(straight, 4)[1])


@pytest.mark.parametrize("rounding", ["srgb", "linear"])
def test_work_copies_keep_the_alpha(tmp_path, rounding):
    """WebP saves aren't exact, so the frames between saves are kept raw: with
    the alpha as it is, also when the pass rounds in linear light."""
    src = _src(tmp_path)
    r = Recipe.from_dict({**BASE, "iterations": 3, "rounding": rounding, "output": {"format": "webp", "quality": 90}})
    res = E.run_pass(r, src, tmp_path / "w", device=torch.device("cpu"), batch_size=1)
    mode, k = _saved(res, 3, "f0.webp")
    a = np.asarray(Image.open(src / "f0.png"))[..., 3]
    assert mode == "RGBA" and np.array_equal(k[..., 3], a[::2, ::2].repeat(2, 0).repeat(2, 1))


def test_landing_and_turns_move_the_alpha(tmp_path):
    src = _src(tmp_path)
    r = Recipe.from_dict({**BASE, "land_on_source": True, "iterations": 1,
                          "cycles": {"A": [{"op": "rotate", "angle": 90}, {"op": "resize", "method": "area", "width": 16}]}})
    res = E.run_pass(r, src, tmp_path / "t", device=torch.device("cpu"))
    mode, k = _saved(res, 1)
    assert mode == "RGBA" and k.shape == (H, W, 4)
    a = np.asarray(Image.open(src / "f0.png"))[..., 3].astype(float)
    assert abs(k[..., 3].astype(float).mean() - a.mean()) < 3      # area there and back keeps the share that shows
    assert k[:, :8, 3].min() > 200 and k[H // 2:, -8:, 3].max() < 30


def test_contact_sheets_show_the_alpha_on_checks():
    from faceloop.contact import on_checks
    a = np.zeros((16, 16, 4), np.uint8)
    a[:, :8] = [200, 10, 10, 255]
    out = np.asarray(on_checks(Image.fromarray(a)))
    assert out.shape == (16, 16, 3) and (out[:, :8] == [200, 10, 10]).all()
    assert set(np.unique(out[:, 8:])) == {104, 152}


def test_the_colour_under_see_through_parts_is_filled_in():
    """A matte leaves black under what it cuts; blending steps would mix it
    into the edges. Before each step it's filled from the visible colour."""
    rgb = torch.zeros(1, 3, 32, 32)
    rgb[:, :, :, :16] = torch.tensor([0.8, 0.4, 0.2]).view(1, 3, 1, 1)
    a = torch.zeros(1, 1, 32, 32)
    a[..., :16] = 1
    a[..., 5, 16] = 0.5   # barely visible pixels keep their own colour
    rgb[..., 5, 16] = 0.1
    f = E.fill_hidden(rgb, a)
    assert torch.equal(f[..., :17][a[..., :17].expand(1, 3, 32, 17) > 0], rgb[..., :17][a[..., :17].expand(1, 3, 32, 17) > 0])
    assert torch.allclose(f[..., 20:], torch.tensor([0.8, 0.4, 0.2]).view(1, 3, 1, 1).expand(1, 3, 32, 12), atol=0.02)
    assert torch.equal(E.fill_hidden(rgb, torch.zeros_like(a)), rgb) and torch.equal(E.fill_hidden(rgb, torch.ones_like(a)), rgb)


def test_shrinking_doesnt_blend_in_the_black(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    a = np.zeros((64, 64, 4), np.uint8)
    a[:, :30] = [200, 100, 50, 255]   # a matte: the picture, black and see-through beside it
    Image.fromarray(a).save(d / "f0.png")
    r = Recipe.from_dict({**BASE, "iterations": 3, "save_every": 3, "cycles": {"A": [
        {"op": "resize", "method": "lanczos", "width": 20}, {"op": "resize", "method": "lanczos", "width": 64}]}})
    res = E.run_pass(r, d, tmp_path / "o", device=torch.device("cpu"))
    _m, k = _saved(res, 3)
    shown = k[..., 3] >= 128
    assert shown[:, :28].all()
    assert np.abs(k[shown][:, :3].astype(int) - [200, 100, 50]).max() <= 3   # no dark rim where it meets the see-through


def test_gap_colour_and_how_see_through():
    from faceloop.kernels import gap_alpha, see_through
    ctx = _ctx()
    x = _frames()[:, :3]
    g = {"op": "resize", "method": "gaps", "width": None, "cell": 4, "gap": 1, "transparent": 50, "gap_level": "picture"}
    y = E.apply_step(x.clone(), g, ctx)
    assert torch.equal(y[:, :3], x)                                   # the picture's colour, left in the gaps
    assert (y[:, 3, 3::4] == 128 / 255).all() and (y[:, 3, 0::4, 0::4] == 1).all()
    z = E.apply_step(x.clone(), {**g, "gap_level": 30}, ctx)
    assert (z[:, :3, 3::4] == 30 / 255).all()
    assert see_through({"transparent": True}) == 1 and see_through({}) == 0 and see_through({"transparent": 25}) == 0.25
    assert gap_alpha({"width": None, "cell": 2, "transparent": 25}, 4, 4, 4, 4)[1, 1].item() == 0.75
    base = {"lead_in": [], "finish": [], "pattern": ["A"], "iterations": 1, "save_every": 1}
    r = Recipe.from_dict({**base, "cycles": {"A": [g]}})
    assert "gapc4x1t50vP" in r.slug()
    same = [{**g, "transparent": 100}, {**g, "transparent": True}]
    assert len({Recipe.from_dict({**base, "cycles": {"A": [s]}}).code() for s in same}) == 1
    from faceloop.recipe import RecipeError
    for bad in ({**g, "transparent": 0}, {**g, "transparent": 101}, {**g, "gap_level": "white"},
                {**g, "transparent": False}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "cycles": {"A": [bad]}})

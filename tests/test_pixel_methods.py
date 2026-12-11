"""Drop (removes pixels, no averaging) and gaps (enlarges with gaps between pixels)."""
import numpy as np
import pytest
import torch
from PIL import Image

from faceloop.engine import run_pass
from faceloop.kernels import KernelResizer, gap_mask, weights_1d
from faceloop.recipe import Recipe, RecipeError

R = KernelResizer()


def _img(h, w, c=3, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).integers(0, 256, (1, c, h, w)).astype(np.float32) / 255)


def test_drop_keeps_pixels_untouched():
    x = _img(12, 18)
    y = R.resize(x, 6, 4, "drop")
    assert torch.equal(y, x[..., ::3, ::3])                   # every third: the first of each group
    assert torch.equal(R.resize(x, 6, 4, "drop", keep="last"), x[..., 2::3, 2::3])
    z = R.resize(x, 9, 6, "drop")                             # halving: always the first of each pair
    assert torch.equal(z, x[..., ::2, ::2])
    n = R.resize(x, 9, 6, "nearest")                          # nearest alternates, so it isn't the same
    assert not torch.equal(n, z)
    # odd ratios: each output pixel is some input pixel, never a mix
    w = R.resize(x, 11, 7, "drop")
    vals = set(x.flatten().tolist())
    assert set(w.flatten().tolist()) <= vals
    assert (weights_1d(18, 11, "drop").sum(1) == 1).all()


def test_they_creep_as_described():
    """Unlike nearest, drop never alternates: a halving and doubling round trip
    moves the picture half a pixel, keep "first" right and down, "last" left and up; gaps
    take light off each pixel's right and bottom, so its centre moves the other way."""
    def centroid(t):
        m = t[0, 0].double()
        ys, xs = torch.meshgrid(torch.arange(m.shape[0]) + 0.5, torch.arange(m.shape[1]) + 0.5, indexing="ij")
        return float((m * xs).sum() / m.sum()), float((m * ys).sum() / m.sum())
    ys, xs = torch.meshgrid(torch.arange(64) + 0.5, torch.arange(64) + 0.5, indexing="ij")
    x = torch.exp(-(((xs - 32) / 8) ** 2 + ((ys - 32) / 8) ** 2)).view(1, 1, 64, 64)
    c0 = centroid(x)
    y = R.resize(R.resize(x, 32, 32, "drop"), 64, 64, "nearest")
    assert centroid(y)[0] - c0[0] == pytest.approx(0.5, abs=0.1)        # first of each pair: toward the right
    z = R.resize(R.resize(x, 32, 32, "drop", keep="last"), 64, 64, "nearest")
    assert c0[0] - centroid(z)[0] == pytest.approx(0.5, abs=0.1)
    g = R.resize(x, 192, 192, "gaps")
    assert centroid(g)[0] / 3 < c0[0]


def test_gaps_make_a_grid():
    x = _img(4, 5)
    y = R.resize(x, 15, 12, "gaps")                           # x3: 2 pixels of colour, 1 of gap
    blocks = y[..., 0::3, 0::3]
    assert torch.equal(blocks, x) and torch.equal(y[..., 1::3, 1::3], x)
    assert (y[..., 2::3, :] == 0).all() and (y[..., :, 2::3] == 0).all()
    w = R.resize(x, 15, 12, "gaps", gap=2, gap_level=255, gap_lines="rows")
    assert torch.equal(w[..., 0::3, 0::3], x) and torch.equal(w[..., 0::3, 1::3], x)   # columns run together
    assert (w[..., 1::3, :] == 1).all() and (w[..., 2::3, :] == 1).all()
    assert gap_mask(3, 7, 1) == [True, True, False, True, False, True, False]   # uneven blocks: gap on each
    assert gap_mask(4, 4, 3) == [True] * 4                                       # no room: no gaps
    assert torch.equal(R.resize(x, 5, 4, "gaps"), x)


def test_recipes_check_and_name_them():
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 16}], "finish": [],
            "cycles": {"A": [{"op": "resize", "method": "gaps", "width": 48, "gap": 2, "gap_lines": "rows"},
                             {"op": "resize", "method": "drop", "width": "loop", "keep": "last"}]},
            "pattern": ["A"], "iterations": 2, "save_every": 2}
    r = Recipe.from_dict(base)
    r.validate()
    assert "gap2r" in r.slug() and "dropL" in r.slug()
    plain = Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", "method": "gaps", "width": 48},
                                                      {"op": "resize", "method": "drop", "width": "loop"}]}})
    spelled = Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", "method": "gaps", "width": 48, "gap": 1, "gap_level": 0, "gap_lines": "grid"},
                                                        {"op": "resize", "method": "drop", "width": "loop", "keep": "first"}]}})
    assert plain.ident() == spelled.ident() != r.ident()     # defaults written out make the same pixels
    for bad in ({"method": "gaps", "gap": 0}, {"method": "gaps", "gap_level": 300}, {"method": "gaps", "gap_lines": "dots"},
                {"method": "drop", "keep": "middle"}, {"method": "nearest", "keep": "last"}, {"method": "bicubic", "gap": 2}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", "width": 48, **bad},
                                                       {"op": "resize", "method": "area", "width": "loop"}]}}).validate()


@pytest.mark.parametrize("light", ["encoded", "linear"])
def test_a_pass_with_them(tmp_path, light):
    src = tmp_path / "src"
    src.mkdir()
    for i in range(3):
        Image.fromarray(np.random.default_rng(i).integers(0, 256, (16, 16, 3)).astype(np.uint8)).save(src / f"f{i}.png")
    r = Recipe.from_dict({"lead_in": [], "finish": [], "land_on_source": False, "light": light,
                          "cycles": {"A": [{"op": "resize", "method": "gaps", "width": 48},
                                           {"op": "resize", "method": "drop", "width": "source"}]},
                          "pattern": ["A"], "iterations": 1, "save_every": 1, "colour_hold": 0,
                          "output": {"format": "png"}})
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=4)
    (d,) = [p for p in res.folder.iterdir() if p.is_dir() and p.name.endswith("c0001")]
    # gaps x3 then drop the first of every 3: back to the source, exactly
    out = sorted(np.asarray(Image.open(f).convert("RGB")).tobytes() for f in d.glob("*.png"))
    ins = sorted(np.asarray(Image.open(f).convert("RGB")).tobytes() for f in src.iterdir())
    assert out == ins


def test_gaps_at_the_same_size():
    from faceloop.kernels import grid_gaps
    x = _img(9, 12)
    y = grid_gaps(x, cell=3, gap=1)
    keep = torch.ones(9, 12, dtype=torch.bool)
    keep[2::3, :] = False
    keep[:, 2::3] = False
    assert torch.equal(y[..., keep], x[..., keep]) and (y[..., ~keep] == 0).all()
    r = grid_gaps(x, cell=4, gap=2, level=128, lines="columns")
    assert torch.equal(r[..., :, 0::4], x[..., :, 0::4]) and (r[..., :, 2::4] == 128 / 255).all()
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 16}], "finish": [],
            "cycles": {"A": [{"op": "resize", "method": "gaps", "width": None, "cell": 4}]},
            "pattern": ["A"], "iterations": 2, "save_every": 2}
    r = Recipe.from_dict(base)
    r.validate()
    assert "gapc4x1" in r.slug()
    for bad in ({"method": "bicubic", "width": None}, {"method": "gaps", "width": None, "cell": 3, "gap": 3},
                {"method": "gaps", "width": 32, "cell": 4}, {"method": "gaps", "width": None, "cell": 1}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", **bad}]}}).validate()


def test_a_pass_with_gaps_at_the_same_size(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    Image.fromarray(np.full((12, 12, 3), 200, np.uint8)).save(src / "f0.png")
    r = Recipe.from_dict({"lead_in": [], "finish": [], "land_on_source": False, "colour_hold": 0,
                          "cycles": {"A": [{"op": "resize", "method": "gaps", "width": None}]},
                          "pattern": ["A"], "iterations": 1, "save_every": 1, "output": {"format": "png"}})
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=4)
    (f,) = [p for d in res.folder.iterdir() if d.is_dir() and d.name.endswith("c0001") for p in d.glob("*.png")]
    a = np.asarray(Image.open(f).convert("L"))
    assert a.shape == (12, 12) and (a[2::3, :] == 0).all() and (a[0::3, 0::3] == 200).all()


@pytest.mark.parametrize("fmt", ["png", "webp"])
def test_transparent_gaps(tmp_path, fmt):
    src = tmp_path / "src"
    src.mkdir()
    for i in range(2):
        Image.fromarray(np.full((8, 8, 3), 90 + i, np.uint8)).save(src / f"f{i}.png")
    base = {"lead_in": [], "land_on_source": False, "colour_hold": 0,
            "cycles": {"A": [{"op": "resize", "method": "area", "width": "loop"}]},
            "pattern": ["A"], "iterations": 1, "save_every": 1, "output": {"format": fmt, "quality": 90}}
    r = Recipe.from_dict({**base, "finish": [{"op": "resize", "method": "gaps", "width": 24, "transparent": True}]})
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=4)
    (d,) = [p for p in res.folder.iterdir() if p.is_dir() and p.name.endswith("c0001")]
    for f in d.glob("*." + fmt):
        with Image.open(f) as im:
            assert im.mode == "RGBA" and im.size == (24, 24)
            a = np.asarray(im)[..., 3]
        assert (a[2::3, :] == 0).all() and (a[:, 2::3] == 0).all() and (a[0::3, 0::3] == 255).all()
    from faceloop.imageio import load_frame                    # chained on: colour only, as always
    assert load_frame(next(d.glob("*." + fmt)))[0].shape == (24, 24, 3)


def test_transparent_gaps_only_at_the_end():
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 16}], "finish": [],
            "cycles": {"A": [{"op": "resize", "method": "area", "width": "loop"}]},
            "pattern": ["A"], "iterations": 1, "save_every": 1}
    gaps = {"op": "resize", "method": "gaps", "width": 48, "transparent": True}
    Recipe.from_dict({**base, "finish": [gaps]}).validate()
    Recipe.from_dict({**base, "finish": [{**gaps, "width": None, "cell": 4}]}).validate()   # at the same size too
    for bad in ({**base, "finish": [gaps, {"op": "resize", "method": "area", "width": "source"}]},
                {**base, "cycles": {"A": [gaps, {"op": "resize", "method": "area", "width": "loop"}]}},
                {**base, "finish": [{"op": "resize", "method": "bicubic", "width": 48, "transparent": True}]},
                {**base, "finish": [{**gaps, "gradual": {"by": "steps", "amount": 2}}]}):
        with pytest.raises(RecipeError):
            Recipe.from_dict(bad).validate()
    from faceloop.engine import check_pattern
    from faceloop.sizes import Size
    landing = Recipe.from_dict({**base, "finish": [gaps], "land_on_source": True})
    with pytest.raises(RecipeError, match="landing"):
        check_pattern(landing, Size(64, 64))
    check_pattern(Recipe.from_dict({**base, "finish": [{**gaps, "width": "source"}], "land_on_source": True}), Size(64, 64))


def _slice_like(a, n, op):
    """What a slice script does: removes every other band of n columns (L, R)
    or rows (U, D), the first band (L, U) or the second (R, D)."""
    axis = 1 if op in "LR" else 0
    idx = np.arange(a.shape[axis])
    return np.take(a, idx[(idx // n) % 2 == (1 if op in "LU" else 0)], axis=axis)


@pytest.mark.parametrize("n", [1, 3, 4])
def test_drop_in_bands_one_way(n):
    a = np.random.default_rng(n).integers(0, 256, (3, 16 * n, 12 * n)).astype(np.float32) / 255
    x = torch.from_numpy(a)[None]
    for op, lines, keep in (("R", "columns", "first"), ("L", "columns", "last"), ("D", "rows", "first"), ("U", "rows", "last")):
        w, h = (6 * n, 16 * n) if lines == "columns" else (12 * n, 8 * n)
        y = R.resize(x, w, h, "drop", keep=keep, band=n)
        assert np.array_equal(y[0].numpy(), _slice_like(a.transpose(1, 2, 0), n, op).transpose(2, 0, 1)), (op, n)
    assert (weights_1d(30, 11, "drop", band=4).sum(1) == 1).all()   # bands that don't fit: still single pixels
    assert set(R.resize(x, 5 * n, 7, "drop", band=n).flatten().tolist()) <= set(a.flatten().tolist())


def test_a_pass_dropping_columns(tmp_path):
    from faceloop.engine import plan_sizes
    from faceloop.sizes import Size
    src = tmp_path / "src"
    src.mkdir()
    a = np.random.default_rng(5).integers(0, 256, (12, 16, 3)).astype(np.uint8)
    Image.fromarray(a).save(src / "f0.png")
    base = {"lead_in": [], "finish": [], "land_on_source": False, "colour_hold": 0,
            "pattern": ["A"], "iterations": 1, "save_every": 1, "output": {"format": "png"}}

    def run(steps, name):
        r = Recipe.from_dict({**base, "cycles": {"A": steps}})
        r.validate()
        res = run_pass(r, src, tmp_path / name, device=torch.device("cpu"), batch_size=4)
        (f,) = [p for d in res.folder.iterdir() if d.is_dir() and d.name.endswith("c0001") for p in d.glob("*.png")]
        return r, np.asarray(Image.open(f).convert("RGB"))

    drop = {"op": "resize", "method": "drop", "width": 8, "band": 2, "drop_lines": "columns"}
    r, out = run([drop], "a")
    assert np.array_equal(out, _slice_like(a, 2, "R"))           # 8 wide, all 12 rows
    assert "drop2bc8" in r.slug()
    plan = plan_sizes(r, Size(16, 12))
    assert plan["saved"] == [8, 12]
    (row,) = plan["cycles"]["A"]
    assert (row["width"], row["height"], row["error"]) == (8, 12, 0) and "squashed" in row["note"]
    _, back = run([drop, {"op": "resize", "method": "nearest", "width": "source"}], "b")   # and stretched back
    assert back.shape == (12, 16, 3) and np.array_equal(back[:, ::2], out)


def test_gap_first():
    from faceloop.kernels import gap_alpha, grid_gaps
    x = _img(8, 8)
    y = grid_gaps(x, cell=4, gap=2, lines="rows", gap_at="start")   # a mask script's U with 2: rows 0-1, 4-5 gone
    assert (y[..., 0:2, :] == 0).all() and (y[..., 4:6, :] == 0).all()
    assert torch.equal(y[..., 2:4, :], x[..., 2:4, :]) and torch.equal(y[..., 6:8, :], x[..., 6:8, :])
    assert gap_mask(2, 6, 1, start=True) == [False, True, True, False, True, True]
    g = R.resize(x[..., :2, :2], 6, 6, "gaps", gap_at="start")
    assert (g[..., 0, :] == 0).all() and (g[..., :, 3] == 0).all() and torch.equal(g[..., 1:3, 1:3], x[..., :1, :1].expand(1, 3, 2, 2))
    al = gap_alpha({"gap": 2, "gap_lines": "rows", "cell": 4, "gap_at": "start"}, 8, 8, 8, 8)
    assert al[:, 0].tolist() == [0, 0, 1, 1, 0, 0, 1, 1]
    base = {"lead_in": [], "finish": [], "pattern": ["A"], "iterations": 1, "save_every": 1,
            "cycles": {"A": [{"op": "resize", "method": "gaps", "width": None, "cell": 4, "gap": 2, "gap_lines": "rows",
                              "gap_at": "start"}]}}
    r = Recipe.from_dict(base)
    r.validate()
    assert "gapc4x2rs" in r.slug()
    for bad in ({"method": "drop", "width": 8, "gap_at": "start"}, {"method": "gaps", "width": 8, "gap_at": "left"},
                {"method": "drop", "width": 8, "band": 0}, {"method": "drop", "width": 8, "band": 65},
                {"method": "bicubic", "width": 8, "band": 2}, {"method": "drop", "width": 8, "drop_lines": "grid"},
                {"method": "gaps", "width": 8, "drop_lines": "rows"}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", **bad}]}}).validate()
    # written-out defaults are the same recipe
    same = [{"op": "resize", "method": "drop", "width": 8}, {"op": "resize", "method": "drop", "width": 8, "band": 1,
                                                          "drop_lines": "both"}]
    assert len({Recipe.from_dict({**base, "cycles": {"A": [s]}}).code() for s in same}) == 1


@pytest.mark.parametrize("detail,transparent", [(0, True), (40, True), (0, False), (40, False)])
def test_the_hold_ignores_gaps(tmp_path, detail, transparent):
    """The source hold on a gaps step, see-through or not: the black gaps
    don't count, so the pixels aren't brightened to make up for them."""
    src = tmp_path / "src"
    src.mkdir()
    a = np.random.default_rng(0).integers(40, 220, (48, 64, 3)).astype(np.uint8)
    Image.fromarray(a).save(src / "f0.png")
    r = Recipe.from_dict({"lead_in": [], "land_on_source": False, "hold_method": "source", "hold_detail": detail,
                          "cycles": {"A": [{"op": "resize", "method": "drop", "width": 64}]},
                          "pattern": ["A"], "iterations": 1, "save_every": 1, "output": {"format": "png"},
                          "finish": [{"op": "resize", "method": "gaps", "width": 192, "transparent": transparent}]})
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=4)
    (f,) = [p for d in res.folder.iterdir() if d.is_dir() and d.name.endswith("c0001") for p in d.glob("*.png")]
    o = np.asarray(Image.open(f))
    assert o.shape == (144, 192, 4 if transparent else 3) and (o[2::3, :, -1 if transparent else 0] == 0).all()
    assert np.array_equal(o[0::3, 0::3, :3], a) and np.array_equal(o[1::3, 1::3, :3], a)

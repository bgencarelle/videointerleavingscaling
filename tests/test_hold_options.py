import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from faceloop.drift import read
from faceloop.engine import run_pass
from faceloop.recipe import Recipe, RecipeError, recipe_differences


def _recipe(**kw):
    d = {"lead_in": [{"op": "resize", "method": "area", "width": 96}],
         "cycles": {"A": [{"op": "compress", "format": "jpeg", "quality": 25},
                          {"op": "resize", "method": "area", "width": 48},
                          {"op": "resize", "method": "lanczos", "width": "loop"}]},
         "pattern": ["A"], "iterations": 12, "save_every": 12,
         "finish": [{"op": "resize", "method": "bicubic", "width": "source"}], "light": "linear", "hold_method": "source"}
    d.update(kw)
    return Recipe.from_dict(d)


def test_settings_codes_and_names():
    base = _recipe()
    assert (base.hold_space, base.hold_strength, base.hold_block) == ("rgb", 100, 8)
    same = _recipe(hold_space="rgb", hold_strength=100, hold_block=8)
    assert same.code() == base.code()                     # the defaults: recipes keep their codes
    c = _recipe(hold_space="colour", hold_strength=50, hold_block=4)
    assert c.code() != base.code() and c.slug().endswith("_src_holdC_h50_b4")
    assert Recipe.from_dict(c.to_dict()).code() == c.code()
    assert _recipe(hold_method="curves", hold_space="colour").code() == _recipe(hold_method="curves").code()  # only for source / classic
    diffs = [d["what"] for d in recipe_differences(base.to_dict(), c.to_dict())]
    assert any(d.startswith("what the hold holds: rgb → colour") for d in diffs)
    for bad in ({"hold_space": "hsv"}, {"hold_strength": 101}, {"hold_block": 5}):
        with pytest.raises(RecipeError):
            _recipe(**bad)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """Face-like frames: muted colours, smooth areas, some grain."""
    src = tmp_path_factory.mktemp("h") / "faces"
    src.mkdir()
    rng = np.random.default_rng(3)
    for i in range(4):
        base = (rng.random((12, 16, 3)) * 255).astype(np.uint8)
        img = np.array(Image.fromarray(base).resize((192, 144), Image.BICUBIC).filter(ImageFilter.GaussianBlur(2))).astype(float)
        img = img + rng.normal(0, 10, img.shape)
        img = img.mean(2, keepdims=True) * 0.65 + img * 0.35 + np.array([18, 4, -10])
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(src / f"f{i}.png")
    return src


def test_what_each_hold_holds(source, tmp_path):
    def run(**kw):
        res = run_pass(_recipe(**kw), source, tmp_path / "out", device=torch.device("cpu"), batch_size=4, contact=False)
        return read(res.folder)[12]
    off, full = run(hold_method="off"), run()
    colour, light = run(hold_space="colour"), run(hold_space="lightness")
    half = run(hold_strength=10)
    assert off["colour"] > 1.5 and off["tone"] > 1
    assert full["colour"] < 0.3 and full["tone"] < 0.3
    assert colour["colour"] < 0.3 and colour["tone"] > 4 * full["tone"]       # the lightness is free
    assert light["tone"] < 0.3 and light["colour"] > 0.6 * off["colour"]      # the colour is free
    assert full["colour"] < half["colour"] < off["colour"]


def test_detail_hold(source, tmp_path):
    full = {"lead_in": [], "cycles": {"A": [{"op": "compress", "format": "jpeg", "quality": 25},
                                            {"op": "resize", "method": "area", "width": 96},
                                            {"op": "resize", "method": "lanczos", "width": "loop"}]}}
    r = _recipe(**full, hold_detail=100)
    assert r.slug().endswith("_src_d100") and _recipe(**full, hold_method="classic", hold_detail=100).code() == _recipe(**full, hold_method="classic").code()

    def run(**kw):
        res = run_pass(_recipe(**full, **kw), source, tmp_path / "out", device=torch.device("cpu"), batch_size=4, contact=False)
        return read(res.folder)[12]
    plain, held = run(), run(hold_detail=100)
    assert held["detail"] > plain["detail"] + 10          # the finest detail put back
    assert held["detail"] < 105                            # not past the source's
    assert held["colour"] < 0.4 and abs(held["contrast"] - 100) < 4   # the colour hold's work stays


def test_antiring():
    from faceloop.kernels import KernelResizer, antiring
    r = KernelResizer()
    x = torch.full((1, 1, 8, 16), 0.3)
    x[..., 8:] = 0.7                                   # a hard edge, mid-grey
    for m in ("lanczos", "bicubic", "ewa_lanczos"):
        for w, h in ((48, 24), (6, 3), (40, 3)):       # enlarging, shrinking, both
            y = r.resize(x, w, h, m)
            assert float(y.max()) > 0.7 + 1e-3 or float(y.min()) < 0.3 - 1e-3 or w < 16
            c = antiring(y, x, 1)
            assert 0.3 - 1e-6 <= float(c.min()) and float(c.max()) <= 0.7 + 1e-6
            assert torch.allclose(antiring(y, x, 0), y)
    rec = _recipe(cycles={"A": [{"op": "resize", "method": "lanczos", "width": 48, "antiring": 0.75},
                                {"op": "resize", "method": "lanczos", "width": "loop"}]})
    assert "lancar0p75" in rec.slug()
    with pytest.raises(RecipeError):
        _recipe(cycles={"A": [{"op": "resize", "method": "area", "width": 48, "antiring": 1}]})
    with pytest.raises(RecipeError):
        _recipe(cycles={"A": [{"op": "resize", "method": "lanczos", "width": 48, "antiring": 2}]})


def test_soft_clip_rolls_off_overshoot():
    from faceloop.colour import Transfer
    from faceloop.engine import soft_clip
    y = torch.tensor([-0.2, -0.01, 0.0, 0.2, 0.5, 0.9, 1.0, 1.01, 1.3])
    s = soft_clip(y, 8)
    assert torch.all(s >= 0) and torch.all(s <= 1)
    assert torch.all(s[1:] >= s[:-1])                       # keeps the order
    assert torch.equal(s[3:6], y[3:6])                      # untouched away from the ends
    assert s[-2] < s[-1] and s[1] > s[0]                    # overshoot keeps a shape instead of a plateau
    t = Transfer()
    lin = soft_clip(t.decode(y.clamp(0, 1)), 8, t)
    assert torch.allclose(lin[3:6], t.decode(y[3:6]))


def test_soft_clip_setting():
    off = _recipe()
    on = _recipe(soft_clip=8)
    assert Recipe.from_dict(on.to_dict()).soft_clip == 8
    assert on.code() != off.code() and "sc8" in on.slug() and "sc" not in off.slug().split("_")[-1]
    assert _recipe(soft_clip=0).code() == off.code()
    for bad in (-1, 17, 2.5, True):
        with pytest.raises(RecipeError):
            _recipe(soft_clip=bad)
    assert any("soft clip" in d["what"] for d in recipe_differences(off.to_dict(), on.to_dict()))


def test_soft_clip_in_a_pass(tmp_path):
    """A Lanczos loop on hard edges: cut flat, the halos sit at 0 and 255;
    rolled off, they don't reach them."""
    from faceloop.engine import run_pass, save_dir
    src = tmp_path / "edges"
    src.mkdir()
    for i in range(3):
        a = np.zeros((96, 128, 3), np.uint8)
        a[16 + i:60, 20:70 + 2 * i] = 255
        a[30:80, 90 - i:120] = (255, 255, 255)
        Image.fromarray(a).save(src / f"f{i:03d}.png")
    def run(sc, name):
        r = _recipe(soft_clip=sc, hold_method="off", light="encoded",
                    cycles={"A": [{"op": "resize", "method": "lanczos", "width": 48},
                                  {"op": "resize", "method": "lanczos", "width": "loop"}]},
                    iterations=4, save_every=4, finish=[], output={"format": "png"})
        res = run_pass(r, src, tmp_path / name, device=torch.device("cpu"), batch_size=3)
        return np.stack([np.asarray(Image.open(p)) for p in sorted(save_dir(res.folder, 4).iterdir())])
    flat, soft = run(0, "a"), run(8, "b")
    assert soft.min() > 0 and soft.max() < 255
    assert (flat == 0).sum() + (flat == 255).sum() > (soft <= 1).sum() + (soft >= 254).sum()


def test_gpu_paths_use_no_float64():
    """Apple's GPU (MPS) has no float64: anti-ringing, soft clip, smooth
    chroma, grain and the OKLab holds must not make any off the CPU. Run on
    the meta device under a check that refuses float64 there, as MPS does."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from faceloop.chroma import subsample
    from faceloop.colour import linear_from_oklab, oklab_from_linear
    from faceloop.engine import soft_clip
    from faceloop.kernels import antiring

    class NoF64(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in (out if isinstance(out, (tuple, list)) else [out]):
                if isinstance(t, torch.Tensor) and t.device.type != "cpu" and t.dtype == torch.float64:
                    raise TypeError(f"float64 on {t.device} from {func}")
            return out

    x = torch.rand(1, 3, 12, 16, device="meta")
    with NoF64():
        antiring(torch.rand(1, 3, 30, 40, device="meta"), x, 0.75)
        antiring(torch.rand(1, 3, 5, 7, device="meta"), x, 1.0)
        soft_clip(x, 8)
        for up in ("nearest", "bilinear", "cosited"):
            subsample(x, "420", up=up)
        linear_from_oklab(oklab_from_linear(x))

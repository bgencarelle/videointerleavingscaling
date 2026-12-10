"""The finish's landing on the source size, with a chosen filter."""
import numpy as np
import pytest
import torch
from PIL import Image

from faceloop.engine import run_pass, save_dir
from faceloop.recipe import Recipe, RecipeError

BASE = {"lead_in": [{"op": "resize", "method": "area", "width": 24}], "pattern": ["A"], "iterations": 2,
        "save_every": 2, "cycles": {"A": [{"op": "xbr", "scale": 2}, {"op": "resize", "method": "area", "width": "loop"}]},
        "finish": [{"op": "xbr", "scale": 4}]}


def test_area_keeps_old_names_and_codes():
    a = Recipe.from_dict(BASE)
    b = Recipe.from_dict({**BASE, "land_method": "area"})
    assert a.slug() == b.slug() and a.ident() == b.ident() and "land_method" not in a.to_dict()


def test_another_filter_is_another_pass():
    a = Recipe.from_dict(BASE)
    f = Recipe.from_dict({**BASE, "land_method": "fit_lanczos"})
    assert f.ident() != a.ident() and "tofitlanc" in f.slug()
    assert Recipe.from_dict(f.to_dict()).land_method == "fit_lanczos"
    # without landing the filter means nothing
    off = Recipe.from_dict({**BASE, "land_on_source": False})
    assert Recipe.from_dict({**BASE, "land_on_source": False, "land_method": "fit_lanczos"}).ident() == off.ident()
    with pytest.raises(RecipeError):
        Recipe.from_dict({**BASE, "land_method": "nearest"})


def test_a_pass_lands_with_it(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    for i in range(2):
        Image.fromarray(rng.integers(0, 256, (36, 50, 3)).astype(np.uint8)).save(src / f"f{i}.png")
    outs = {}
    for m in ("area", "fit_lanczos"):
        r = Recipe.from_dict({**BASE, "land_method": m, "output": {"format": "png"}})
        res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), contact=False)
        f = sorted(save_dir(res.folder, 2).glob("*.png"))[0]
        outs[m] = np.asarray(Image.open(f)).astype(float)
        assert outs[m].shape == (36, 50, 3)
    assert np.abs(outs["area"] - outs["fit_lanczos"]).mean() > 0.5   # the filter is used

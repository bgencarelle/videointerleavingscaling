"""How the chroma step brings the colour back: blocks (as before), smooth,
co-sited."""
import torch

from faceloop.chroma import subsample
from faceloop.recipe import Recipe, RecipeError, _step_slug as step_slug


def _ramp(h=16, w=24):
    x = torch.zeros(1, 3, h, w)
    x[:, 0] = torch.linspace(0, 1, w).view(1, -1)          # red across
    x[:, 2] = torch.linspace(1, 0, h).view(-1, 1)          # blue down
    x[:, 1] = 0.4
    return x


def test_nearest_is_the_old_blocks():
    assert torch.equal(subsample(_ramp(), "420", up="nearest"), subsample(_ramp(), "420"))


def test_smooth_ups_follow_a_ramp_closer_than_blocks():
    x = _ramp(32, 48)
    for mode in ("420", "422", "411", "410"):
        errs = {u: (subsample(x, mode, up=u) - x).abs().mean().item() for u in ("nearest", "bilinear", "cosited")}
        assert errs["bilinear"] < errs["nearest"], (mode, errs)
        assert errs["cosited"] < errs["nearest"], (mode, errs)


def test_flat_colour_is_kept_by_every_up():
    x = torch.ones(2, 3, 9, 11) * torch.tensor([0.8, 0.3, 0.5]).view(1, 3, 1, 1)
    for u in ("nearest", "bilinear", "cosited"):
        assert (subsample(x, "410", up=u) - x).abs().max() < 2 / 255


def _recipe(chroma):
    return Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 96}],
                             "cycles": {"A": [chroma]}, "pattern": ["A"], "iterations": 4, "save_every": 4, "finish": []})


def test_recipe_takes_up_and_names_it():
    old = _recipe({"op": "chroma", "mode": "420"})
    assert _recipe({"op": "chroma", "mode": "420", "up": "nearest"}).code() == old.code()
    assert _recipe({"op": "chroma", "mode": "420", "up": "bilinear"}).code() != old.code()
    assert step_slug({"op": "chroma", "mode": "420"}) == "c420"
    assert step_slug({"op": "chroma", "mode": "420", "up": "cosited"}) == "c420cs"
    try:
        _recipe({"op": "chroma", "up": "cubic"})
    except RecipeError:
        pass
    else:
        raise AssertionError("cubic isn't a chroma up")

"""ffmpeg's gblur takes the whole program down on frames one pixel wide and
up to three high: faceloop never hands it frames under 4 pixels a side, and
says so in the plan before a pass starts."""
import pytest
import torch

from faceloop.enhance import enhance, too_small
from faceloop.recipe import RecipeError


def test_gblur_refuses_tiny_frames_instead_of_crashing():
    soft = {"op": "enhance", "mode": "gblur"}
    for h, w in ((1, 1), (2, 1), (3, 1), (3, 40)):
        with pytest.raises(RecipeError, match="crashes on frames this small"):
            enhance(torch.rand(1, 3, h, w), soft)
    assert enhance(torch.rand(1, 3, 4, 4), soft).shape == (1, 3, 4, 4)
    assert too_small({"op": "enhance", "mode": "unsharp"}, 1, 1) is None   # the others take any size
    assert too_small({"op": "enhance", "mode": "cas"}, 1, 1) is None


def test_the_plan_says_so_before_the_pass():
    from faceloop.engine import plan_sizes
    from faceloop.recipe import Recipe
    from faceloop.sizes import Size
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 3}],
                          "cycles": {"A": [{"op": "enhance", "mode": "gblur"}]},
                          "pattern": ["A"], "iterations": 1, "save_every": 1, "finish": []})
    row = plan_sizes(r, Size(30, 40))["cycles"]["A"][0]
    assert "gblur crashes" in row["note"] and "would stop here" in row["note"]

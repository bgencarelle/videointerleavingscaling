"""Colour conversions (recolour.py): the steps after one work on the
converted picture; the part converts it back at its end."""
import pytest
import torch

import faceloop.engine as E
from faceloop.colour import Transfer
from faceloop.kernels import KernelResizer
from faceloop.recipe import Recipe, RecipeError
from faceloop.recolour import MODES, apply
from faceloop.sizes import Size


@pytest.mark.parametrize("mode", MODES)
def test_each_converts_back(mode):
    x = torch.rand(2, 3, 16, 16) * 0.6 + 0.2   # mild colours: nothing clipped
    y = apply(x, {"mode": mode})
    assert (y - x).abs().max() > 0.01
    assert (apply(y, {"mode": mode}, back=True) - x).abs().max() < 1e-4


def _ctx(hold="off"):
    return E.StepContext(src=Size(32, 32), transfer=Transfer(), light="encoded", rounding="srgb",
                         resizer=KernelResizer(), models=None, hold_method=hold)


def _pic():
    x = torch.rand(1, 3, 32, 32) * 0.6 + 0.2
    return (x * 255).round() / 255


def test_a_part_converts_back_before_handing_on():
    x = _pic()
    steps = [{"op": "colour", "mode": "swap", "order": "gbr"}, {"op": "colour", "mode": "negative"}]
    assert torch.equal(E.run_steps(x, steps, _ctx(), None), x)
    # the steps between work on the converted picture: a nearest shrink-grow is the same, just converted
    seen = []
    E.run_steps(x, [steps[1], {"op": "mirror", "axis": "x"}], _ctx(), None, lambda i, t: seen.append(t))
    assert torch.allclose(seen[0], 1 - x, atol=1e-6)


def test_kept_stays_converted():
    x = _pic()
    y = E.run_steps(x, [{"op": "colour", "mode": "negative", "undo": False}], _ctx(), None)
    assert torch.allclose(y, 1 - x, atol=1e-6)


def test_the_hold_runs_after_converting_back_not_on_the_negative():
    # a blur on the negative, classic hold: had the hold run on the negative against
    # the input it would have pulled the frames to grey; after converting back it keeps them
    x = _pic()
    ctx = _ctx("classic")
    ctx.cycle = 3
    y = E.run_cycle(x, [{"op": "colour", "mode": "negative"},
                        {"op": "resize", "method": "area", "width": 8}, {"op": "resize", "method": "bicubic", "width": 32}], ctx)
    assert abs(float(y.mean() - x.mean())) < 2 / 255


def test_recipe_checks():
    base = {"lead_in": [], "pattern": ["A"], "iterations": 1, "save_every": 1, "finish": []}
    Recipe.from_dict(base | {"cycles": {"A": [{"op": "colour", "mode": "hue", "angle": 90}]}}).validate(set())
    for bad in ({"op": "colour", "mode": "sepia"}, {"op": "colour", "mode": "negative", "width": 10},
                {"op": "colour", "mode": "swap", "order": "rgx"}, {"op": "colour", "mode": "negative", "channel": "r"}):
        with pytest.raises(RecipeError):
            Recipe.from_dict(base | {"cycles": {"A": [bad]}}).validate(set())


def test_the_sheets_show_what_the_part_hands_on():
    """The captures end with the frames converted back and turned back (the
    revert at the part's end gets a column of its own), not the turned ones."""
    x = _pic()
    steps = [{"op": "colour", "mode": "negative"}, {"op": "rotate", "angle": 90}]
    seen = {}
    y = E.run_steps(x, steps, _ctx(), None, lambda i, t: seen.__setitem__(i, t))
    assert sorted(seen) == [0, 1, 2]
    assert seen[1].shape[-2:] == (32, 32) and torch.equal(seen[2], y) and torch.equal(y, x)
    assert E.part_reverts(steps) == ["colour back from negative", "turn 90° undone"]
    assert E.revert_label(steps).startswith("back (automatic): colour back")
    assert E.part_reverts([{"op": "colour", "mode": "negative", "undo": False}]) == []
    assert E.part_reverts([{"op": "mirror"}, {"op": "mirror"}]) == []    # back upright by themselves
    seen.clear()
    E.run_steps(x, [{"op": "resize", "method": "area", "width": 16}], _ctx(), None, lambda i, t: seen.__setitem__(i, t))
    assert sorted(seen) == [0]


def test_the_plan_has_a_row_for_the_revert():
    r = Recipe.from_dict({"lead_in": [], "pattern": ["A"], "iterations": 1, "save_every": 1, "finish": [],
                          "cycles": {"A": [{"op": "colour", "mode": "lab"}, {"op": "rotate", "angle": 90},
                                           {"op": "resize", "method": "area", "width": 16}]}})
    p = E.plan_sizes(r, Size(32, 24))
    back = p["cycles"]["A"][-1]["back"]
    assert "colour back from Lab as RGB, then turn 90° undone" in back["note"]
    assert back["width"] > back["height"] and back["from"][0] < back["from"][1]   # turned back upright
    assert back["from"] == [p["cycles"]["A"][-1]["width"], p["cycles"]["A"][-1]["height"]]

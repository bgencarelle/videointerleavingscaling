"""Colour conversions (recolour.py): the steps after one work on the
converted picture; the part converts it back at its end."""
import math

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


def test_oklab_and_friends_are_right():
    from faceloop.recolour import to_space
    red = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)
    L, a, b = to_space(red, "oklab")[0, :, 0, 0] * torch.tensor([1, 0.8, 0.8]) - torch.tensor([0, 0.4, 0.4])
    assert abs(L - 0.62796) < 1e-3 and abs(a - 0.22486) < 1e-3 and abs(b - 0.12585) < 1e-3   # Ottosson's values
    white = torch.ones(1, 3, 1, 1)
    assert torch.allclose(to_space(white, "oklab")[0, :, 0, 0], torch.tensor([1.0, 0.5, 0.5]), atol=1e-3)
    assert torch.allclose(to_space(white, "hsl")[0, :, 0, 0], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)
    y = to_space(torch.tensor([0.0, 0.0, 1.0]).view(1, 3, 1, 1), "yiq")[0, :, 0, 0]
    assert abs(y[0] - 0.114) < 1e-4
    hue = to_space(red, "oklch")[0, 2, 0, 0]
    assert abs(float(hue) - math.atan2(0.12585, 0.22486) / (2 * math.pi)) < 1e-3


@pytest.mark.parametrize("space", ["ycc", "lab", "oklab", "yiq"])
def test_hue_turns_in_each_space_and_back(space):
    x = torch.rand(2, 3, 8, 8) * 0.4 + 0.3
    st = {"mode": "hue", "angle": 40, "space": space}
    y = apply(x, st)
    assert (y - x).abs().max() > 0.005 and (apply(y, st, back=True) - x).abs().max() < 1e-4
    from faceloop.recolour import to_space
    lum = {"ycc": "ycc", "lab": "lab", "oklab": "oklab", "yiq": "yiq"}[space]
    assert (to_space(y, lum)[:, 0] - to_space(x, lum)[:, 0]).abs().max() < 1e-4   # its lightness stays


@pytest.mark.parametrize("space", ["rgb", "ycc", "lab", "oklab", "lch", "oklch", "hsv", "hsl", "yiq"])
def test_adjust_one_channel_and_back(space):
    from faceloop.recolour import to_space
    x = torch.rand(2, 3, 8, 8) * 0.4 + 0.3
    st = {"mode": "adjust", "space": space, "channel": 1, "scale": 0.8, "offset": 0.05}
    y = apply(x, st)
    assert (y - x).abs().max() > 0.002 and (apply(y, st, back=True) - x).abs().max() < 1e-4
    t0, t1 = to_space(x, space), to_space(y, space)
    assert torch.allclose(t1[:, 1], t0[:, 1] * 0.8 + 0.05, atol=1e-4) and torch.allclose(t1[:, 0], t0[:, 0], atol=1e-4)


def test_new_colour_checks_text_and_ramp():
    from faceloop.recolour import describe, slug
    base = {"lead_in": [], "pattern": ["A"], "iterations": 3, "save_every": 1, "finish": []}
    ok = lambda st: Recipe.from_dict({**base, "cycles": {"A": [{"op": "colour", **st}]}})   # noqa: E731
    ok({"mode": "adjust", "space": "oklch", "channel": 2, "offset": 0.25})
    ok({"mode": "hue", "angle": 10, "space": "oklab", "ramp": {"angle": {"to": 90, "cycles": 3}}})
    for bad in ({"mode": "adjust", "space": "cmyk"}, {"mode": "adjust", "channel": 3}, {"mode": "adjust", "scale": 0},
                {"mode": "adjust", "offset": 2}, {"mode": "hue", "space": "hsv"}, {"mode": "lab", "space": "lab"}):
        with pytest.raises(RecipeError):
            ok(bad)
    assert describe({"mode": "adjust", "space": "oklch", "channel": 2, "scale": 1, "offset": 0.25}) == "OKLCh h +0.25"
    assert describe({"mode": "hue", "angle": 30, "space": "lab"}) == "hue 30° in Lab"
    assert slug({"mode": "adjust", "space": "lab", "channel": 0}) == "kadjlabLx1.25"
    assert slug({"mode": "oklch"}) == "kasOKLCh" and slug({"mode": "hue", "angle": 30}) == "khue30"


def test_a_ramped_hue_turn_goes_back_with_its_own_angle():
    x = ((torch.rand(1, 3, 32, 32) * 0.1 + 0.45) * 255).round() / 255   # soft colours: nothing clipped
    ctx = _ctx()
    ctx.cycle = 2
    st = {"op": "colour", "mode": "hue", "angle": 0, "space": "oklab", "ramp": {"angle": {"to": 120, "cycles": 3}}}
    y = E.run_steps(x, [st], ctx, None)
    assert (y - x).abs().max() < 2 / 255

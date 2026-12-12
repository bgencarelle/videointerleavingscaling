"""Gaps & holes (op "gaps"): its own step, out of resize. Steps made before
(the resize method gaps, cut & stretch left as holes) load as it and make
the same pixels, codes and folder names (recipe.gaps_form, gaps_from_old)."""
import copy

import pytest
import torch
from PIL import Image

import faceloop.engine as E
from faceloop.recipe import Recipe, RecipeError, _ident_step, _step_slug, gaps_form, gaps_from_old, gaps_text, unheld
from tests.test_core import _make_source

BASE = {"lead_in": [{"op": "resize", "method": "area", "width": 32}],
        "finish": [{"op": "resize", "method": "lanczos", "width": "source"}],
        "pattern": ["A"], "iterations": 3, "save_every": 3, "hold_method": "classic"}
OLD = [
    {"op": "resize", "method": "gaps", "width": 64, "gap": 2},
    {"op": "resize", "method": "gaps", "width": 64, "gap_lines": "rows", "gap_level": 30, "gap_at": "start"},
    {"op": "resize", "method": "gaps", "width": 64, "transparent": 50, "gap_level": "picture"},
    {"op": "resize", "method": "gaps", "cell": 5, "gap": 2, "gap_lines": "columns", "gap_at": "start"},
    {"op": "resize", "method": "gaps", "cell": 4, "transparent": True},
    {"op": "slice", "fill": "holes", "band": 2, "lines": "both", "level": 200, "shift": 1},
]


def _old_recipe(step):
    """The recipe as it ran before: built without from_dict's conversion."""
    d = copy.deepcopy(BASE)
    cyc = [step] + ([{"op": "resize", "method": "area", "width": "loop"}] if step.get("width") else [])
    return Recipe(lead_in=d["lead_in"], cycles={"A": cyc}, pattern=["A"], iterations=3, save_every=3,
                  finish=d["finish"], hold_method="classic")


@pytest.mark.parametrize("old", OLD)
def test_old_steps_load_as_gaps_and_run_the_same(tmp_path, old):
    src, _ = _make_source(tmp_path)
    before = _old_recipe(old)
    after = Recipe.from_dict(before.to_dict())
    assert after.cycles["A"][0]["op"] == "gaps"
    assert after.code() == before.code() and after.slug() == before.slug()
    a = E.run_pass(before, src, tmp_path / "a", device=torch.device("cpu"), contact=False)
    b = E.run_pass(after, src, tmp_path / "b", device=torch.device("cpu"), contact=False)
    assert a.folder.name == b.folder.name
    fa = sorted(E.save_dir(a.folder, 3).iterdir())
    assert fa and all(f.read_bytes() == (E.save_dir(b.folder, 3) / f.name).read_bytes() for f in fa)


def test_the_new_step_in_place_is_not_held():
    st = {"op": "gaps", "band": 2, "of": 4}
    assert unheld(st) and not unheld({**st, "held": True})
    assert gaps_form(st)["op"] == "slice" and gaps_form({**st, "held": True})["op"] == "resize"
    assert gaps_form({"op": "gaps", "width": 64})["method"] == "gaps"
    assert _ident_step(st) != _ident_step({**st, "held": True})


def test_checks():
    def r(st):
        return Recipe.from_dict({**BASE, "cycles": {"A": [st]}})
    r({"op": "gaps"})
    r({"op": "gaps", "band": 4, "shift": 2, "lines": "rows", "ramp": {"band": {"to": 1, "cycles": 3}}})
    r({"op": "gaps", "width": 64, "gap": 3, "lines": "columns", "at": "start", "level": 9})
    for bad in ({"op": "gaps", "gap": 2}, {"op": "gaps", "width": 64, "band": 2}, {"op": "gaps", "held": True, "shift": 1},
                {"op": "gaps", "lines": "grid"}, {"op": "gaps", "width": 64, "ramp": {"gap": {"to": 2, "cycles": 3}}},
                {"op": "gaps", "level": "picture"}, {"op": "gaps", "cut": 3}, {"op": "gaps", "width": 64, "gap": 40}):
        with pytest.raises(RecipeError):
            r(bad)
    assert gaps_text({"op": "gaps"}) == "holes: 1 of 3 bands of 1 columns and rows (last) of black"
    assert gaps_text({"op": "gaps", "width": 64, "gap": 2, "lines": "rows"}).startswith("gaps of 2 px between rows")


def test_a_held_recipe_round_trips_and_new_ones_keep_their_own_form():
    old = {"op": "resize", "method": "gaps", "cell": 4}
    new = gaps_from_old(old)
    assert new == {"op": "gaps", "held": True, "band": 1, "of": 4, "cut": 1, "lines": "both"}
    assert gaps_from_old(new) is new and _step_slug(new) == _step_slug(old)


def test_see_through_holes_save_an_alpha(tmp_path):
    src, _ = _make_source(tmp_path)
    r = Recipe.from_dict({**BASE, "cycles": {"A": [{"op": "gaps", "band": 2, "transparent": True}]},
                          "output": {"format": "png"}})
    assert r.makes_alpha()
    res = E.run_pass(r, src, tmp_path / "o", device=torch.device("cpu"), contact=False)
    im = Image.open(next(E.save_dir(res.folder, 3).glob("*.png")))
    assert im.mode == "RGBA"

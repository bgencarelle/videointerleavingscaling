"""A preset as a cycle: the whole preset (its lead-in, n of its cycles, its
finish) runs as one cycle of the pass, and hands on wherever it ends."""
import copy

import numpy as np
import pytest
import torch
from PIL import Image

from faceloop.engine import plan_sizes, run_pass, save_dir, simulate_pattern
from faceloop.recipe import Recipe, RecipeError, preset_differs
from faceloop.sizes import Size

SUB = {"name": "sub", "lead_in": [{"op": "resize", "method": "area", "width": 48}],
       "cycles": {"A": [{"op": "resize", "method": "nearest", "width": 24}, {"op": "resize", "method": "bicubic", "width": "loop"}],
                  "B": [{"op": "compress", "format": "jpeg", "quality": 40}]},
       "pattern": ["A", "B"], "iterations": 4, "save_every": 4,
       "finish": [{"op": "resize", "method": "bicubic", "width": 80}], "land_on_source": False, "hold_method": "off"}


def _outer(n=4, once=False, **kw):
    d = {"name": "outer", "lead_in": [], "cycles": {"P": [{"op": "preset", "name": "sub", "recipe": copy.deepcopy(SUB),
                                                         "cycles": n, **({"once": True} if once else {})}]},
         "pattern": ["P"], "iterations": 1, "save_every": 1, "finish": [], "land_on_source": False, "hold_method": "off",
         "output": {"format": "png"}}
    d.update(kw)
    return d


def _frames(tmp_path, n=3):
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(3)
    for i in range(n):
        Image.fromarray((rng.random((72, 96, 3)) * 255).astype(np.uint8)).save(src / f"f{i:03d}.png")
    return src


def _saved(folder, cycle):
    return [np.asarray(Image.open(p)) for p in sorted(save_dir(folder, cycle).glob("*.png"))]


@pytest.mark.parametrize("hold", ["off", "source"])
def test_a_preset_cycle_makes_what_the_preset_makes_on_its_own(tmp_path, hold):
    """On the source, with nothing before it: the same pixels as the preset
    run as a pass of its own for that many cycles."""
    src = _frames(tmp_path)
    alone = Recipe.from_dict({**SUB, "iterations": 4, "save_every": 4, "hold_method": hold, "output": {"format": "png"}})
    a = run_pass(alone, src, tmp_path / "a", device=torch.device("cpu"))
    nested = Recipe.from_dict(_outer(4, hold_method=hold, cycles={"P": [{"op": "preset", "name": "sub", "recipe": {**SUB, "hold_method": hold},
                                                                          "cycles": 4}]}))
    b = run_pass(nested, src, tmp_path / "b", device=torch.device("cpu"))
    x, y = _saved(a.folder, 4), _saved(b.folder, 1)
    assert len(x) == len(y) == 3
    for p, q in zip(x, y):
        assert p.shape == q.shape == (60, 80, 3)
        assert np.array_equal(p, q)


def test_once_runs_only_the_first_time(tmp_path):
    src = _frames(tmp_path)
    d = _outer(2, once=True, lead_in=[{"op": "resize", "method": "area", "width": 64}], pattern=["P", "C"], iterations=4, save_every=2,
               cycles={"P": _outer(2, once=True)["cycles"]["P"], "C": [{"op": "enhance", "mode": "unsharp"}]})
    r = Recipe.from_dict(d)
    assert [r.runs("P", i) for i in range(1, 5)] == [True, False, False, False]
    assert all(r.runs("C", i) for i in range(1, 5))
    sim = simulate_pattern(r, Size(96, 72))
    assert sim["stable"] and sim["end"] == Size(80, 60)
    res = run_pass(r, src, tmp_path / "o", device=torch.device("cpu"), step_sheets=True)
    assert _saved(res.folder, 4)[0].shape == (60, 80, 3)
    assert list((res.folder / "contact").glob("*.webp"))   # its sheets: the preset as one step
    every = Recipe.from_dict({**d, "cycles": {**d["cycles"], "P": _outer(2)["cycles"]["P"]}})
    assert every.code() != r.code() and every.slug() != r.slug()
    assert "subx2once" in r.slug() and "subx2+" in every.slug()   # the preset by name, how many, once


def test_sizes_follow_the_preset_through(tmp_path):
    r = Recipe.from_dict(_outer(3, lead_in=[{"op": "resize", "method": "area", "width": 64}]))
    ps = plan_sizes(r, Size(96, 72))
    row = ps["cycles"]["P"][0]
    assert (row["from"], [row["width"], row["height"]]) == ([64, 48], [80, 60])
    assert row["preset"]["biggest"] == [80, 60] and "choices" not in row
    # a long one is followed quickly (its sizes come round again)
    big = Recipe.from_dict(_outer(99_999))
    assert simulate_pattern(big, Size(96, 72))["end"] == Size(80, 60)


@pytest.mark.parametrize("change, why", [
    (lambda d: d["cycles"]["P"][0].update(cycles=1), "at least one round"),
    (lambda d: d["cycles"]["P"].append({"op": "resize", "method": "area", "width": "loop"}), "alone in it"),
    (lambda d: d.update(finish=copy.deepcopy(d["cycles"]["P"])), "not in the finish"),
    (lambda d: d["cycles"]["P"][0]["recipe"].update(pattern=["Z"]), "its preset"),
    (lambda d: d["cycles"]["P"][0].update(extra=1), "takes no extra"),
    (lambda d: d["cycles"]["P"][0]["recipe"]["cycles"].update(
        B=copy.deepcopy(d["cycles"]["P"])), "preset cycle of its own"),
])
def test_bad_preset_cycles_are_refused(change, why):
    d = _outer(2)
    change(d)
    with pytest.raises(RecipeError, match=why):
        Recipe.from_dict(d)


def test_what_counts_for_the_code():
    base = Recipe.from_dict(_outer(2))
    renamed = _outer(2)
    renamed["cycles"]["P"][0]["name"] = "other"
    renamed["cycles"]["P"][0]["recipe"].update(name="other", iterations=99, save_every=3)
    assert Recipe.from_dict(renamed).code() == base.code()    # names and its own cycles total: not the pixels
    more = _outer(4)
    assert Recipe.from_dict(more).code() != base.code()
    steps = _outer(2)
    steps["cycles"]["P"][0]["recipe"]["finish"][0]["method"] = "lanczos"
    assert Recipe.from_dict(steps).code() != base.code()
    # its own settings for a whole pass aren't used: said, not counted
    held = _outer(2)
    held["cycles"]["P"][0]["recipe"]["hold_method"] = "curves"
    assert Recipe.from_dict(held).code() == base.code()
    assert preset_differs(held["cycles"]["P"][0], Recipe.from_dict(held))


def test_its_steps_count_as_the_pass_s():
    d = _outer(2)
    d["cycles"]["P"][0]["recipe"]["cycles"]["B"] = [{"op": "resize", "method": "gaps", "transparent": True}]
    r = Recipe.from_dict(d)
    assert r.makes_alpha()
    assert any("preset sub" in w for w, _ in r.all_steps())
    assert Recipe.from_dict(r.to_dict()).code() == r.code()

"""The source hold (hold_method "source", the default for new recipes):
after every step, lead-in and finish included, each frame's coarse colour
goes back to its own source frame, area-scaled to the step's size. Against a
fixed reference nothing piles up, not even what steps do to each other."""
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import faceloop.engine as E
from faceloop.recipe import Recipe


def _face(w=96, h=128, seed=0):
    """A smooth, colourful picture with darks (noise can't survive any loop)."""
    g = torch.Generator().manual_seed(seed)
    small = torch.rand(1, 3, 6, 5, generator=g)
    small[0, :, 0, 0] = 0.02
    x = torch.nn.functional.interpolate(small, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1)
    return (x[0] * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()


@pytest.fixture
def src(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    for i in range(3):
        Image.fromarray(_face(seed=i)).save(d / f"f{i:03d}.png")
    return d


def _run(src, tmp_path, recipe, name):
    out = tmp_path / name
    shutil.rmtree(out, ignore_errors=True)
    res = E.run_pass(Recipe.from_dict(recipe), src, out, models=None, device=torch.device("cpu"))
    files = sorted(Path(res.folder).rglob("f000.png"))
    return np.asarray(Image.open(files[-1]).convert("RGB")).astype(float)


def _recipe(cycle, hold, n=30, **kw):
    return {"lead_in": [{"op": "resize", "method": "area", "width": 48}], "cycles": {"A": cycle}, "pattern": ["A"],
            "iterations": n, "save_every": n, "finish": [], "hold_method": hold, "light": "linear",
            "output": {"format": "png"}, "land_on_source": False, **kw}


LOOP = [{"op": "resize", "method": "area", "width": 24}, {"op": "compress", "format": "jpeg", "quality": 30},
        {"op": "resize", "method": "bicubic", "width": 48}]


def test_the_colours_stay_the_sources(src, tmp_path):
    want = np.asarray(Image.open(src / "f000.png").resize((48, 64), Image.BOX)).astype(float)
    got = _run(src, tmp_path, _recipe(LOOP, "source"), "source")
    old = _run(src, tmp_path, _recipe(LOOP, "classic"), "classic")
    drift = lambda a: np.abs(a.mean((0, 1)) - want.mean((0, 1))).max()   # noqa: E731
    assert drift(got) < 1.0                     # the whole picture's colour, after 30 lossy cycles
    assert drift(got) < drift(old) / 3          # the old style drifts (codec noise brightened by the resizes)
    # region by region, at the hold's own blocks (1/8 of the smallest width it meets: 24 px -> 3 across)
    coarse = lambda a: a.reshape(4, 16, 3, 16, 3).mean((1, 3))   # noqa: E731
    assert np.abs(coarse(got) - coarse(want)).max() < 2
    assert np.abs(coarse(old) - coarse(want)).max() > 10


def test_turned_frames_are_held_against_their_turned_source(src, tmp_path):
    """A quarter turn inside the cycle: the reference turns with the frame.
    The hold's blocks are then 3 across the turned frame's smallest width
    (24 px), so 2 across and 3 down the frame as saved."""
    turned = [{"op": "rotate", "angle": 90}, *LOOP[:2], {"op": "resize", "method": "bicubic", "width": 64},
              {"op": "rotate", "angle": 270}]
    want = np.asarray(Image.open(src / "f000.png").resize((48, 64), Image.BOX)).astype(float)

    def blocks(a):
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float()
        return torch.nn.functional.interpolate(t, size=(3, 2), mode="area")[0].numpy()
    got = _run(src, tmp_path, _recipe(turned, "source", n=12), "turned")
    off = _run(src, tmp_path, _recipe(turned, "off", n=12), "turned-off")
    assert np.abs(blocks(got) - blocks(want)).max() < 4        # pulled toward the wrong corners, it wouldn't be
    assert np.abs(blocks(off) - blocks(want)).max() > 15


def test_the_lead_in_and_finish_are_held_too(src, tmp_path, monkeypatch):
    seen = []
    real = E.hold_colour

    def spy(y, x, ctx, stored=False, **kw):
        seen.append((ctx.cycle, ctx.frame0, y.shape[-1]))
        return real(y, x, ctx, stored, **kw)
    monkeypatch.setattr(E, "hold_colour", spy)
    r = _recipe(LOOP, "source", n=2)
    r["lead_in"] = [{"op": "compress", "format": "jpeg", "quality": 20}, {"op": "resize", "method": "area", "width": 48}]
    r["finish"] = [{"op": "resize", "method": "bicubic", "width": 96}]
    _run(src, tmp_path, r, "phases")
    lead = [s for s in seen if s[0] == 0 and s[2] in (96, 48)]
    assert any(w == 96 for _, _, w in lead)            # the lead-in's compression, at the source size
    assert {f for _, f, _ in seen} == {0}              # 3 frames in one batch
    assert Recipe.from_dict(_recipe([{"op": "rotate", "angle": 90}], "source", lead_in=[])).holds_colour() is False
    only_lead = {**_recipe([{"op": "rotate", "angle": 90}], "source"), "lead_in": [{"op": "resize", "method": "area", "width": 48}]}
    assert Recipe.from_dict(only_lead).holds_colour()  # the lead-in alone is enough to hold


def test_frames_are_matched_to_their_own_source(src, tmp_path):
    """Batches of one: each frame gets its own reference, not the first's."""
    r = _recipe(LOOP, "source", n=6)
    out = tmp_path / "own"
    res = E.run_pass(Recipe.from_dict(r), src, out, models=None, device=torch.device("cpu"), batch_size=1)
    for i in range(3):
        want = np.asarray(Image.open(src / f"f{i:03d}.png").resize((48, 64), Image.BOX)).astype(float)
        got = np.asarray(Image.open(sorted(Path(res.folder).rglob(f"f{i:03d}.png"))[-1]).convert("RGB")).astype(float)
        assert np.abs(got.mean((0, 1)) - want.mean((0, 1))).max() < 1.5, i


def test_new_recipes_hold_to_the_source_and_saved_ones_keep_theirs():
    assert Recipe(lead_in=[], cycles={"A": []}, pattern=["A"], iterations=1, save_every=1).hold_method == "source"
    old = {k: v for k, v in _recipe(LOOP, "source").items() if k != "hold_method"}
    assert Recipe.from_dict(old).hold_method == "classic"      # passes made before still reproduce
    a, b = Recipe.from_dict(_recipe(LOOP, "source")), Recipe.from_dict(_recipe(LOOP, "classic"))
    assert a.ident() != b.ident()                              # their own folders

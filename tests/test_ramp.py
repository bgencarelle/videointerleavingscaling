"""Settings that move over the run (ramp.py)."""
import numpy as np
import pytest
import torch
from PIL import Image

from faceloop.ramp import at, resolve
from faceloop.recipe import Recipe, RecipeError


def _recipe(cycle, **kw):
    d = {"lead_in": [{"op": "resize", "method": "area", "width": 48}],
         "cycles": {"A": cycle}, "pattern": ["A"], "iterations": 4, "save_every": 2, "finish": [],
         "output": {"format": "png"}}
    d.update(kw)
    return Recipe.from_dict(d)


def test_at_and_resolve():
    assert [at(80, 20, 4, c) for c in (0, 1, 2, 3, 4, 9)] == [80, 80, 60, 40, 20, 20]
    assert at(80, 20, 1, 0) == 80 and at(80, 20, 1, 1) == 20   # reached by the first cycle; the lead-in starts
    st = {"op": "compress", "format": "jpeg", "quality": 80, "ramp": {"quality": {"to": 21, "cycles": 3}}}
    assert resolve(st, 2) == {"op": "compress", "format": "jpeg", "quality": 50}   # whole numbers, no ramp left
    assert resolve(st, 0)["quality"] == 80 and resolve(st, 7)["quality"] == 21


def test_recipe_checks_ramps():
    jpeg = {"op": "compress", "format": "jpeg", "quality": 80}
    ok = _recipe([{**jpeg, "ramp": {"quality": {"to": 20, "cycles": 40}}}])
    assert ok.code() != _recipe([jpeg]).code() and "rq20by40" in ok.slug()
    for bad in ({"quality": {"to": 0, "cycles": 40}},          # JPEG quality is 1-100: the end is checked too
                {"quality": {"to": 20.5, "cycles": 40}},
                {"quality": {"to": 20, "cycles": 0}},
                {"quality": {"to": 20}},
                {"subsampling": {"to": 1, "cycles": 4}},
                {}):
        with pytest.raises(RecipeError):
            _recipe([{**jpeg, "ramp": bad}])
    with pytest.raises(RecipeError):            # the start must be written on the step
        _recipe([{"op": "compress", "format": "jpeg", "ramp": {"quality": {"to": 20, "cycles": 4}}}])
    with pytest.raises(RecipeError):            # not a key this mode has
        _recipe([{"op": "enhance", "mode": "unsharp", "la": 1.0, "ramp": {"sigma": {"to": 2, "cycles": 4}}}])
    _recipe([{"op": "resize", "method": "lanczos", "width": 24, "blur": 1.0, "ramp": {"blur": {"to": 1.5, "cycles": 4}}},
             {"op": "resize", "method": "lanczos", "width": "loop"}])


def test_hold_ramp_setting():
    st = [{"op": "resize", "method": "area", "width": 24}, {"op": "resize", "method": "bicubic", "width": "loop"}]
    r = _recipe(st, hold_method="source", hold_ramp={"to": 20, "cycles": 10})
    assert r.hold_strength_at(0) == 100 and r.hold_strength_at(10) == 20 and r.hold_strength_at(99) == 20
    assert r.code() != _recipe(st, hold_method="source").code() and "h20by10" in r.slug()
    assert Recipe.from_dict(r.to_dict()).hold_ramp == {"to": 20, "cycles": 10}
    assert _recipe(st, hold_method="source", hold_ramp=None).code() == _recipe(st, hold_method="source").code()
    for bad in ({"to": 120, "cycles": 3}, {"to": 20}, 5):
        with pytest.raises(RecipeError):
            _recipe(st, hold_method="source", hold_ramp=bad)


def _frames(tmp_path, n=3):
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(1)
    for i in range(n):
        Image.fromarray((rng.random((64, 96, 3)) * 255).astype(np.uint8)).save(src / f"f{i:03d}.png")
    return src


def test_a_ramped_pass_matches_its_steps_written_out(tmp_path):
    """A JPEG quality ramp from 90 to 30 by cycle 3: cycles 1-4 run at 90,
    60, 30, 30. Written out cycle by cycle as fixed steps, the same pixels."""
    from faceloop.engine import run_pass, save_dir
    src = _frames(tmp_path)
    ramped = _recipe([{"op": "compress", "format": "jpeg", "quality": 90, "ramp": {"quality": {"to": 30, "cycles": 3}}}],
                     hold_method="off")
    fixed = _recipe(None, cycles={k: [{"op": "compress", "format": "jpeg", "quality": q}]
                                  for k, q in (("A", 90), ("B", 60), ("C", 30))},
                    pattern=["A", "B", "C", "C"], hold_method="off")
    a = run_pass(ramped, src, tmp_path / "a", device=torch.device("cpu"), batch_size=2)
    b = run_pass(fixed, src, tmp_path / "b", device=torch.device("cpu"), batch_size=2)
    for c in (2, 4):
        pa = sorted(save_dir(a.folder, c).iterdir())
        pb = sorted(save_dir(b.folder, c).iterdir())
        assert len(pa) == 3 and all(np.array_equal(np.asarray(Image.open(x)), np.asarray(Image.open(y)))
                                    for x, y in zip(pa, pb))


def test_hold_ramp_lets_drift_in(tmp_path):
    from faceloop.drift import read
    from faceloop.engine import run_pass
    src = _frames(tmp_path)
    st = [{"op": "compress", "format": "jpeg", "quality": 20},
          {"op": "resize", "method": "area", "width": 24}, {"op": "resize", "method": "bicubic", "width": "loop"}]
    held = run_pass(_recipe(st, hold_method="source", iterations=8, save_every=8), src, tmp_path / "a",
                    device=torch.device("cpu"), batch_size=3)
    eased = run_pass(_recipe(st, hold_method="source", iterations=8, save_every=8, hold_ramp={"to": 0, "cycles": 2}),
                     src, tmp_path / "b", device=torch.device("cpu"), batch_size=3)
    assert read(eased.folder)[8]["colour"] > read(held.folder)[8]["colour"]

"""The estimate follows steps that slow down as a loop adds detail (nnedi3)."""
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from faceloop.__main__ import bench, cycle_curve, picture_dependent
from faceloop.recipe import Recipe


def test_cycle_curve():
    # measured part kept, then the average of the last five, never above the ceiling
    c = cycle_curve([1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 2.5], 1.0, 12, ceiling=4.0)
    assert c[:7] == [1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 2.5] and c[7:] == [2.3] * 5
    c = cycle_curve([1.0, 3.0, 5.0, 5.0, 5.0, 5.0], 1.0, 9, ceiling=4.0)
    assert c[6:] == [4.0] * 3
    c = cycle_curve([2.0, 4.0], 2.0, 4)           # times in seconds, base the first cycles'
    assert c == [1.0, 2.0, 1.5, 1.5]
    # steady steps stay steady; never longer than asked
    assert cycle_curve([1.0] * 10, 1.0, 4, ceiling=3.0) == [1.0] * 4
    assert cycle_curve([], 1.0, 3) == [1.0] * 3


def test_picture_dependent():
    assert picture_dependent({"op": "edi", "method": "nnedi3", "scale": 2})
    assert picture_dependent({"op": "edi", "method": "eedi2", "scale": 2})
    assert not picture_dependent({"op": "edi", "method": "dcci", "scale": 2})
    assert not picture_dependent({"op": "xbr", "scale": 4})
    assert not picture_dependent({"op": "resize", "method": "nearest", "width": 30})


def _source(tmp_path, n=6):
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:160, 0:120].astype(np.float32)
    for i in range(n):
        base = 0.5 + 0.3 * np.sin(xx / (9 + i)) * np.cos(yy / 13)
        img = np.stack([base, base * 0.8 + 0.1, 1 - base * 0.7], -1) + rng.normal(0, 0.02, (160, 120, 3))
        Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)).save(tmp_path / f"f{i:04d}.png")
    return tmp_path


def _nnedi3_ready():
    if not shutil.which("c++"):
        return False
    try:
        from faceloop.eedi import _nnedi3_lib, nnedi3_weights
        _nnedi3_lib()
        nnedi3_weights()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _nnedi3_ready(), reason="nnedi3 needs a compiler and its weights")
def test_bench_follows_nnedi3(tmp_path):
    src = _source(tmp_path)
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "nearest", "width": 40}],
                          "cycles": {"A": [{"op": "edi", "method": "nnedi3", "scale": 2, "quality": "best"},
                                           {"op": "xbr", "scale": 2},
                                           {"op": "resize", "method": "nearest", "width": 40}]},
                          "pattern": ["A"], "iterations": 30, "save_every": 15, "finish": []})
    res = bench(r, src, device=torch.device("cpu"), budget=6.0, profile=False)
    lc = res["later_cycles"]
    assert lc and lc["measured_to"] >= 6
    assert lc["ceiling_ms"] and lc["end_ms"] <= lc["ceiling_ms"] + 1e-6
    assert res["sec_per_frame_cycle"] == pytest.approx(lc["average_ms"] / 1000)
    assert any("slows down as the loop adds detail" in n for n in res["notes"])
    from faceloop.eedi import PRESCREEN
    assert PRESCREEN.get() == 2                      # back to the filter's prescreener


def test_bench_steady_recipe_unchanged(tmp_path):
    src = _source(tmp_path)
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 40}],
                          "cycles": {"A": [{"op": "resize", "method": "bicubic", "width": 80},
                                           {"op": "resize", "method": "area", "width": 40}]},
                          "pattern": ["A"], "iterations": 30, "save_every": 15, "finish": []})
    res = bench(r, src, device=torch.device("cpu"), budget=4.0, profile=False)
    assert res["later_cycles"] is None
    assert res["sec_per_frame_cycle"] == res["sec_per_frame_first_cycles"]


@pytest.mark.skipif(not _nnedi3_ready(), reason="nnedi3 needs a compiler and its weights")
def test_prescreen_override_is_scoped():
    from faceloop.eedi import PRESCREEN, nnedi3_2x
    x = torch.rand(1, 3, 24, 24)
    a = nnedi3_2x(x, "fast")
    tok = PRESCREEN.set(0)
    try:
        b = nnedi3_2x(x, "fast")
    finally:
        PRESCREEN.reset(tok)
    c = nnedi3_2x(x, "fast")
    assert torch.equal(a, c) and a.shape == b.shape


def test_step_times_follow_the_sizes_a_pass_runs(tmp_path, monkeypatch):
    # cycle A ends twice the loop's size; B must be timed on those frames, not the lead-in's
    import faceloop.engine as E
    src = _source(tmp_path)
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 40}],
                          "cycles": {"A": [{"op": "resize", "method": "area", "width": 40},
                                           {"op": "xbr", "scale": 2}],
                                     "B": [{"op": "resize", "method": "bicubic", "width": 60}]},
                          "pattern": ["A", "B"], "iterations": 4, "save_every": 4, "finish": []})
    seen = []
    real = E.apply_step
    monkeypatch.setattr(E, "apply_step", lambda x, st, ctx: (seen.append((st["method"] if "method" in st else st["op"],
                                                                         x.shape[-1])), real(x, st, ctx))[1])
    res = bench(r, src, device=torch.device("cpu"), budget=3.0, profile=True)
    widths = {w for m, w in seen if m == "bicubic"}
    assert widths == {80} and [s["step"] for s in res["steps"]][-1].startswith("bicubic")


def test_setup_is_not_counted(tmp_path, monkeypatch):
    # the first time a step meets a size it sets up (an engine chosen, a model
    # converted); the estimate times the run after that
    import time as _t
    import faceloop.engine as E
    src = _source(tmp_path)
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 40}],
                          "cycles": {"A": [{"op": "resize", "method": "area", "width": 20},
                                           {"op": "resize", "method": "bicubic", "width": 40}]},
                          "pattern": ["A"], "iterations": 10, "save_every": 10, "finish": []})
    met = set()
    real = E.apply_step

    def slow_first(x, st, ctx):
        k = (st["method"], tuple(x.shape[-2:]))
        if k not in met:
            met.add(k)
            _t.sleep(1.0)
        return real(x, st, ctx)
    monkeypatch.setattr(E, "apply_step", slow_first)
    res = bench(r, src, device=torch.device("cpu"), budget=3.0, profile=True)
    assert res["sec_per_frame_cycle"] < 0.05 and res["sec_per_frame_lead"] < 0.05
    assert all(s["ms"] < 50 for s in res["steps"])
    assert res["est_seconds"] < 0.05 * 10 * res["frames"]

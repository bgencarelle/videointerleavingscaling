"""Apple's upscalers (faceloop/apple.py) through a stand-in for the Swift
helper that speaks the same protocol (nearest-neighbour, so the result is
known): the bridge, its errors, and the upscaler step that runs it."""
import os
import stat
import sys

import numpy as np
import pytest
import torch

from faceloop import apple

FAKE = r'''
import sys
method, iw, ih, ow, oh = sys.argv[1], *map(int, sys.argv[2:6])
if method == "vt-best":
    sys.stdout.write("error this Mac doesn't support VideoToolbox's super resolution\n"); sys.stdout.flush(); sys.exit(1)
sys.stdout.write(f"ok {method} x{ow // iw}\n"); sys.stdout.flush()
import numpy as np
while True:
    b = sys.stdin.buffer.read(iw * ih * 4)
    if len(b) < iw * ih * 4:
        break
    f = np.frombuffer(b, np.uint8).reshape(ih, iw, 4)
    sys.stdout.buffer.write(f.repeat(oh // ih, 0).repeat(ow // iw, 1).tobytes()); sys.stdout.flush()
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    exe = tmp_path / "faceloop-apple"
    exe.write_text(f"#!{sys.executable}\n" + FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(apple, "_program", lambda: exe)
    monkeypatch.setattr(apple.sys, "platform", "darwin")
    yield exe
    apple.close_all()


def test_frames_go_through_the_helper_and_come_back(fake):
    x = torch.rand(3, 3, 6, 5)
    y = apple.upscale(x, "vt-fast", 2)
    want = torch.round(x * 255) / 255
    assert y.shape == (3, 3, 12, 10)
    assert torch.equal(y[..., ::2, ::2], want)            # colours in the right order, frames in order
    assert len(apple._helpers) == 1
    apple.upscale(x, "vt-fast", 2)                         # the same size: the same helper
    assert len(apple._helpers) == 1


def test_the_helpers_reason_reaches_the_user(fake):
    with pytest.raises(RuntimeError, match="VideoToolbox super resolution: this Mac doesn't support"):
        apple.upscale(torch.rand(1, 3, 4, 4), "vt-best", 2)


def test_off_a_mac_it_says_so(monkeypatch):
    monkeypatch.setattr(apple.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="only runs on a Mac"):
        apple.upscale(torch.rand(1, 3, 4, 4), "metalfx", 2)


def test_the_upscaler_step_runs_it_on_whole_frames(fake):
    from faceloop.engine import apply_step
    from tests.test_colour_hold import _ctx
    x = torch.rand(2, 3, 24, 32)
    y = apply_step(x, {"op": "edi", "method": "metalfx", "scale": 3}, _ctx("encoded", 0))
    assert y.shape == (2, 3, 72, 96)
    assert torch.equal(y[..., ::3, ::3], torch.round(x * 255) / 255)


def test_recipes_and_badges_know_them():
    from faceloop.engine import placement
    from faceloop.recipe import RecipeError, Recipe
    from faceloop.nesteps import movable
    base = {"lead_in": [], "pattern": ["A"], "iterations": 1, "save_every": 1, "finish": []}
    Recipe.from_dict({**base, "cycles": {"A": [{"op": "edi", "method": "vt-best", "scale": 4}]}})
    with pytest.raises(RecipeError, match="vt-best scale must be 4"):
        Recipe.from_dict({**base, "cycles": {"A": [{"op": "edi", "method": "vt-best", "scale": 2}]}})
    with pytest.raises(RecipeError, match="vt-fast scale must be"):
        Recipe.from_dict({**base, "cycles": {"A": [{"op": "edi", "method": "vt-fast", "scale": 4}]}})
    assert not movable({"op": "edi", "method": "metalfx", "scale": 2})       # no Core ML conversion of Apple's
    vt = placement(None, torch.device("cpu"), "fp32", {"op": "edi", "method": "vt-fast", "scale": 2}, 32, 24)
    mfx = placement(None, torch.device("cpu"), "fp32", {"op": "edi", "method": "metalfx", "scale": 2}, 32, 24)
    assert vt["label"] == "Apple VideoToolbox" and mfx["where"] == "gpu"


@pytest.mark.skipif(sys.platform != "darwin" or not os.environ.get("FACELOOP_APPLE_TEST"),
                    reason="the real helper: on a Mac, with FACELOOP_APPLE_TEST=1")
@pytest.mark.parametrize("method", apple.METHODS)
def test_the_real_helper_on_a_mac(method):
    """A smooth picture (noise can't come back from any upscaler), at a size
    every one of them takes."""
    s = apple.SCALES[method][0]
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 216), torch.linspace(0, 1, 162), indexing="ij")
    x = torch.stack([xx, yy, (xx + yy) / 2])[None]
    y = apple.upscale(x, method, s)
    assert y.shape == (1, 3, 216 * s, 162 * s)
    assert (torch.nn.functional.avg_pool2d(y, s) - x).abs().mean() < 0.03   # the same picture, bigger

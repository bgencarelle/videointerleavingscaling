import json

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from faceloop.drift import Reference, measure, read, sample_indices


@pytest.fixture(scope="module")
def picture():
    """A frame with smooth colour areas and fine grain, 1024 x 768."""
    rng = np.random.default_rng(1)
    base = (rng.random((60, 80, 3)) * 255).astype(np.uint8)
    img = np.array(Image.fromarray(base).resize((1024, 768), Image.BICUBIC).filter(ImageFilter.GaussianBlur(3)))
    return np.clip(img.astype(float) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def test_sample_indices():
    assert sample_indices(5) == [0, 1, 2, 3, 4]
    s = sample_indices(1000)
    assert len(s) == 16 and s[0] == 0 and s[-1] == 999


def test_readings_say_what_changed(picture):
    ref = Reference(picture)
    same = measure(ref, picture)
    assert same["colour"] < 0.01 and same["ssim"] > 0.9999 and same["shift"] < 0.01
    assert abs(same["contrast"] - 100) < 0.01 and abs(same["detail"] - 100) < 0.01
    brighter = measure(ref, np.clip(picture.astype(int) + 5, 0, 255).astype(np.uint8))
    assert brighter["lightness"] > 1 and brighter["tone"] > 1 and brighter["colour"] < 0.5 and abs(brighter["saturation"] - 100) < 3
    grey = picture.mean(2, keepdims=True)
    pale = measure(ref, (grey * 0.3 + picture * 0.7).astype(np.uint8))
    assert pale["saturation"] < 80
    soft = measure(ref, np.array(Image.fromarray(picture).filter(ImageFilter.GaussianBlur(2))))
    assert soft["detail"] < 92 and soft["shift"] < 0.1
    flat = measure(ref, (128 + (picture.astype(float) - 128) * 0.8).astype(np.uint8))
    assert 75 < flat["contrast"] < 85
    for dx, dy in [(3, -2), (0.5, 0), (1.3, -0.7)]:
        moved = np.array(Image.fromarray(picture).transform((1024, 768), Image.AFFINE, (1, 0, -dx, 0, 1, -dy), Image.BICUBIC))
        m = measure(ref, moved)
        assert abs(m["shift_x"] - dx) < 0.2 and abs(m["shift_y"] - dy) < 0.2, (dx, dy, m)
    # a saved frame of another size (a finish that doesn't land on the source) is scaled to match
    half = measure(ref, np.array(Image.fromarray(picture).resize((512, 384), Image.LANCZOS)))
    assert half["colour"] < 0.5 and half["shift"] < 0.2


def test_a_pass_writes_its_readings(tmp_path):
    from tests.test_core import _make_source, _recipe
    from faceloop.engine import run_pass
    src, _ = _make_source(tmp_path, n=20)
    res = run_pass(_recipe(iterations=4, save_every=2), src, tmp_path / "out", device=torch.device("cpu"), batch_size=3)
    d = json.loads((res.folder / "drift.json").read_text())
    assert d["frames"] == sample_indices(20) and set(d["saves"]) == {"2", "4"}
    assert len(d["saves"]["4"]["frames"]) == 16
    s = read(res.folder)
    assert list(s) == [2, 4] and s[4]["frames"] == 16 and 0 < s[4]["ssim"] <= 1
    assert "drift at" in (res.folder / "log.txt").read_text()

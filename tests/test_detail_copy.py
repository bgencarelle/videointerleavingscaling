"""The detail hold's copy mode: the source's own fine detail brought back."""
import numpy as np
import pytest
import torch
from PIL import Image

from faceloop import engine as eng
from faceloop.engine import Controls, run_pass, save_dirs
from faceloop.recipe import Recipe, RecipeError

BASE = {
    "lead_in": [{"op": "resize", "method": "area", "width": 48}],
    "cycles": {"A": [{"op": "resize", "method": "area", "width": 24},
                     {"op": "resize", "method": "bicubic", "width": "loop"}]},
    "pattern": ["A"], "iterations": 6, "save_every": 3,
    "finish": [{"op": "resize", "method": "lanczos", "width": "source"}],
    "colour_hold": True, "hold_method": "source",
}


def test_codes_and_names():
    plain = Recipe.from_dict(BASE)
    amount = Recipe.from_dict({**BASE, "hold_detail": 50})
    copy = Recipe.from_dict({**BASE, "hold_detail": 50, "hold_detail_mode": "copy"})
    # the default mode adds nothing: recipes from before keep their codes
    assert Recipe.from_dict({**BASE, "hold_detail": 50, "hold_detail_mode": "amount"}).code() == amount.code()
    assert copy.code() != amount.code() and "dcopy50" in copy.slug() and "d50" in amount.slug()
    # without any detail hold the mode changes nothing
    assert Recipe.from_dict({**BASE, "hold_detail_mode": "copy"}).code() == plain.code()
    assert Recipe.from_dict(copy.to_dict()).hold_detail_mode == "copy"
    with pytest.raises(RecipeError):
        Recipe.from_dict({**BASE, "hold_detail_mode": "paste"}).validate()


@pytest.fixture
def src(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:72, 0:96]
    for i in range(5):   # fine stripes and noise over a gradient: detail a shrink wears away
        a = 120 + 60 * np.sin((xx + 2 * i) * 1.9)[..., None] * np.array([1.0, 0.8, 0.6]) + rng.normal(0, 12, (72, 96, 3))
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(d / f"f{i}.png")
    return d


def _last(folder):
    d = list(save_dirs(folder).values())[-1]
    return np.stack([np.asarray(Image.open(p)) for p in sorted(d.glob("*.webp"))]).astype(np.float32)


def _run(src, out, **kw):
    return run_pass(Recipe.from_dict({**BASE, **kw}), src, out, device=torch.device("cpu"), batch_size=2,
                    log=lambda m: None)


def test_copy_brings_back_the_sources_detail(src, tmp_path):
    s = np.stack([np.asarray(Image.open(p)) for p in sorted(src.glob("*.png"))]).astype(np.float32)
    off = _last(_run(src, tmp_path / "a").folder)
    amount = _last(_run(src, tmp_path / "b", hold_detail=100).folder)
    copy = _last(_run(src, tmp_path / "c", hold_detail=100, hold_detail_mode="copy").folder)
    err = {k: np.abs(v - s).mean() for k, v in (("off", off), ("amount", amount), ("copy", copy))}
    assert err["copy"] < 0.6 * err["off"] and err["copy"] < 0.6 * err["amount"], err


def test_copy_resumes_the_same(src, tmp_path, monkeypatch):
    whole = _last(_run(src, tmp_path / "a", hold_detail=60, hold_detail_mode="copy").folder)
    ctl = Controls()
    real = eng.finish_chunked

    def finish(x, recipe, ctx, *a, first=0, **k):
        out = real(x, recipe, ctx, *a, first=first, **k)
        if ctx.cycle == 6 and first == 0:
            ctl.stop()
        return out
    monkeypatch.setattr(eng, "finish_chunked", finish)
    r = Recipe.from_dict({**BASE, "hold_detail": 60, "hold_detail_mode": "copy"})
    assert run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=2, controls=ctl).stopped
    monkeypatch.setattr(eng, "finish_chunked", real)
    res = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=2)
    assert (whole == _last(res.folder)).all()

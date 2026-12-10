"""A longer run of a finished pass continues it from its newest exact saved loop."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from faceloop import engine as eng
from faceloop.engine import LOOP_MARK, run_pass, save_dir, save_dirs
from faceloop.recipe import Recipe

BASE = {
    "lead_in": [{"op": "resize", "method": "area", "width": 32}],
    "cycles": {"A": [{"op": "resize", "method": "area", "width": 16},
                     {"op": "resize", "method": "lanczos", "width": "loop"}],
               "B": [{"op": "chroma", "mode": "420"}]},
    "pattern": ["A", "B"], "save_every": 2, "finish": [], "land_on_source": False,
    "output": {"format": "png"}, "colour_hold": True, "hold_method": "curves",
}


@pytest.fixture
def src(tmp_path):
    d = tmp_path / "faces"
    d.mkdir()
    rng = np.random.default_rng(2)
    for i in range(6):
        Image.fromarray((rng.random((48, 64, 3)) * 255).astype(np.uint8)).save(d / f"f{i:03d}.png")
    return d


def _imgs(folder, ext):
    return {f"{c}/{p.name}": np.asarray(Image.open(p)) for c, d in save_dirs(folder).items()
            for p in sorted(d.glob("*." + ext))}


def _run(src, out, lines=None, **kw):
    return run_pass(Recipe.from_dict({**BASE, **kw}), src, out, device=torch.device("cpu"), batch_size=4,
                    log=(lines.append if lines is not None else None))


def test_a_longer_run_continues_from_the_last_exact_loop(src, tmp_path):
    first = _run(src, tmp_path / "b", iterations=4)
    mark = json.loads((save_dir(first.folder, 4) / LOOP_MARK).read_text())
    assert mark["exact"] and mark["stage"] == 4 and mark["frames"] == 6 and mark["loop"] == [32, 24]
    assert [p.name for p in save_dir(first.folder, 4).iterdir() if p.name.startswith(".")] == [LOOP_MARK]
    lines = []
    more = _run(src, tmp_path / "b", lines, iterations=8)
    assert any("it continues to 8 from" in l and "c0004" in l for l in lines), lines
    assert any("running the lead-in again on 6 frames for the colour hold" in l for l in lines)
    assert not any("lead-in and cycles" in l for l in lines)          # only cycles 5-8 ran
    straight = _run(src, tmp_path / "a", iterations=8)
    a, b = _imgs(straight.folder, "png"), _imgs(more.folder, "png")
    assert a.keys() == b.keys() and len(a) == 24 and all((a[k] == b[k]).all() for k in a)
    lines.clear()
    _run(src, tmp_path / "b", lines, iterations=8)
    assert any("already complete" in l for l in lines)


def test_a_loop_missing_a_frame_isnt_continued_from(src, tmp_path):
    first = _run(src, tmp_path / "b", iterations=4)
    (save_dir(first.folder, 4) / "f003.png").unlink()
    lines = []
    more = _run(src, tmp_path / "b", lines, iterations=6)
    assert any("it continues to 6 from" in l and "c0002" in l for l in lines), lines
    straight = _run(src, tmp_path / "a", iterations=6)
    a, b = _imgs(straight.folder, "png"), _imgs(more.folder, "png")
    assert a.keys() == b.keys() and all((a[k] == b[k]).all() for k in a)


def test_webp_passes_run_again_from_the_source(src, tmp_path):
    kw = {"output": {"format": "webp"}}
    first = _run(src, tmp_path / "b", iterations=4, **kw)
    assert not (save_dir(first.folder, 4) / LOOP_MARK).exists()
    lines = []
    more = _run(src, tmp_path / "b", lines, iterations=6, **kw)
    assert any("starts again from the source" in l for l in lines), lines
    straight = _run(src, tmp_path / "a", iterations=6, **kw)
    a, b = _imgs(straight.folder, "webp"), _imgs(more.folder, "webp")
    assert a.keys() == b.keys() and len(a) == 18 and all((a[k] == b[k]).all() for k in a)


def test_build_says_what_a_run_will_do(src, tmp_path):
    from faceloop.gui import App
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    out = tmp_path / "b"
    _run(src, out, iterations=4)
    pv = lambda it: app.api_preview({"recipe": {**BASE, "iterations": it}, "source": str(src), "out": str(out)})
    assert pv(4)["continues"]["complete"]
    c = pv(8)["continues"]
    assert c["from"] == 4 and c["done"] == 4 and not c["complete"]
    assert "continues" not in app.api_preview({"recipe": {**BASE, "iterations": 8, "name": "x", "pattern": ["A"]},
                                               "source": str(src), "out": str(out)})

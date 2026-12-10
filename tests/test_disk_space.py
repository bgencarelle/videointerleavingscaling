"""Disk space: the frames between cycles (.work/) and the saved loops, against what's free."""
import shutil
from collections import namedtuple

import pytest
import torch

from faceloop import engine, gui
from faceloop.recipe import Recipe
from faceloop.sizes import Size

from test_gui import RECIPE, server  # noqa: F401  (fixture)

Usage = namedtuple("Usage", "total used free")


def test_work_bytes_two_stages_at_the_loop_size():
    r = Recipe.from_dict({**RECIPE, "hold_method": "grey"})
    # the loop is 24x32 (the lead-in's area 24 on 48x64); two stages of 10 frames, 8-bit RGB
    assert engine.work_bytes(r, Size(48, 64), 10) == 2 * 10 * 24 * 32 * 3
    held = engine.work_bytes(Recipe.from_dict({**RECIPE, "hold_method": "source"}), Size(48, 64), 10)
    assert held == 2 * 10 * 24 * 32 * 3 + 10 * 3 * 48 * 64 * 2   # plus the source hold's reference


def test_work_space_problem_says_what_helps():
    msg = engine.work_space_problem(120 * 1024 ** 3, 40 * 1024 ** 3, 2400)
    assert "120.0 GB" in msg and "40.0 GB free" in msg and "2,400" in msg and "smaller loop size" in msg


def test_drive_space_of_a_folder_not_made_yet(tmp_path):
    d = gui.drive_space(tmp_path / "not" / "yet")
    assert d and d["free"] == shutil.disk_usage(tmp_path).free and d["drive"]


def test_preview_estimate_and_queue_show_the_space(server, monkeypatch):  # noqa: F811
    call, src, out, app = server
    p = call("/api/preview", {"recipe": RECIPE, "source": str(src), "out": str(out)})
    assert p["space"]["work"] >= 2 * 10 * 24 * 32 * 3 and p["space"]["short"] is False
    assert "space" not in call("/api/preview", {"recipe": RECIPE, "source": str(src)})

    app.queue.hold = True   # nothing runs: only the sums
    job = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out),
                                  "estimate": {"text": "1 s", "disk": "1 MB", "bytes": 5000, "work": 1}})
    assert job["work_bytes"] == p["space"]["work"]
    call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out)})
    sp = call("/api/queue")["space"]
    assert len(sp) == 1
    g = sp[0]
    assert g["passes"] == 2 and g["unknown"] == 1 and g["saved"] == 5000
    assert g["work"] == p["space"]["work"]          # deleted after each pass: the biggest, not the sum
    assert g["need"] == pytest.approx(5000 + g["work"] * engine.WORK_MARGIN) and not g["short"]

    monkeypatch.setattr(gui, "drive_space", lambda path: {"free": 100, "dev": 1, "drive": "Small"})
    g = call("/api/queue")["space"][0]
    assert g["short"] and g["drive"] == "Small"
    assert call("/api/preview", {"recipe": RECIPE, "source": str(src), "out": str(out)})["space"]["short"]


def test_a_pass_stops_at_the_start_without_room(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    src = tmp_path / "faces"
    src.mkdir()
    for i in range(4):
        Image.fromarray(np.zeros((64, 48, 3), np.uint8)).save(src / f"f{i}.png")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10, 10, 10))
    with pytest.raises(engine.RecipeError, match="frames kept between save points"):
        engine.run_pass(Recipe.from_dict(RECIPE), src, tmp_path / "out", device=torch.device("cpu"), log=lambda m: None)

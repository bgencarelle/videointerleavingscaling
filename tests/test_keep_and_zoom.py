"""Deleting to the Trash (or not), keeping a pass's recipe and sheets,
the queue's Undo, notifications, and the contact sheets' zoom."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from faceloop.contact import ROW_H, ZOOM, Zoom, build_sheet, busiest, rebuild
from faceloop.engine import run_pass, save_dirs
from faceloop.gui import App
from faceloop.recipe import Recipe

RECIPE = {"lead_in": [{"op": "resize", "method": "area", "width": 32}],
          "finish": [{"op": "resize", "method": "lanczos", "width": "source"}],
          "cycles": {"A": [{"op": "resize", "method": "area", "width": 16},
                           {"op": "resize", "method": "lanczos", "width": "loop"}]},
          "pattern": ["A"], "iterations": 4, "save_every": 2}


def _trash() -> Path:
    return Path(os.environ["XDG_DATA_HOME"]) / "Trash" / "files"


@pytest.fixture
def made(tmp_path):
    src = tmp_path / "faces"
    src.mkdir()
    rng = np.random.default_rng(3)
    for i in range(10):
        Image.fromarray((rng.random((48, 64, 3)) * 255).astype(np.uint8)).save(src / f"f{i:04d}.png")
    out = tmp_path / "out"
    res = run_pass(Recipe.from_dict(RECIPE), src, out, device=torch.device("cpu"), batch_size=8, step_sheets=True)
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    app.remember_out(str(out))
    return app, res.folder, out


def _row(app, out):
    (p,) = app.api_results({"out": [str(out)]})["passes"]
    return p


def test_delete_keeping_the_recipe_and_sheets(made):
    app, folder, out = made
    before = _row(app, out)
    plan = app.api_results_keep_plan({"folder": [str(folder)]})
    assert len(plan["trash"]) >= 2 and plan["trash_bytes"] > 0 and len(plan["examples"]) == 4
    assert plan["keep_bytes"] < plan["total_bytes"] and plan["sheets"] >= 2 and not plan["trimmed"]
    r = app.api_results_delete({"folder": str(folder), "keep": True})
    assert r["kept"] and r["freed"] == plan["trash_bytes"]
    assert not save_dirs(folder) and not (folder / ".work").exists()
    assert (folder / "recipe.json").exists() and list((folder / "contact").glob("*.webp"))
    assert len(list((folder / "examples").glob("*"))) == 4
    trashed = {p.name for p in _trash().iterdir()}               # the frames went to the Trash, not off the disk
    assert {Path(x).name for x in plan["trash"]} <= trashed
    p = _row(app, out)
    assert p["complete"] and p["recipe"] == before["recipe"] and p["sheets"] == before["sheets"]
    assert p["save_dirs"] == [] and len(p["trimmed"]["examples"]) == 4 and p["sample"] in p["trimmed"]["examples"]
    assert p["trimmed"]["freed_bytes"] == plan["trash_bytes"]
    with pytest.raises(ValueError):                              # nothing left to slim
        app.api_results_delete({"folder": str(folder), "keep": True})
    # then all of it: the folder goes to the Trash with its catalog row, so Put Back restores it whole
    app.api_results_delete({"folder": str(folder)})
    assert not folder.exists() and app.api_results({"out": [str(out)]})["passes"] == []
    back = _trash() / folder.name
    assert json.loads((back / "catalog_row.json").read_text())["folder"]
    folder.parent.mkdir(exist_ok=True)                           # Put Back (the Finder remakes the folder above)
    back.rename(folder)
    assert _row(app, out)["complete"]


def test_delete_straight_away_when_set(made):
    app, folder, out = made
    assert app.api_delete_setting({"trash": False}) == {"trash": False}
    app.api_results_delete({"folder": str(folder)})
    assert not folder.exists() and not _trash().exists()
    (app.presets_dir).mkdir(exist_ok=True)
    (app.presets_dir / "mine.json").write_text("{}")
    app.api_delete_setting({"trash": True})
    app.api_preset_delete({"name": "mine"})
    assert not (app.presets_dir / "mine.json").exists() and (_trash() / "mine.json").exists()


def test_queue_remove_can_be_undone(tmp_path):
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    app.queue.hold = True                                        # nothing starts
    a = app.queue.add(RECIPE, str(tmp_path), str(tmp_path / "o"), None)
    b = app.queue.add(RECIPE, str(tmp_path), str(tmp_path / "o"), None)
    app.api_queue_action({"id": a["id"], "action": "remove"})
    assert [j["id"] for j in app.queue.jobs] == [b["id"]]
    app.api_queue_action({"id": a["id"], "action": "undo_remove"})
    assert [j["id"] for j in app.queue.jobs] == [a["id"], b["id"]]   # back where it was
    assert [j["id"] for j in json.loads((app.state_dir / "queue.json").read_text())] == [a["id"], b["id"]]
    with pytest.raises(ValueError):
        app.api_queue_action({"id": a["id"], "action": "undo_remove"})


def test_notification_on_the_mac(tmp_path, monkeypatch):
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    sent = []
    monkeypatch.setattr(app, "run_notifier", sent.append)
    app.notify("x: done", "done in 1m")
    assert sent == []                                            # tests: not on this computer
    monkeypatch.setattr(app, "NOTIFY_HERE", True)
    app.notify('say "hi": done', "done in 1m")
    app.notify("x: failed", "boom", problem=True)
    assert sent[0][:2] == ["osascript", "-e"] and 'subtitle "say \\"hi\\": done"' in sent[0][2]
    assert 'sound name "Glass"' in sent[0][2] and 'sound name "Basso"' in sent[1][2]
    assert app.api_notify_setting({"notify_sound": False}) == {"notify": True, "notify_sound": False}
    app.notify("x: done", "")
    assert "sound" not in sent[2][2]
    app.api_notify_setting({"notify": False})
    app.notify("x: done", "")
    assert len(sent) == 3
    assert app.api_settings({})["notify"] is False


# ------------------------------------------------------------------ zoom
def test_zoom_finds_the_detail():
    im = np.full((400, 600, 3), 128, np.uint8)
    im[300:380, 40:120] = (np.indices((80, 80)).sum(0) % 2 * 255)[..., None]    # a busy patch, bottom left
    x, y = busiest(Image.fromarray(im), 80)
    assert abs(x - 40) <= 8 and abs(y - 300) <= 8


def _captures(d: Path, sizes):
    d.mkdir(parents=True)
    rng = np.random.default_rng(5)
    big = Image.fromarray((rng.random((max(h for _, h in sizes), max(w for w, _ in sizes), 3)) * 255).astype(np.uint8))
    for c, (w, h) in enumerate(sizes):
        big.resize((w, h), Image.NEAREST).save(d / f"frame0001__{c:02d}.png")
    return big


def test_zoom_is_one_to_one_for_the_biggest_step(tmp_path):
    big = _captures(tmp_path / "r", [(1000, 800), (250, 200), (1000, 800)])
    sheet = np.asarray(build_sheet(tmp_path / "r", ["start", "shrink", "enlarge"]))
    z = Zoom([big, big.resize((250, 200)), big])
    assert z.k == 1 and z.out == (ZOOM, ZOOM)
    crop = np.asarray(big.crop((z.x, z.y, z.x + ZOOM, z.y + ZOOM)))
    row = sheet[sheet.shape[0] - 12 - ZOOM:sheet.shape[0] - 12]
    hits = [x for x in range(0, sheet.shape[1] - ZOOM) if np.array_equal(row[:, x:x + ZOOM][:20], crop[:20])]
    assert hits                                                   # the real pixels, not shrunk
    assert sheet.shape[0] == 90 + ROW_H + ZOOM + 3 * 6


def test_zoom_enlarges_small_frames_whole_numbers(tmp_path):
    big = _captures(tmp_path / "r", [(64, 48), (32, 24)])
    z = Zoom([big, big.resize((32, 24))])
    assert (z.zw, z.zh, z.k) == (64, 48, 5) and z.out == (320, 240)
    assert np.array_equal(np.asarray(z.crop(big))[::5, ::5], np.asarray(big))


def test_sheets_can_be_redone(made):
    app, folder, _ = made
    sheets = sorted((folder / "contact").glob("*.webp"))
    for s in sheets:
        s.unlink()
    assert app.api_results_sheets({"folder": str(folder)})["sheets"] == len(sheets)
    assert sorted((folder / "contact").glob("*.webp")) == sheets
    with Image.open(sheets[0]) as im:     # the lead-in ran in cycle A: its columns are labelled
        assert im.width > 3 * 64


def test_the_sheet_setting(made):
    app, _, _ = made
    assert app.sheet_setting() == {"sheet_frames": 3, "step_sheets": False}
    assert app.api_sheets_setting({"sheet_frames": 9, "step_sheets": True}) == {"sheet_frames": 5, "step_sheets": True}
    assert app.api_sheets_setting({"sheet_frames": 1}) == {"sheet_frames": 2, "step_sheets": True}
    assert app.api_settings({})["sheet_frames"] == 2

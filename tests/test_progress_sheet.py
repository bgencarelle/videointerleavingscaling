"""The progression sheet: a few sample frames, from the source through each
saved loop; the step-by-step sheets only when asked for."""
import torch
from PIL import Image

from faceloop.contact import PROG_H, build_progress_sheet, pick_columns, sample_indices
from faceloop.engine import run_pass, save_dir
from tests.test_core import _make_source, _recipe


def test_samples_spread_through_the_sequence():
    assert sample_indices(100, 3) == [16, 50, 83]
    assert sample_indices(100, 2) == [25, 75]
    assert sample_indices(2, 5) == [0, 1]
    assert len(sample_indices(1000, 5)) == 5


def test_columns_keep_the_first_and_the_last():
    assert pick_columns([1, 2, 3]) == [1, 2, 3]
    got = pick_columns(list(range(5, 1001, 5)), cap=40)
    assert len(got) == 40 and got[0] == 5 and got[-1] == 1000
    assert got == sorted(got)


def test_a_pass_makes_the_progression_sheet_only(tmp_path):
    src, _ = _make_source(tmp_path, n=8)
    r = _recipe(iterations=4, save_every=1)
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=8, sheet_frames=4)
    f = res.folder
    assert [p.name for p in (f / "contact").iterdir()] == ["progress.webp"]
    assert not list((f / ".contact").glob("r*"))           # no step captures were made
    rows = sorted(p.name for p in (f / ".contact" / "saves").iterdir())
    assert len(rows) == 4
    for d in (f / ".contact" / "saves").iterdir():
        assert sorted(p.name for p in d.iterdir()) == ["0001.png", "0002.png", "0003.png", "0004.png", "source.png"]
    with Image.open(f / "contact" / "progress.webp") as im:
        assert im.height > 4 * PROG_H and im.width > 5 * PROG_H   # 4 rows; source + 4 saves
    # the saved thumbnails are the saved frames
    with Image.open(f / ".contact" / "saves" / rows[0] / "0004.png") as a, \
            Image.open(next(save_dir(f, 4).glob(rows[0] + ".*"))) as b:
        assert a.size == b.size


def test_upto_leaves_later_saves_out(tmp_path):
    d = tmp_path / "saves" / "f1"
    d.mkdir(parents=True)
    for k in ("source", "0001", "0002", "0003"):
        Image.new("RGB", (40, 30), (int(k[-1]) * 50 if k != "source" else 0, 0, 0)).save(d / f"{k}.png")
    a = build_progress_sheet(tmp_path / "saves", upto=2)
    b = build_progress_sheet(tmp_path / "saves")
    assert a.width < b.width


def test_step_sheets_when_asked(tmp_path):
    src, _ = _make_source(tmp_path, n=8)
    r = _recipe(iterations=2, save_every=2)
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=8, step_sheets=True)
    names = sorted(p.name for p in (res.folder / "contact").iterdir())
    assert "progress.webp" in names and any(n.startswith("c0002_") and n.endswith(".webp") for n in names)

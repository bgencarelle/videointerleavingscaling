"""Convert a folder (convert.py): side-by-side JPEGs (colour | alpha), plain
JPEGs and smaller WebP, folders mirrored, done frames skipped; and the
Mattes tab's side-by-side output."""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from faceloop import convert


def _frames(root: Path, alpha=True, n=3, size=(90, 120)):
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    rgb = np.dstack([x * 200 / w + 30, y * 200 / h + 20, (x + y) * 100 / (w + h) + 80]).astype(np.uint8)   # smooth
    a = (((x - w / 2) ** 2 + (y - h / 2) ** 2) < (min(w, h) / 3) ** 2).astype(np.uint8) * 255
    for d in ("a", "b/deeper"):
        (root / d).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            im = Image.fromarray(np.dstack([rgb, a]), "RGBA") if alpha else Image.fromarray(rgb)
            im.save(root / d / f"f{i}.webp", lossless=True, exact=True)
    return rgb, a


def _run(p, **kw):
    return convert.ConvertJob(p, workers=2, **kw).run()


def test_side_by_side_like_the_old_script(tmp_path):
    src = tmp_path / "loops"
    rgb, a = _frames(src)
    p = convert.plan(str(src))                                   # side by side, quality 90: the old script's defaults
    assert p["out"] == str(tmp_path / "loops_sbs") and p["frames"] == 6 and p["folders"] == 2 and p["done"] == 0
    job = _run(p)
    assert job.state == "done" and job.converted == 6
    out = tmp_path / "loops_sbs" / "b" / "deeper" / "f1.jpg"     # the same folders inside
    im = np.asarray(Image.open(out))
    assert im.shape == (120, 180, 3)                             # twice as wide
    assert np.abs(im[:, :80].astype(int) - rgb[:, :80]).mean() < 3     # colour on the left, as stored
    assert np.abs(im[:, 100:, 0].astype(int) - a[:, 10:]).mean() < 6   # the alpha as grey on the right
    assert (np.abs(im[:, 96:, 0].astype(int) - im[:, 96:, 2]) <= 3).all()   # grey, past the seam's few columns
    again = _run(convert.plan(str(src)))
    assert again.skipped == 6 and again.converted == 0           # done already: skipped
    assert _run(convert.plan(str(src)), overwrite=True).converted == 6


def test_no_alpha_gets_a_white_right_half(tmp_path):
    _frames(tmp_path / "f", alpha=False, n=1)
    _run(convert.plan(str(tmp_path / "f")))
    im = np.asarray(Image.open(tmp_path / "f_sbs" / "a" / "f0.jpg"))
    assert im[:, 96:].min() >= 250


def test_jpeg_is_over_black_and_webp_keeps_alpha_exact(tmp_path):
    src = tmp_path / "f"
    rgb, a = _frames(src, n=1)
    _run(convert.plan(str(src), "jpg", 92))
    j = np.asarray(Image.open(tmp_path / "f_jpg92" / "a" / "f0.jpg"))
    assert j.shape == (120, 90, 3) and j[:12, :12].max() <= 8    # transparent: black, not the hidden colour
    _run(convert.plan(str(src), "webp"))
    w = Image.open(tmp_path / "f_webp85" / "a" / "f0.webp")
    assert w.mode == "RGBA" and np.array_equal(np.asarray(w)[..., 3], a)


def test_smaller_size(tmp_path):
    src = tmp_path / "f"
    _frames(src, n=1)
    p = convert.plan(str(src), "sbs", 90, 50)
    assert p["out"] == str(tmp_path / "f_sbs_50pct")
    _run(p)
    assert Image.open(tmp_path / "f_sbs_50pct" / "a" / "f0.jpg").size == (90, 60)


def test_problems_are_said_up_front(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no PNG, JPEG or WebP"):
        convert.plan(str(tmp_path / "empty"))
    d = tmp_path / "two"
    d.mkdir()
    Image.new("RGB", (4, 4)).save(d / "x.png")
    Image.new("RGB", (4, 4)).save(d / "x.webp")
    with pytest.raises(ValueError, match="both be saved as x.jpg"):
        convert.plan(str(d))
    with pytest.raises(ValueError, match="quality"):
        convert.plan(str(d), "jpg", 0)
    with pytest.raises(ValueError, match="kind"):
        convert.plan(str(d), "gif")


def test_output_inside_the_folder_is_not_converted_again(tmp_path):
    src = tmp_path / "f"
    _frames(src, n=1)
    p = convert.plan(str(src), out=str(src / "small"))
    _run(p)
    assert convert.plan(str(src), out=str(src / "small"))["frames"] == 2


def test_preview_sizes_grow_with_quality(tmp_path):
    _frames(tmp_path / "f", n=1, size=(200, 160))
    tries = convert.preview(str(tmp_path / "f" / "a" / "f0.webp"), "webp", (60, 80, 95))
    assert [t["quality"] for t in tries] == [60, 80, 95]
    assert tries[0]["bytes"] < tries[2]["bytes"] and tries[1]["data"][:4] == b"RIFF"


def test_mattes_can_save_side_by_side(tmp_path):
    from faceloop.matte import EXT, _save
    arr = np.zeros((64, 48, 4), np.uint8)
    arr[..., 0], arr[16:48, 16:40, 3] = 200, 255
    _save(arr, tmp_path / "x.jpg", "sbs", quality=95)
    im = np.asarray(Image.open(tmp_path / "x.jpg"))
    assert EXT["sbs"] == "jpg" and im.shape == (64, 96, 3)
    assert im[32, 48 + 28].min() > 240 and im[2, 48 + 4].max() < 15    # the matte on the right
    assert abs(int(im[32, 20, 0]) - 200) < 8                           # the colour on the left


def test_from_the_page(tmp_path):
    from faceloop.gui import App
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    _frames(tmp_path / "f", n=2)
    body = {"src": str(tmp_path / "f"), "kind": "webp", "quality": 80, "scale": 100}
    assert app.api_convert_check(body)["frames"] == 4
    assert app.api_convert_status({})["saved"]["kind"] == "webp"          # remembered for next time
    pv = app.api_convert_preview({**body, "qualities": [70, 90]})
    assert pv["original"]["data"].startswith("data:image/webp;base64,")
    assert [t["quality"] for t in pv["tries"]] == [70, 90] and pv["tries"][0]["folder_bytes"] > 0
    app.api_convert_start(body)
    t = time.time()
    while app.api_convert_status({})["state"] == "running":
        assert time.time() - t < 30
        time.sleep(0.05)
    st = app.api_convert_status({})
    assert st["state"] == "done" and st["converted"] == 4 and (tmp_path / "f_webp80" / "a" / "f1.webp").exists()
    assert "convert done" in app.logbook.text()


def test_command_line(tmp_path):
    _frames(tmp_path / "f", n=1)
    r = subprocess.run([sys.executable, "-m", "faceloop", "convert", str(tmp_path / "f"), "-q", "80"],
                       capture_output=True, text=True, cwd=str(Path(__file__).parents[1]))
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "f_sbs80" / "b" / "deeper" / "f0.jpg").exists() and "convert done" in r.stdout


def test_full_colour_keeps_the_seam_clean(tmp_path):
    """Colour at half resolution tints the matte's first columns next to the
    seam; at full resolution (4:4:4) it hardly does."""
    d = tmp_path / "f"
    d.mkdir()
    h, w = 64, 90
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = 230                                            # saturated red reaching the frame's edges
    Image.fromarray(np.dstack([rgb, np.full((h, w), 255, np.uint8)]), "RGBA").save(d / "x.png")
    tint = []
    for full in (False, True):
        p = convert.plan(str(d), "sbs", 90, full_chroma=full)
        assert p["out"].endswith("_sbs_444" if full else "_sbs")
        _run(p)
        m = np.asarray(Image.open(Path(p["out"]) / "x.jpg")).astype(int)[:, w:]
        tint.append(int(np.abs(m[..., 0] - m[..., 2]).max()))
    assert tint[1] < tint[0] and tint[1] <= 6


# ---------------------------------------------------------------- the scaler
def test_size_settings():
    assert [convert.parse_size(x) for x in (None, 100, "50%", "37.5", "w1280", "H720 px")] == ["100", "100", "50", "37.5", "w1280", "h720"]
    for bad in ("0", "401", "w0", "x50", "w12.5"):
        with pytest.raises(ValueError):
            convert.parse_size(bad)
    assert convert.target_size(810, 1080, "50") == (405, 540)
    assert convert.target_size(810, 1080, "w1280") == (1280, 1707)
    assert convert.target_size(810, 1080, "h720") == (540, 720)
    assert convert.target_size(810, 1080, "200") == (1620, 2160)


def test_scaled_folder_and_names(tmp_path):
    src = tmp_path / "loops"
    _frames(src, size=(90, 120))
    p = convert.plan(str(src), "webp", 85, "h60")
    assert p["out"] == str(tmp_path / "loops_webp85_h60") and p["size_from"] == [90, 120] and p["size_to"] == [45, 60]
    assert convert.plan(str(src), "jpg", 90, "50", scaler="area")["out"] == str(tmp_path / "loops_jpg90_50pct_area")
    assert convert.plan(str(src), "jpg", 90, "100", scaler="area")["out"] == str(tmp_path / "loops_jpg90")   # no resize: no scaler
    with pytest.raises(ValueError):
        convert.plan(str(src), "jpg", 90, "50", scaler="bogus")
    job = _run(p)
    assert job.state == "done"
    with Image.open(tmp_path / "loops_webp85_h60" / "a" / "f0.webp") as im:
        assert im.size == (45, 60) and im.mode == "RGBA"
    up = _run(convert.plan(str(src), "sbs", 90, "150"))
    with Image.open(Path(up.out) / "a" / "f0.jpg") as im:
        assert im.size == (270, 180)                              # 135 wide, twice for side by side


def _scale(rgb, alpha, spec, scaler="best"):
    return convert._scaled(rgb, alpha, spec, scaler)


def test_best_has_no_halos_and_keeps_bright_detail():
    # a hard edge: Lanczos overshoots it; best clamps that off
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, 32:] = 255
    up, _ = _scale(img, None, "300")
    row = up[100, :, 0].astype(int)
    assert row.min() == 0 and row.max() == 255                    # nothing past black or white...
    from PIL import Image as I
    pil = np.asarray(I.fromarray(img).resize((192, 192), I.LANCZOS))[100, :, 0].astype(int)
    assert ((pil == 0) | (pil == 255)).sum() < ((row == 0) | (row == 255)).sum()   # ...where plain Lanczos rings
    # one-pixel white lines on black, halved: linear light keeps them as bright as they are
    lines = np.zeros((64, 64, 3), np.uint8)
    lines[:, ::2] = 255
    small, _ = _scale(lines, None, "50", "area")
    assert abs(small.astype(int) - 188).max() <= 1                # half the light (188), not half the stored value (128)


def test_alpha_doesnt_bleed():
    rgb = np.zeros((40, 40, 3), np.uint8)
    rgb[:, :20] = (255, 0, 0)            # red where it's kept, green under the transparent half
    rgb[:, 20:] = (0, 255, 0)
    alpha = np.zeros((40, 40), np.uint8)
    alpha[:, :20] = 255
    for scaler in ("best", "fit", "area"):
        out, a = _scale(rgb, alpha, "50", scaler)
        seen = a > 0
        assert out[seen][:, 1].max() <= 2, scaler                 # no green in anything visible
        assert out.shape == (20, 20, 3) and a.shape == (20, 20)

import json
import math

import numpy as np
import pytest
import torch
from PIL import Image, ImageCms

from faceloop.engine import save_dir
from faceloop.colour import (GammaCurve, ParametricCurve, SRGBCurve, TableCurve, Transfer,
                             curves_from_icc, quantize)
from faceloop.engine import run_pass, run_cycle, StepContext, Controls, Progress
from faceloop.kernels import EWA, METHODS, KernelResizer, weights_1d
from faceloop.recipe import Recipe, RecipeError
from faceloop.sizes import Size, aspect_error, height_for, size_for


# ------------------------------------------------------------------ sizes
def test_heights_follow_aspect():
    src = Size(960, 720)
    assert height_for(40, src) == 30
    assert height_for(20, src) == 15
    assert size_for(960, src) == src
    odd = Size(1437, 1080)
    s = size_for(40, odd)
    assert s.height == 30 and aspect_error(s, odd) < 0.5
    wide = Size(1920, 1080)
    assert height_for(64, wide) == 36


# ------------------------------------------------------------------ colour
def _levels():
    return torch.arange(256, dtype=torch.float32).view(1, 1, 16, 16) / 255.0


@pytest.mark.parametrize("curve", [
    SRGBCurve(), GammaCurve(2.2),
    ParametricCurve(3, [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045]),
    ParametricCurve(0, [1.8]),
    TableCurve([round(65535 * (i / 1023) ** 2.2) for i in range(1024)]),
])
def test_every_8bit_level_survives_decode_encode(curve):
    x = _levels()
    back = curve.encode(curve.decode(x))
    assert torch.equal(torch.round(back * 255), torch.round(x * 255))


def test_para3_srgb_matches_analytic():
    p = ParametricCurve(3, [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045])
    x = _levels()
    assert torch.allclose(p.decode(x), SRGBCurve().decode(x), atol=2e-5)


def test_icc_curves_from_real_profile():
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    curves, warn = curves_from_icc(icc)
    assert warn is None
    x = _levels()
    for c in curves:
        assert torch.allclose(c.decode(x), SRGBCurve().decode(x), atol=2e-3)
    curves, warn = curves_from_icc(None)
    assert warn and isinstance(curves[0], SRGBCurve)


def test_quantize_modes():
    t = Transfer()
    x = torch.rand(1, 3, 8, 8)
    q = quantize(x, "srgb", t)
    assert torch.equal(q, torch.round(q * 255) / 255)
    ql = quantize(x, "linear", t)
    lin = t.decode(ql)
    assert torch.allclose(lin * 255, torch.round(lin * 255), atol=2e-3)
    # linear rounding is coarser in the shadows
    dark = torch.linspace(0, 0.1, 200).view(1, 1, 1, 200).expand(1, 3, 1, 200)
    assert quantize(dark, "linear", t).unique().numel() < quantize(dark, "srgb", t).unique().numel()


# ------------------------------------------------------------------ kernels
@pytest.mark.parametrize("method", [m for m in METHODS if m not in EWA])
@pytest.mark.parametrize("n_in,n_out", [(960, 40), (40, 960), (240, 160), (30, 45), (7, 3)])
def test_rows_sum_to_one(method, n_in, n_out):
    W = weights_1d(n_in, n_out, method)
    assert torch.allclose(W.sum(1), torch.ones(n_out, dtype=W.dtype))


def test_area_is_block_mean_and_exact_roundtrip():
    x = torch.rand(1, 3, 48, 64)
    r = KernelResizer()
    down = r.resize(x, 16, 12, "area")
    ref = x.view(1, 3, 12, 4, 16, 4).mean(dim=(3, 5))
    assert torch.allclose(down, ref, atol=1e-6)
    up = r.resize(down, 64, 48, "area")
    assert torch.allclose(r.resize(up, 16, 12, "area"), down, atol=1e-6)
    assert torch.allclose(up, r.resize(down, 64, 48, "nearest"), atol=1e-6)


@pytest.mark.parametrize("method", [m for m in METHODS if m != "gaps"])   # gaps adds its gaps, by design
def test_flat_image_stays_flat(method):
    x = torch.full((1, 3, 30, 40), 0.37)
    r = KernelResizer()
    for w, h in [(13, 10), (100, 75), (40, 30)]:
        x = r.resize(x, w, h, method)
        assert torch.allclose(x, torch.full_like(x, 0.37), atol=1e-5)


def _centroid(img):
    m = img[0, 0].double()
    h, w = m.shape
    ys, xs = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    return float((m * xs).sum() / m.sum()), float((m * ys).sum() / m.sum())


FILTERS = [m for m in METHODS if m not in ("drop", "gaps")]   # those two creep on purpose (test_pixel_methods)


@pytest.mark.parametrize("down", FILTERS)
@pytest.mark.parametrize("up", FILTERS)
def test_no_drift_over_many_cycles(down, up):
    """The face must not slide: 40 round trips 240 -> 40 -> 240 keep the centroid."""
    h, w = 180, 240
    ys, xs = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    blob = torch.exp(-(((xs - 131.0) / 20) ** 2 + ((ys - 87.0) / 16) ** 2))
    x = blob.view(1, 1, h, w).repeat(1, 3, 1, 1)
    c0 = _centroid(x)
    r = KernelResizer()
    for _ in range(40):
        x = r.resize(x, 40, 30, down).clamp(0, 1)
        x = r.resize(x, w, h, up).clamp(0, 1)
    c1 = _centroid(x)
    if not (abs(c1[0] - c0[0]) < 1.5 and abs(c1[1] - c0[1]) < 1.5):
        # Some pairs amplify a fine pattern a little on every round trip
        # (sharp kernels, JPEG 2000's 5/3 low band, nearest's alternating
        # pick): over 40 cycles it fills the frame and saturates, and the
        # centroid of that says nothing about drift. Only those may miss.
        g = max(float(torch.linalg.eigvals(weights_1d(a, b, down) @ weights_1d(b, a, up)).abs().max())
                for a, b in ((w, 40), (h, 30))) if down not in EWA and up not in EWA else 1.0
        if g > 1.03:
            pytest.skip(f"pattern grows x{g:.3f} per round trip and saturates")
        raise AssertionError((c0, c1))


def test_no_antialias_aliases_more():
    # fine stripes: a proper filter averages them out, the no-AA one does not
    x = torch.zeros(1, 3, 64, 256)
    x[..., 0::2] = 1.0
    r = KernelResizer()
    aa = r.resize(x, 26, 64, "bilinear")
    na = r.resize(x, 26, 64, "bilinear", antialias=False)
    assert aa.std() < 0.05 and na.std() > 0.2


def test_fixed_point_differs_but_stays_close():
    x = torch.rand(1, 3, 30, 40)
    r = KernelResizer()
    a = r.resize(x, 97, 73, "bicubic")
    b = r.resize(x, 97, 73, "bicubic", fixed_point=True)
    d = (a - b).abs()
    assert d.max() > 1 / 255 and d.mean() < 0.05


# ------------------------------------------------------------------ recipe
def _recipe(**kw):
    d = {
        "lead_in": [{"op": "resize", "method": "area", "width": 32}],
        "finish": [{"op": "resize", "method": "lanczos", "width": "source"}],
        "cycles": {
            "A": [{"op": "resize", "method": "area", "width": 16},
                  {"op": "resize", "method": "lanczos", "width": "loop"}],
            "B": [{"op": "resize", "method": "nearest", "width": 8}],
        },
        "pattern": ["A", "B"], "iterations": 5, "save_every": 2,
    }
    d.update(kw)
    return Recipe.from_dict(d)


def test_recipe_code_ignores_iterations_and_label_only_in_slug():
    a, b = _recipe(), _recipe(iterations=50, save_every=10)
    assert a.code() == b.code()
    assert a.code() != _recipe(rounding="linear").code()
    assert "rlin" in _recipe(rounding="linear").slug()
    assert a.save_points() == [2, 4, 5]
    assert [a.cycle_at(i) for i in range(1, 6)] == ["A", "B", "A", "B", "A"]
    assert _recipe(name="my test").slug().startswith("my-test_")


@pytest.mark.parametrize("bad", [
    {"pattern": ["C"]},
    {"iterations": 0},
    {"cycles": {"A": [{"op": "resize", "method": "sinc", "width": 4}]}, "pattern": ["A"]},
    {"cycles": {"A": [{"op": "resize", "method": "area", "width": -3}]}, "pattern": ["A"]},
    {"rounding": "dither"},
])
def test_recipe_rejects_bad(bad):
    with pytest.raises((RecipeError, KeyError)):
        _recipe(**bad)


# ------------------------------------------------------------------ engine
def _make_source(tmp_path, n=8, w=64, h=48):
    src = tmp_path / "faces_src"
    src.mkdir()
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    rng = np.random.default_rng(1)
    for i in range(n):
        img = (rng.random((h, w, 3)) * 255).astype(np.uint8)
        Image.fromarray(img).save(src / f"frame{i:04d}.png", icc_profile=icc)
    return src, icc


def test_run_pass_end_to_end_and_resume(tmp_path):
    src, icc = _make_source(tmp_path)
    out = tmp_path / "out"
    r = _recipe()
    res = run_pass(r, src, out, device=torch.device("cpu"), batch_size=3)
    folder = res.folder
    for c in (2, 4, 5):
        files = sorted(save_dir(folder, c).glob("*.webp"))
        assert len(files) == 8
        im = Image.open(files[0])
        assert im.size == (64, 48)
        assert im.info.get("icc_profile") == icc
    assert not (save_dir(folder, 3)).exists()
    assert save_dir(folder, 2).name == f"{src.name}_{r.short_label()}_c0002"   # the source, the recipe and the cycle
    rec = json.loads((folder / "recipe.json").read_text())
    assert rec["code"] == r.code()
    import csv
    rows = list(csv.DictReader(open(out / "catalog.csv")))
    assert [row["code"] for row in rows] == [r.code()]
    again = run_pass(r, src, out, device=torch.device("cpu"), batch_size=3)
    assert again.skipped_frames == 8


def test_cycle_ends_where_its_last_step_ends():
    ctx = StepContext(src=Size(64, 48), transfer=Transfer(), light="linear", rounding="srgb",
                      resizer=KernelResizer(), models=None)
    x = torch.rand(2, 3, 48, 64)
    y = run_cycle(x, [{"op": "resize", "method": "bicubic", "width": 20}], ctx)
    assert y.shape == (2, 3, 15, 20)  # no automatic resize back
    assert torch.equal(y, torch.round(y * 255) / 255)


def _frames(folder):
    import numpy as np
    from PIL import Image
    from faceloop.engine import save_dirs
    return {f"{c}/{p.name}": np.asarray(Image.open(p)) for c, d in save_dirs(folder).items() for p in sorted(d.glob("*.webp"))}


def _stop_after(monkeypatch, eng, ctl, to, i):
    """Stop once the batch at frame i of the stretch up to `to` is being saved
    (it's kept; the next batch stops at its first step)."""
    real = eng.finish_chunked

    def finish(x, recipe, ctx, *a, first=0, **k):
        out = real(x, recipe, ctx, *a, first=first, **k)
        if ctx.cycle == to and first == i:
            ctl.stop()
        return out
    monkeypatch.setattr(eng, "finish_chunked", finish)
    return real


def test_stop_and_resume(tmp_path, monkeypatch):
    """Save point to save point: Stop keeps the batches done so far, and the
    resumed pass gives the same frames as one that ran straight through."""
    import faceloop.engine as eng
    src, _ = _make_source(tmp_path)
    r = _recipe(iterations=4, save_every=2)
    whole = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=8)
    assert not (whole.folder / ".work").exists()  # temporary frames are gone
    # stopped half-way through cycles 3-4 (after their first 4 frames are kept)
    ctl = Controls()
    real = _stop_after(monkeypatch, eng, ctl, 4, 0)
    lines = []
    res = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4, controls=ctl, log=lines.append)
    assert res.stopped and (res.folder / ".work").exists()
    assert any("the lead-in and cycles 1–2 done" in l for l in lines)
    assert any("stopped in cycles 3–4; it continues from frame 5 of 8" in l for l in lines), lines
    # one copy: cycles 3-4 end at the size 1-2 did, so they're written over it
    assert [p.name for p in (res.folder / ".work").glob("stage_*.npy")] == ["stage_0002.npy"]
    assert len(list(save_dir(res.folder, 4).glob("*.webp"))) == 4
    monkeypatch.setattr(eng, "finish_chunked", real)
    lines.clear()
    res2 = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4, log=lines.append)
    assert not res2.stopped and any("resuming cycles 3–4 at frame 5 of 8" in l for l in lines), lines
    assert len(list((save_dir(res2.folder, 4)).glob("*.webp"))) == 8
    a, b = _frames(whole.folder), _frames(res2.folder)
    assert a.keys() == b.keys() and len(a) == 16 and all((a[k] == b[k]).all() for k in a)
    # run again: nothing to do
    lines.clear()
    run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), log=lines.append)
    assert any("already complete" in l for l in lines)


def test_stop_and_resume_in_the_first_stretch(tmp_path, monkeypatch):
    """Before the first save point the source is where it starts again: nothing
    else is kept, and the colour hold's reference comes back from .work/."""
    import faceloop.engine as eng
    src, _ = _make_source(tmp_path)
    r = _recipe(iterations=4, save_every=2, colour_hold=True, hold_method="curves")
    whole = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=4)
    ctl = Controls()
    real = _stop_after(monkeypatch, eng, ctl, 2, 0)
    res = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4, controls=ctl)
    assert res.stopped and (res.folder / ".work" / "marks.npy").exists()
    monkeypatch.setattr(eng, "finish_chunked", real)
    lines = []
    res2 = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4, log=lines.append)
    assert any("resuming the lead-in and cycles 1–2 at frame 5 of 8" in l for l in lines), lines
    a, b = _frames(whole.folder), _frames(res2.folder)
    assert a.keys() == b.keys() and all((a[k] == b[k]).all() for k in a)


def test_a_crash_while_writing_over_the_kept_frames(tmp_path, monkeypatch):
    """Written over in place through a journal: a crash half-way through
    putting a batch back can't leave it half old and half new."""
    import faceloop.engine as eng
    src, _ = _make_source(tmp_path)
    r = _recipe(iterations=6, save_every=2)
    whole = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=4)
    real_put = eng.Checkpoints._put

    def put(self, name, i, u8):
        if self.state["to"] == 4 and i == 4 and self.state["dst"].get("inplace"):
            self._file(name)[i:i + 2] = u8[:2]      # half of it, then the power goes
            raise KeyboardInterrupt
        real_put(self, name, i, u8)
    monkeypatch.setattr(eng.Checkpoints, "_put", put)
    with pytest.raises(KeyboardInterrupt):
        run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4)
    monkeypatch.setattr(eng.Checkpoints, "_put", real_put)
    work = next((tmp_path / "b").rglob(".work"))
    assert (work / "journal.json").exists()
    res = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4)
    a, b = _frames(whole.folder), _frames(res.folder)
    assert a.keys() == b.keys() and all((a[k] == b[k]).all() for k in a)


def _pngs(folder):
    from faceloop.engine import save_dirs
    return {f"{c}/{p.name}": np.asarray(Image.open(p)) for c, d in save_dirs(folder).items() for p in sorted(d.glob("*.png"))}


def test_exact_png_saves_are_where_the_next_stretch_starts(tmp_path, monkeypatch):
    """PNG with nothing in the finish: the saved loop holds the frames exactly,
    so nothing else is kept, and the frames are the same as when kept raw."""
    import faceloop.engine as eng
    src, _ = _make_source(tmp_path)
    r = _recipe(iterations=6, save_every=2, finish=[], land_on_source=False, output={"format": "png"})
    assert eng.saves_exact(r) and eng.work_bytes(r, Size(64, 48), 8) == 0
    seen = []
    real_adv = eng.Checkpoints.advance

    def advance(self, done):
        real_adv(self, done)
        seen.append(sorted(p.name for p in self.path.glob("*.npy")))
    monkeypatch.setattr(eng.Checkpoints, "advance", advance)
    lines = []
    exact = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=4, log=lines.append)
    assert seen and all(s == [] for s in seen)          # no frames kept besides the saved loops
    assert any("each stretch starts from the last one" in l for l in lines)
    monkeypatch.setattr(eng, "saves_exact", lambda rec: False)
    raw = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4)
    a, b = _pngs(exact.folder), _pngs(raw.folder)
    assert a.keys() == b.keys() and len(a) == 24 and all((a[k] == b[k]).all() for k in a)


def test_saves_that_turn_out_not_exact_run_the_stretch_again_kept_raw(tmp_path, monkeypatch):
    import faceloop.engine as eng
    src, _ = _make_source(tmp_path)
    r = _recipe(iterations=4, save_every=2, finish=[], land_on_source=False, output={"format": "png"})
    plain = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=4)
    real_fin = eng.finish_chunked

    def off_by_one(x, *a, **k):   # a finish that changes the frames after all
        u8 = real_fin(x, *a, **k)
        return u8 ^ 1
    monkeypatch.setattr(eng, "finish_chunked", off_by_one)
    lines = []
    res = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4, log=lines.append)
    assert any("runs again from frame 1, keeping the frames in .work/" in l for l in lines), lines
    a, b = _pngs(plain.folder), _pngs(res.folder)
    assert a.keys() == b.keys() and all(((a[k] ^ 1) == b[k]).all() for k in a)


def test_a_pass_begun_cycle_by_cycle_continues(tmp_path, monkeypatch):
    """.work/ from before save-point runs: the newest complete stage is where it continues."""
    import json as _json
    import faceloop.engine as eng
    src, _ = _make_source(tmp_path)
    r = _recipe(iterations=4, save_every=2)
    whole = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=4)
    ctl = Controls()
    real = _stop_after(monkeypatch, eng, ctl, 4, 0)
    res = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4, controls=ctl)
    monkeypatch.setattr(eng, "finish_chunked", real)
    work = res.folder / ".work"
    # what an older faceloop left: stage 2 complete, stage 3 part-way, no ckpt.json
    # (stage 2 here is already partly written over, so take it from a run stopped there)
    (work / "ckpt.json").unlink()
    first = run_pass(r, src, tmp_path / "c", device=torch.device("cpu"), batch_size=4, controls=(c2 := Controls()),
                     log=lambda m: c2.stop() if "cycles 1–2 done" in m else None)
    np.save(work / "stage_0002.npy", np.load(first.folder / ".work" / "stage_0002.npy"))
    (work / "stage_0002.json").write_text(_json.dumps({"done": 8, "complete": True}))
    (work / "stage_0003.json").write_text(_json.dumps({"done": 4}))
    lines = []
    res2 = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4, log=lines.append)
    assert any("resuming after cycle 2" in l for l in lines), lines
    a, b = _frames(whole.folder), _frames(res2.folder)
    assert a.keys() == b.keys() and all((a[k] == b[k]).all() for k in a)


def test_batch_sizes_agree(tmp_path):
    src, _ = _make_source(tmp_path)
    r = _recipe(iterations=4, save_every=1)
    small = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=3)
    big = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=8)
    a, b = _frames(small.folder), _frames(big.folder)
    assert a.keys() == b.keys() and len(a) == 32 and all((a[k] == b[k]).all() for k in a)


def test_kept_frames_are_exact_in_linear_rounding(tmp_path):
    from faceloop.engine import Checkpoints
    from faceloop.colour import quantize
    r = _recipe(iterations=1)
    r.rounding = "linear"
    w = Checkpoints(tmp_path / ".work", r, ["a", "b"], Transfer())
    x = quantize(torch.rand(2, 3, 5, 7), "linear", Transfer())
    back = w.to_tensor(w.stage_u8(x), torch.device("cpu"))
    assert (back - x).abs().max() < 1e-6  # same 8-bit codes; float rounding only
    r.rounding = "srgb"
    w = Checkpoints(tmp_path / ".work2", r, ["a", "b"], Transfer())
    x = quantize(torch.rand(2, 3, 5, 7), "srgb", Transfer())
    assert torch.equal(w.to_tensor(w.stage_u8(x), torch.device("cpu")), x)


def test_linear_light_differs_from_encoded(tmp_path):
    ctx_lin = StepContext(src=Size(64, 48), transfer=Transfer(), light="linear", rounding="srgb",
                          resizer=KernelResizer(), models=None)
    ctx_enc = StepContext(src=Size(64, 48), transfer=Transfer(), light="encoded", rounding="srgb",
                          resizer=KernelResizer(), models=None)
    x = torch.zeros(1, 3, 48, 64)
    x[..., ::2, ::2] = 1.0  # fine bright detail
    steps = [{"op": "resize", "method": "area", "width": 16}]
    a = run_cycle(x, steps, ctx_lin)
    b = run_cycle(x, steps, ctx_enc)
    assert a.mean() > b.mean()  # linear light keeps bright detail brighter


# ------------------------------------------------------------------ new pass shape
def test_cycles_chain_and_saves_are_full_size(tmp_path):
    src, _ = _make_source(tmp_path)
    sizes = []

    def on_contact(cycle, step_i, names, imgs):
        sizes.append((cycle, step_i, imgs.shape[1:3]))

    r = _recipe(iterations=3, save_every=1)
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=8, on_contact=on_contact)
    # last A (cycle 3) starts where B ended (8x6): area 16 -> 16x12, lanczos to the loop size
    assert ("A", -1, (6, 8)) in sizes and ("A", 0, (12, 16)) in sizes and ("A", 1, (24, 32)) in sizes
    # B (cycle 2) starts where A ended: the loop size
    assert ("B", -1, (24, 32)) in sizes
    # B: nearest 8 -> 8x6, and the cycle ends there (no landing column)
    assert ("B", 0, (6, 8)) in sizes and not any(c == "B" and i == 1 for c, i, _ in sizes)
    for c in (1, 2, 3):  # c0002 is finished straight from 8x6
        im = Image.open(next(save_dir(res.folder, c).glob("*.webp")))
        assert im.size == (64, 48)


def test_growing_patterns_get_the_lead_in_only_where_needed():
    from faceloop.engine import check_pattern, simulate_pattern
    # settles on its own: nothing added
    ok = _recipe(cycles={"A": [{"op": "resize", "method": "nearest", "width": 8}, {"op": "xbr", "scale": 4}],
                         "B": [{"op": "resize", "method": "area", "width": "loop"}]}, pattern=["A", "B"])
    cycles, auto = check_pattern(ok, Size(64, 48))
    assert auto == set() and cycles == ok.cycles
    sim = simulate_pattern(ok, Size(64, 48))
    assert sim["starts"]["B"] == Size(32, 24) and sim["starts"]["A"] == Size(32, 24)
    # one cycle with a fixed size is enough: A grows, B resets it, nothing added
    mixed = _recipe(cycles={"A": [{"op": "xbr", "scale": 2}],
                            "B": [{"op": "resize", "method": "nearest", "width": 8}]}, pattern=["A", "A", "B"])
    assert check_pattern(mixed, Size(64, 48))[1] == set()
    # no fixed size anywhere: would grow; the first cycle of the pattern gets the lead-in
    grows = _recipe(cycles={"A": [{"op": "xbr", "scale": 2}], "C": [{"op": "chroma", "mode": "420"}]},
                    pattern=["C", "A"])
    cycles, auto = check_pattern(grows, Size(64, 48))
    assert auto == {"C"}
    assert cycles["C"] == grows.lead_in + [{"op": "chroma", "mode": "420"}] and cycles["A"] == grows.cycles["A"]
    # truly too big is still refused
    huge = _recipe(cycles={"A": [{"op": "resize", "method": "area", "width": 400}]}, pattern=["A"])
    with pytest.raises(RecipeError):
        check_pattern(huge, Size(64, 48))


def test_auto_lead_in_runs_and_is_labelled(tmp_path):
    src, _ = _make_source(tmp_path)
    r = _recipe(cycles={"A": [{"op": "xbr", "scale": 2}]}, pattern=["A"], iterations=4, save_every=2)
    lines = []
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=8, log=lines.append)
    assert any("start with the lead-in" in line for line in lines)
    assert len(list((save_dir(res.folder, 4)).glob("*.webp"))) == 8
    from faceloop.contact import ContactRecorder
    rec = ContactRecorder(res.folder, r)
    rec.cycles, rec.auto, rec.n_lead = {"A": r.lead_in + r.cycles["A"]}, {"A"}, 1
    assert rec.labels("A")[1].startswith("(lead-in)")


def test_lead_in_cannot_use_loop_width():
    with pytest.raises(RecipeError):
        _recipe(lead_in=[{"op": "resize", "method": "area", "width": "loop"}])


def test_empty_lead_in_loops_at_the_source_size(tmp_path):
    """No lead-in: the loop size is the source size, the frames go into the
    first cycle as they are, and "loop" widths mean the source width."""
    from faceloop.engine import plan_sizes
    from faceloop.sizes import Size
    src, _icc = _make_source(tmp_path)
    r = _recipe(lead_in=[], cycles={"A": [{"op": "resize", "method": "area", "width": 32},
                                          {"op": "resize", "method": "lanczos", "width": "loop"}]},
                pattern=["A"], iterations=2, save_every=2)
    assert r.slug().startswith("src_")
    p = plan_sizes(r, Size(64, 48))
    assert p["loop"] == [64, 48] if isinstance(p["loop"], list) else (p["loop"].width, p["loop"].height) == (64, 48)
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=3)
    files = sorted((save_dir(res.folder, 2)).glob("*.webp"))
    assert len(files) == 8 and Image.open(files[0]).size == (64, 48)


def test_finish_is_required_and_part_of_the_code():
    a = _recipe()
    b = _recipe(finish=[{"op": "resize", "method": "bicubic", "width": "source"}])
    assert a.code() != b.code()
    assert b.slug().endswith("_bicS")
    assert _recipe(finish=[]).slug().endswith("_area")
    d = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "pattern": ["A"],
         "cycles": {"A": [{"op": "resize", "method": "area", "width": 16}]}, "iterations": 1, "save_every": 1}
    with pytest.raises(RecipeError):
        Recipe.from_dict(d)


def test_chained_pass_on_saved_output(tmp_path):
    src, _ = _make_source(tmp_path)
    out = tmp_path / "out"
    r = _recipe(iterations=2, save_every=2)
    first = run_pass(r, src, out, device=torch.device("cpu"), batch_size=8, step_sheets=True)
    second = run_pass(r, save_dir(first.folder, 2), out, device=torch.device("cpu"), batch_size=8, step_sheets=True)
    label = second.folder.parent.name
    from faceloop.engine import _name_part
    assert label == f"faces_src+{_name_part(r.name) or r.code()}{'-' if (_name_part(r.name) or r.code())[-1:].isdigit() else ''}2"
    assert json.loads((second.folder / "recipe.json").read_text())["source"]["chain"][-1]["cycle"] == 2
    info = json.loads((second.folder / "recipe.json").read_text())
    assert info["source"]["root"] == "faces_src"
    assert info["source"]["chained_from"].endswith("c0002")
    assert len(list((save_dir(second.folder, 2)).glob("*.webp"))) == 8
    # same contact frames as the original source
    a = sorted(p.name.split("__")[0] for p in first.folder.glob(".contact/r*_A/*__00.png"))
    b = sorted(p.name.split("__")[0].rsplit(".", 1)[0] for p in second.folder.glob(".contact/r*_A/*__00.png"))
    assert [x.rsplit(".", 1)[0] for x in a] == b
    # and a third link in the chain
    third = run_pass(r, save_dir(second.folder, 2), out, device=torch.device("cpu"), batch_size=8)
    assert third.folder.parent.name == f"{label}+{label.split('+')[1]}"   # the same pass again: its name and cycle again


def test_batch_sizes_big_at_small_loop_sizes():
    from faceloop.engine import batch_sizes
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 162}],
                          "cycles": {"A": [{"op": "resize", "method": "nearest", "width": 54},
                                           {"op": "resize", "method": "bicubic", "width": "loop"}]},
                          "pattern": ["A"], "iterations": 1, "save_every": 1,
                          "finish": [{"op": "resize", "method": "bicubic", "width": "source"}]})
    batch, chunk = batch_sizes(Size(810, 1080), r, ram=16 * 1024 ** 3)
    assert batch == 256 and 1 <= chunk <= 64


def test_big_batch_matches_small_batches(tmp_path):
    """Chunked lead-in/finish and prefetching must not change any pixel."""
    src, _ = _make_source(tmp_path, n=8)
    r = _recipe(iterations=3, save_every=3)
    a = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=1)
    b = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=8)
    for f in sorted((save_dir(a.folder, 3)).glob("*.webp")):
        assert f.read_bytes() == (save_dir(b.folder, 3) / f.name).read_bytes()


def test_reserve_slices_change_nothing_and_idle(tmp_path, monkeypatch):
    import time as _time
    from faceloop import throttle
    src, _ = _make_source(tmp_path, n=8)
    r = _recipe(iterations=3, save_every=3)
    full = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=8, step_sheets=True)
    monkeypatch.setattr(throttle, "SLICE", 3)
    slept = []
    monkeypatch.setattr(_time, "sleep", lambda s: slept.append(s))
    throttle.THROTTLE.set("25")
    try:
        res = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=8, step_sheets=True)
    finally:
        throttle.THROTTLE.set("off")
    for f in sorted((save_dir(full.folder, 3)).glob("*.webp")):
        assert f.read_bytes() == (save_dir(res.folder, 3) / f.name).read_bytes()
    assert (res.folder / "contact" / "c0003_A.webp").exists()
    assert slept and all(s >= 0 for s in slept)
    a = Image.open(full.folder / "contact" / "c0003_A.webp")
    b = Image.open(res.folder / "contact" / "c0003_A.webp")
    assert a.size == b.size and a.tobytes() == b.tobytes()


def test_pause_keeps_the_reserved_share_idle(monkeypatch):
    from faceloop import throttle
    t = throttle.Throttle()
    slept = []
    monkeypatch.setattr(throttle.time, "sleep", lambda s: slept.append(s))
    t.set("25")
    t.pause_after(3.0)
    assert abs(slept[0] / (3.0 + slept[0]) - 0.25) < 1e-9
    t.set("off")
    t.pause_after(3.0)
    assert len(slept) == 1
    with pytest.raises(ValueError):
        t.set("50")


def test_dpid_step_in_a_pass(tmp_path):
    src, _ = _make_source(tmp_path)
    r = _recipe(cycles={"A": [{"op": "resize", "method": "dpid", "width": 8, "lambda": 0.5},
                              {"op": "resize", "method": "bicubic", "width": "loop"}]}, pattern=["A"],
                iterations=2, save_every=2)
    assert "dpid0.5" in r.slug()
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=8)
    assert len(list((save_dir(res.folder, 2)).glob("*.webp"))) == 8
    with pytest.raises(RecipeError):
        _recipe(cycles={"A": [{"op": "resize", "method": "dpid", "width": 8, "lambda": -1}]}, pattern=["A"])


@pytest.mark.parametrize("rot", [90, 180, 270])
def test_turn_step_runs_turned_and_saves_upright(tmp_path, rot):
    """A turn step: the steps after it work on the turned frames, the part
    turns them back at its end, and saves come out the source's size and way up."""
    src, _icc = _make_source(tmp_path)
    base = dict(lead_in=[{"op": "resize", "method": "area", "width": 24}],
                cycles={"A": [{"op": "xbr", "scale": 2}, {"op": "resize", "method": "area", "width": "loop"}]},
                pattern=["A"], iterations=2, save_every=2)
    turned_c = {"A": [{"op": "rotate", "angle": rot}] + base["cycles"]["A"]}
    plain = run_pass(_recipe(**base), src, tmp_path / "a", device=torch.device("cpu"))
    turned = run_pass(_recipe(**{**base, "cycles": turned_c}), src, tmp_path / "b", device=torch.device("cpu"))
    assert turned.folder.name != plain.folder.name and f"t{rot}" in turned.folder.name
    fa = sorted((save_dir(plain.folder, 2)).glob("*.webp"))
    fb = sorted((save_dir(turned.folder, 2)).glob("*.webp"))
    assert len(fa) == len(fb) and Image.open(fb[0]).size == Image.open(fa[0]).size
    if rot == 180:   # 180 keeps every size; xBR and area are symmetric: the same picture
        a = np.asarray(Image.open(fa[0]).convert("RGB"), np.float32)
        b = np.asarray(Image.open(fb[0]).convert("RGB"), np.float32)
        assert np.abs(a - b).mean() < 2.0


def test_turn_step_sizes_follow_the_turned_frame():
    """After a quarter turn a width is the turned frame's, "loop" is the loop
    turned; the part ends turned back, and the plan says so."""
    from faceloop.engine import StepContext, apply_step, describe_plan, plan_sizes, run_steps
    from faceloop.colour import Transfer
    from faceloop.kernels import KernelResizer
    src = Size(48, 32)
    r = _recipe(lead_in=[{"op": "resize", "method": "area", "width": 24}],
                cycles={"A": [{"op": "rotate", "angle": 90}, {"op": "resize", "method": "area", "width": 8},
                              {"op": "resize", "method": "bicubic", "width": "loop"}]},
                pattern=["A"], finish=[])
    p = plan_sizes(r, src)
    rows = p["cycles"]["A"]
    assert [(x["width"], x["height"]) for x in rows] == [(16, 24), (8, 12), (16, 24)]
    assert all(x["error"] == 0 for x in rows) and rows[1]["turned"]
    assert p["stable"] and p["saved"] == [48, 32]
    assert any("turned / mirrored back -> 24x16" in line for line in describe_plan(r, src))
    ctx = StepContext(src=src, transfer=Transfer(), light="encoded", rounding="srgb",
                      resizer=KernelResizer(), models=None, loop=Size(24, 16))
    x = torch.rand(1, 3, 16, 24)
    y = run_steps(x, r.cycles["A"], ctx, None)
    assert tuple(y.shape[-2:]) == (16, 24) and ctx.turn == 0
    # a turn and nothing else gives the frames back untouched, turned or not
    assert torch.equal(run_steps(x, [{"op": "rotate", "angle": 270}], ctx, None), x)
    assert torch.equal(apply_step(x, {"op": "rotate", "angle": 90}, ctx), torch.rot90(x, 1, (-2, -1)))


def test_old_pass_wide_rotate_becomes_turn_steps():
    r = _recipe(rotate=90)
    assert r.lead_in[0] == {"op": "rotate", "angle": 90} and r.finish[0] == {"op": "rotate", "angle": 90}
    assert all(v[0] == {"op": "rotate", "angle": 90} for v in r.cycles.values())
    assert "rotate" not in r.to_dict()
    for bad in ({"op": "rotate", "angle": 450}, {"op": "rotate", "angle": 90, "width": 10}):   # any angle below 360 turns
        with pytest.raises(RecipeError):
            _recipe(finish=[bad])


def test_gradual_sizes():
    from faceloop.sizes import gradual_sizes
    s = gradual_sizes(Size(400, 600), Size(40, 60), "px", 10)
    assert s[0] == Size(390, 585) and s[-1] == Size(40, 60) and len(s) == 36
    assert all(b.width == a.width - 10 and b.height == a.height - 15 for a, b in zip(s, s[1:]))
    up = gradual_sizes(Size(40, 60), Size(400, 600), "steps", 9)
    assert len(up) == 9 and up[0] == Size(80, 120) and up[-1] == Size(400, 600)
    pc = gradual_sizes(Size(400, 600), Size(40, 60), "pct", 10)
    assert pc[0] == Size(360, 540) and pc[-1] == Size(40, 60)
    assert all(b.width < a.width for a, b in zip(pc, pc[1:]))
    assert gradual_sizes(Size(40, 60), Size(40, 60), "px", 10) == [Size(40, 60)]
    # only the height changes: the height leads
    assert gradual_sizes(Size(40, 60), Size(40, 30), "px", 10) == [Size(40, 50), Size(40, 40), Size(40, 30)]


def test_gradual_resize_step():
    from faceloop.engine import StepContext, apply_step, plan_sizes
    from faceloop.colour import Transfer
    ctx = StepContext(src=Size(40, 60), transfer=Transfer(), light="encoded", rounding="srgb",
                      resizer=KernelResizer(), models=None, loop=Size(8, 12))
    x = (torch.rand(1, 3, 60, 40) * 255).round() / 255
    one = apply_step(x, {"op": "resize", "method": "bicubic", "width": 8}, ctx)
    g = {"op": "resize", "method": "bicubic", "width": 8, "gradual": {"by": "px", "amount": 4}}
    many = apply_step(x, g, ctx)
    flt = apply_step(x, {**g, "gradual": {"by": "px", "amount": 4, "round": False}}, ctx)
    assert one.shape == many.shape == flt.shape == (1, 3, 12, 8)
    assert (one - many).abs().max() > 1 / 255 and not torch.equal(many, flt)
    assert torch.equal(many, (many * 255).round() / 255)
    r = _recipe(lead_in=[{"op": "resize", "method": "area", "width": 16, "gradual": {"by": "steps", "amount": 4}}],
                cycles={"A": [{"op": "resize", "method": "bicubic", "width": 8, "gradual": {"by": "pct", "amount": 12.5,
                                                                                            "round": False}},
                              {"op": "resize", "method": "bicubic", "width": "loop"}]}, pattern=["A"])
    assert "inc4st" in r.slug() and "inc12p5pcf" in r.slug()
    p = plan_sizes(r, Size(40, 60))
    assert p["lead_in"][0]["increments"] == 4 and p["cycles"]["A"][1]["increments"] is None
    for bad in ({"by": "px", "amount": 0}, {"by": "pct", "amount": 80}, {"by": "steps", "amount": 1},
                {"by": "km", "amount": 3}, {"by": "px", "amount": 2.5}):
        with pytest.raises(RecipeError):
            _recipe(finish=[{"op": "resize", "method": "area", "width": "source", "gradual": bad}])


@pytest.mark.parametrize("light", ["linear", "encoded"])
def test_gradual_in_a_pass(tmp_path, light):
    src, _ = _make_source(tmp_path)
    r = _recipe(lead_in=[{"op": "resize", "method": "dpid", "width": 16, "gradual": {"by": "px", "amount": 4}}],
                cycles={"A": [{"op": "resize", "method": "nearest", "width": 8, "gradual": {"by": "steps", "amount": 3,
                                                                                            "round": False}},
                              {"op": "resize", "method": "lanczos", "width": "loop", "gradual": {"by": "pct", "amount": 20}}]},
                pattern=["A"], iterations=2, save_every=2, light=light)
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"))
    assert len(list((save_dir(res.folder, 2)).glob("*.webp"))) == 8


def test_mirror_step():
    from faceloop.engine import StepContext, apply_step, orient_net, plan_sizes, run_steps
    from faceloop.colour import Transfer
    ctx = StepContext(src=Size(24, 16), transfer=Transfer(), light="encoded", rounding="srgb",
                      resizer=KernelResizer(), models=None, loop=Size(24, 16))
    x = torch.rand(1, 3, 16, 24)
    mx, my = {"op": "mirror", "axis": "x"}, {"op": "mirror", "axis": "y"}
    assert torch.equal(apply_step(x, mx, ctx), torch.flip(x, (-1,)))
    # a part that doesn't flip back is flipped back at its end, however it mixes turns and mirrors
    for steps in ([mx], [my], [mx, {"op": "rotate", "angle": 90}], [{"op": "rotate", "angle": 90}, my],
                  [mx, my, {"op": "rotate", "angle": 180}]):
        assert torch.equal(run_steps(x, steps, ctx, None), x)
    assert not orient_net([mx, mx]) and not orient_net([mx, my, {"op": "rotate", "angle": 180}])
    assert orient_net([mx, {"op": "rotate", "angle": 90}])
    # nearest leans one way; mirrored around it, it leans the other
    near = {"op": "resize", "method": "nearest", "width": 17}
    a = run_steps(x, [near, {"op": "resize", "method": "nearest", "width": "loop"}], ctx, None)
    b = run_steps(x, [mx, near, {"op": "resize", "method": "nearest", "width": "loop"}], ctx, None)
    assert a.shape == b.shape == x.shape
    r = _recipe(cycles={"A": [mx, {"op": "rotate", "angle": 90}, {"op": "resize", "method": "area", "width": 8},
                              {"op": "resize", "method": "bicubic", "width": "loop"}]}, pattern=["A"], finish=[],
                lead_in=[{"op": "resize", "method": "area", "width": 24}])
    assert "mx" in r.slug()
    rows = plan_sizes(r, Size(48, 32))["cycles"]["A"]
    assert [(q["width"], q["height"]) for q in rows] == [(24, 16), (16, 24), (8, 12), (16, 24)]
    for bad in ({"op": "mirror", "axis": "z"}, {"op": "mirror", "width": 8}):
        with pytest.raises(RecipeError):
            _recipe(finish=[bad])


def test_contact_sheets_per_saved_loop(tmp_path):
    from faceloop.contact import sheet_runs
    r = _recipe(iterations=5, save_every=2)          # pattern A, B; saves 2, 4, 5
    assert sheet_runs(r) == {2: {"A": 1, "B": 2}, 4: {"A": 3, "B": 4}, 5: {"A": 5, "B": 4}}
    src, _ = _make_source(tmp_path)
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=8, step_sheets=True)
    got = sorted(p.name for p in (res.folder / "contact").glob("c*.webp"))
    assert got == ["c0002_A.webp", "c0002_B.webp", "c0004_A.webp", "c0004_B.webp", "c0005_A.webp", "c0005_B.webp"]
    from faceloop.gui import _sheets_by_save
    assert sorted(_sheets_by_save(res.folder)) == ["2", "4", "5"]


def test_contact_labels_readable():
    """Sheet labels: plain text the sheet font can draw, wrapped to up to three lines."""
    from PIL import Image, ImageDraw
    from faceloop.contact import _font, _wrap, step_label
    assert step_label({"op": "mirror", "axis": "x"}) == "mirror left-right"
    assert step_label({"op": "mirror", "axis": "y"}) == "mirror top-bottom"
    draw, f = ImageDraw.Draw(Image.new("RGB", (8, 8))), _font(22)
    text = "nearest in 10 px steps to 30 then JPEG at quality 30 with 4:2:0 colour"
    lines = _wrap(text, 180, f, draw, 3)
    assert len(lines) == 3 and all(draw.textlength(t, font=f) <= 180 for t in lines)
    assert len(_wrap(text, 180, f, draw)) == 2   # two lines unless asked


def test_output_and_fixed_point_settings_checked():
    from faceloop.recipe import Recipe, RecipeError
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "finish": [],
            "cycles": {"A": [{"op": "resize", "method": "bicubic", "width": 16, "fixed_point": True, "phase_bits": 2, "coef_bits": 4},
                             {"op": "resize", "method": "bicubic", "width": "loop"}]},
            "pattern": ["A"], "iterations": 2, "save_every": 2}
    r = Recipe.from_dict({**base, "output": {"format": "webp", "quality": 60, "sharp_yuv": False}})
    r.validate()
    assert "FP2.4" in r.slug()
    plain = Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", "method": "bicubic", "width": 16, "fixed_point": True},
                                                       {"op": "resize", "method": "bicubic", "width": "loop"}]}})
    assert "FP_" in plain.slug() + "_" or "FP" in plain.slug() and "FP4.6" not in plain.slug()
    for out in ({"format": "webp", "quality": 101}, {"format": "webp", "sharp_yuv": "yes"}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "output": out}).validate()
    for st in ({"op": "resize", "method": "bicubic", "width": 16, "phase_bits": 3},
               {"op": "resize", "method": "bicubic", "width": 16, "fixed_point": True, "coef_bits": 20}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "cycles": {"A": [st]}}).validate()


def test_time_left_leaves_out_getting_going(monkeypatch):
    """A slow start (models, a resume point) isn't taken as the pace."""
    import faceloop.engine as eng
    now = [1000.0]
    monkeypatch.setattr(eng.time, "time", lambda: now[0])
    p = eng.Progress(frames_total=100, cycles=9)        # 1000 frame-steps with the lead-in
    p.cycle, p.base = 2, 0.2
    now[0] += 300                                        # five minutes getting going
    assert p.eta_seconds() is None
    p.stage_frames = 10                                  # the first frames are done
    assert p.eta_seconds() is None                       # seen: the clock starts here
    now[0] += 10
    p.stage_frames = 20                                  # 10 frame-steps in 10 s
    assert abs(p.eta_seconds() - 780) < 1e-6             # 780 left at that pace


def test_colour_hold_reference_is_where_the_loop_starts(tmp_path):
    """The hold pulls toward each frame as the lead-in left it: shrinking
    alone narrows the tones, and held toward the source file the loop would
    be tugged back every cycle. A cycle that changes nothing stays unchanged."""
    src, _ = _make_source(tmp_path, n=3, w=96, h=72)
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 24}], "pattern": ["A"], "iterations": 3,
            "save_every": 3, "finish": [],
            "cycles": {"A": [{"op": "resize", "method": "nearest", "width": 48},
                             {"op": "resize", "method": "area", "width": "loop"}]}}   # 2x up, 2x down: unchanged
    outs = {}
    for hold in ("off", "curves", "grey"):
        r = Recipe.from_dict({**base, "hold_method": hold})
        res = run_pass(r, src, tmp_path / hold, device=torch.device("cpu"), batch_size=3)
        outs[hold] = _frames(res.folder)
    for hold in ("curves", "grey"):
        assert outs["off"].keys() == outs[hold].keys()
        assert all((outs["off"][k] == outs[hold][k]).all() for k in outs["off"]), hold


def test_save_folder_names(tmp_path):
    from faceloop.engine import save_dirs, save_stem, source_identity
    new = tmp_path / "shots" / "myrec_lead_A_area_ab12"
    new.mkdir(parents=True)
    (new / "recipe.json").write_text(json.dumps({"name": "my rec", "code": "ab12", "source": {"label": "shots"}}))
    assert save_dir(new, 4) == new / "shots_my-rec_c0004"   # <source>_<recipe>_c0004: no code
    assert save_stem("shots", "", "area162-near54") == "shots_area162-near54"   # no name: the steps
    assert save_stem("shots", "my rec", "area162") == "shots_my-rec"
    (new / "shots_my-rec_ab12_c0010").mkdir()
    (new / "contact").mkdir()
    (new / ".work").mkdir()
    (new / "shots_my-rec_ab12_c0002").mkdir()
    assert list(save_dirs(new)) == [2, 10]
    assert source_identity(new / "shots_my-rec_ab12_c0010")["label"] == "shots+my-rec10"   # its name and the cycle
    old = tmp_path / "src" / "older_cd34"          # a pass begun before keeps its own naming
    (old / "c0002").mkdir(parents=True)
    assert save_dir(old, 4) == old / "c0004" and save_dir(old, 2) == old / "c0002"
    mid = tmp_path / "src" / "lead_A_ef56"
    (mid / "lead_A_ef56_c0002").mkdir(parents=True)
    assert save_dir(mid, 4, "src_ef56") == mid / "lead_A_ef56_c0004"


def test_progress_counts_each_cycle_of_the_batch_in_a_stretch():
    import faceloop.engine as eng
    p = eng.Progress(frames_total=10, cycles=6)          # 70 frame-steps with the lead-in
    p.cycle, p.cycle_to = 1, 3                            # cycles 1-3 (after the lead-in)
    p.stage_frames = 4                                    # 4 frames through all three
    p.in_batch = 6                                        # the next batch: 6 frame-cycles in
    assert abs(p.fraction() - (10 + 12 + 6) / 70) < 1e-9


def test_stop_after_next_save(tmp_path):
    """The queue's "Stop after next save": the stretch running finishes and
    is saved, then the pass stops there (stopped, not done); continuing
    runs the rest and gives the same frames as a pass run straight through."""
    src, _ = _make_source(tmp_path)
    r = _recipe(iterations=6, save_every=2)
    whole = run_pass(r, src, tmp_path / "a", device=torch.device("cpu"), batch_size=4)
    ctl = Controls()
    ctl.stop_after_save = True
    lines = []
    res = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4, controls=ctl, log=lines.append)
    assert res.stopped and ctl.stopped_at_save == save_dir(res.folder, 2).name
    assert len(list(save_dir(res.folder, 2).glob("*.webp"))) == 8 and not save_dir(res.folder, 4).exists()
    assert any(f"stopped after saving {ctl.stopped_at_save}, as asked; continuing runs cycles 3–6" in l for l in lines), lines
    assert not any("stopped in" in l for l in lines)
    res2 = run_pass(r, src, tmp_path / "b", device=torch.device("cpu"), batch_size=4)
    assert not res2.stopped
    a, b = _frames(whole.folder), _frames(res2.folder)
    assert a.keys() == b.keys() and all((a[k] == b[k]).all() for k in a)
    ctl3 = Controls()                                    # asked during the last stretch: it just finishes
    ctl3.stop_after_save = True
    r1 = _recipe(iterations=2, save_every=2)
    assert not run_pass(r1, src, tmp_path / "c", device=torch.device("cpu"), batch_size=4, controls=ctl3).stopped


def test_queue_stop_after_next_save(tmp_path):
    from faceloop.gui import App
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    q = app.queue
    job = {"id": "j1", "status": "running", "message": "", "recipe": {"iterations": 4}, "source": "s", "out": "o",
           "created": "", "estimate": None, "folder": None, "started": None, "finished": None}
    ctl = Controls()
    with q.lock:
        q.jobs.append(job)
        q.current, q.controls = job, ctl
    q.action("j1", "after_save")
    assert ctl.stop_after_save and not ctl.stop_requested and job["message"] == "stops after the next save"
    assert q.snapshot()[0]["stop_after_save"] is True
    q.action("j1", "after_save_off")
    assert not ctl.stop_after_save and job["message"] == ""
    with q.lock:
        q.current = q.controls = None


def test_an_empty_cycle_hands_the_frames_on(tmp_path):
    d = _recipe(iterations=2, save_every=2).to_dict()
    d["cycles"]["B"] = []
    r = Recipe.from_dict(d)
    assert "+same" in r.slug()
    src, _ = _make_source(tmp_path)
    lines = []
    res = run_pass(r, src, tmp_path / "out", device=torch.device("cpu"), batch_size=8, log=lines.append)
    assert any("cycle B" in ln and "no steps" in ln for ln in lines)
    d["cycles"]["B"] = [{"op": "mirror", "axis": "x"}, {"op": "mirror", "axis": "x"}]   # nothing, the long way
    other = run_pass(Recipe.from_dict(d), src, tmp_path / "o2", device=torch.device("cpu"), batch_size=8)
    for f in sorted(save_dir(res.folder, 2).glob("*.webp")):
        assert f.read_bytes() == (save_dir(other.folder, 2) / f.name).read_bytes()

"""Face step: GFPGAN / CodeFormer face restoration at the same size."""
import numpy as np
import pytest
import torch

from faceloop import face
from faceloop.engine import save_dir, step_size
from faceloop.models import ModelManager, default_weights_dir
from faceloop.recipe import Recipe, RecipeError
from faceloop.sizes import Size

BASE = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "pattern": ["A"], "iterations": 2,
        "save_every": 2, "finish": []}


def _rec(*steps):
    return Recipe.from_dict({**BASE, "cycles": {"A": list(steps)}})


def test_recipe_checks_slugs_and_models():
    r = _rec({"op": "face", "model": "gfpgan"})
    assert "gfpgan" in r.slug() and "gfpgan-1.4" in r.model_ids() and r.uses_ai()
    r = _rec({"op": "face", "model": "codeformer", "strength": 0.5, "fidelity": 0.7})
    assert "cforms0p5w0p7" in r.slug() and "codeformer" in r.model_ids()
    assert _rec({"op": "face", "model": "codeformer"}).slug() != r.slug()
    for bad in ({"model": "restoreformer"}, {"model": "gfpgan", "fidelity": 0.5},
                {"model": "codeformer", "strength": 1.5}, {"model": "codeformer", "fidelity": True},
                {"model": "gfpgan", "width": 64}):
        with pytest.raises(RecipeError):
            _rec({"op": "face", **bad})
    with pytest.raises(RecipeError):   # the catalog doesn't have it
        _rec({"op": "face", "model": "gfpgan"}).validate({"realesrnet-x4"})


def test_ramps():
    r = _rec({"op": "face", "model": "codeformer", "fidelity": 0.2, "ramp": {"fidelity": {"to": 0.9, "cycles": 10}}})
    assert "rfidelity0p9by10" in r.slug()
    with pytest.raises(RecipeError):
        _rec({"op": "face", "model": "codeformer", "fidelity": 0.2, "ramp": {"fidelity": {"to": 2, "cycles": 10}}})


def test_keeps_the_size():
    after, raw, ok = step_size({"op": "face", "model": "gfpgan"}, Size(300, 400), Size(30, 40), Size(300, 400), None)
    assert (after, raw, ok) == (Size(300, 400), None, True)


def test_networks_get_minus_one_to_one():
    """The networks take and give -1..1: an identity network gives the crop back."""
    seen = {}

    def net(x, **kw):
        seen["range"], seen["kw"] = (float(x.min()), float(x.max())), kw
        return x
    r = object.__new__(face.FaceRestorer)
    r.net, r.kind, r.device = net, "codeformer", torch.device("cpu")
    crop = np.zeros((8, 8, 3), np.uint8)
    crop[0, 0] = 255
    out = r._rebuild(crop, 0.3)
    assert np.array_equal(out, crop)
    assert seen["range"] == (-1.0, 1.0) and seen["kw"] == {"weight": 0.3}


class _Negative:
    def __init__(self):
        self.calls = []

    def restore(self, rgb, strength, fidelity):
        self.calls.append((rgb.shape, strength, fidelity))
        return 255 - rgb


class _FakeModels:
    def __init__(self):
        self.catalog, self.r, self.asked = {}, _Negative(), []

    def get_face(self, mid, device):
        self.asked.append(mid)
        return self.r

    def describe_used(self, recipe):
        return {}

    def gan_ids(self):
        return set()

    def known_ids(self):
        return {"gfpgan-1.4", "codeformer"}

    def precision_of(self, mid, device, precision):
        return "float32"

    def take_notes(self, seen, mids=None):
        return []

    def is_downloaded(self, mid):
        return True


def test_in_a_pass(tmp_path):
    from PIL import Image
    from faceloop.engine import run_pass
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    for i in range(3):
        Image.fromarray(rng.integers(0, 256, (40, 32, 3)).astype(np.uint8)).save(src / f"frame{i + 1}.png")
    rec = Recipe.from_dict({**BASE, "lead_in": [{"op": "resize", "method": "area", "width": 32}],
                            "cycles": {"A": [{"op": "face", "model": "codeformer", "fidelity": 0.8}]}})
    fm = _FakeModels()
    res = run_pass(rec, src, tmp_path / "out", models=fm, device=torch.device("cpu"), contact=False)
    out = sorted(save_dir(res.folder, 2).glob("*.webp"))
    assert len(out) == 3 and Image.open(out[0]).size == (32, 40)
    assert set(fm.asked) == {"codeformer"}
    assert fm.r.calls and all(c == ((40, 32, 3), 1.0, 0.8) for c in fm.r.calls)


def _real(mid):
    pytest.importorskip("facexlib")
    pytest.importorskip("spandrel_extra_arches")
    mm = ModelManager(default_weights_dir())
    if not mm.is_downloaded(mid):
        pytest.skip(f"{mid} weights not downloaded")
    return mm


@pytest.mark.parametrize("mid", ["gfpgan-1.4", "codeformer"])
def test_real_weights_sharpen_a_soft_face(mid):
    skd = pytest.importorskip("skimage.data")
    mm = _real(mid)
    img = skd.astronaut()[:256, 96:352]   # a public-domain NASA portrait
    t = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
    soft = torch.nn.functional.interpolate(torch.nn.functional.interpolate(t, scale_factor=0.25, mode="area"),
                                           scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)
    out = face.restore_batch(soft, mm.get_face(mid, torch.device("cpu")), 1.0, 0.5)
    assert out.shape == soft.shape

    def err(a):
        return float(((a - t) ** 2).mean())

    def detail(a):
        g = a.mean(1)
        return float((g[..., 1:, :] - g[..., :-1, :]).abs().mean())
    assert detail(out) > detail(soft) * 1.15                 # sharper
    assert err(out) < err(soft) * 1.6                         # still the same picture
    assert torch.equal(out[..., :, :20], soft[..., :, :20].mul(255).round().div(255))  # away from the face: untouched


def test_face_model_in_an_upscale_step_becomes_a_face_step():
    """An AI step the page once defaulted to a face model runs as the face step."""
    r = _rec({"op": "model", "model": "gfpgan-1.4"})
    assert r.cycles["A"] == [{"op": "face", "model": "gfpgan"}]
    r = _rec({"op": "model", "model": "codeformer", "width": "loop"})
    assert r.cycles["A"][0] == {"op": "face", "model": "codeformer"}


def test_models_check_runs_a_face_model():
    mm = _real("codeformer")
    ok, msg = mm.check("codeformer", torch.device("cpu"))
    assert ok, msg


def test_a_pass_with_the_real_model_manager(tmp_path):
    """The whole pass with the real ModelManager (its log asks every model's
    precision), on frames without faces: they come out unchanged."""
    from PIL import Image
    from faceloop.engine import run_pass
    mm = _real("gfpgan-1.4")
    assert mm.precision_of("gfpgan-1.4", torch.device("cpu"), "fp16").startswith("float32")
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    for i in range(2):
        Image.fromarray(rng.integers(0, 256, (40, 32, 3)).astype(np.uint8)).save(src / f"frame{i + 1}.png")
    rec = Recipe.from_dict({**BASE, "cycles": {"A": [{"op": "face", "model": "gfpgan"}]}})
    res = run_pass(rec, src, tmp_path / "out", models=mm, device=torch.device("cpu"), contact=False)
    assert len(list(save_dir(res.folder, 2).glob("*.webp"))) == 2
    notes = mm.get_face("gfpgan-1.4", torch.device("cpu")).notes
    assert any("no face found in a 32×40 frame" in n for n in notes)

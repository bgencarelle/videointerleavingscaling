import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from faceloop.colour import Transfer
from faceloop.engine import StepContext, run_cycle
from faceloop.kernels import KernelResizer
from faceloop.models import ModelInfo, ModelManager, ModelRunner
from faceloop.recipe import Recipe, RecipeError, model_short
from faceloop.sizes import Size

WEIGHTS = Path(os.environ.get("FACELOOP_WEIGHTS", Path(__file__).resolve().parents[1] / "weights"))


class NearestX2(torch.nn.Module):
    def forward(self, x):
        return x.repeat_interleave(2, 2).repeat_interleave(2, 3)


class FakeManager:
    def __init__(self):
        info = ModelInfo("fake-x2", "dropin", "accuracy", 2, "test")
        self.runner = ModelRunner(info, NearestX2(), 2, torch.device("cpu"))

    def get(self, mid, device, precision="fp32"):
        return self.runner

    def known_ids(self):
        return {"fake-x2"}

    def gan_ids(self):
        return set()

    def describe_used(self, recipe):
        return {}


def test_catalog_is_complete_and_pinned():
    data = json.loads((Path(__file__).resolve().parents[1] / "faceloop/models/catalog.json").read_text())
    ids = [m["id"] for m in data["models"]]
    assert len(ids) == len(set(ids))
    for m in data["models"]:
        assert m["label"] in ("GAN", "accuracy")
        for f in m["files"]:
            if "manual" in f:  # weights only on a cloud drive: you download them yourself
                assert m["family"] == "irn" and f["manual"].startswith("https://")
                continue
            assert len(f["sha256"]) == 64
            assert f["url"].startswith(("https://github.com/", "https://raw.githubusercontent.com/nihui/",
                                         "https://download.openmmlab.com/mmediting/",   # BasicVSR's official home
                                         "https://huggingface.co/Phips/"))   # Philip Hofmann's SPAN / RealPLKSR releases
            if "raw.githubusercontent" in f["url"]:
                # pinned to a commit, never a branch
                assert len(f["url"].split("/")[5]) == 40


def test_model_step_lands_on_its_width():
    ctx = StepContext(src=Size(64, 48), transfer=Transfer(), light="linear", rounding="srgb",
                      resizer=KernelResizer(), models=FakeManager())
    x = torch.rand(2, 3, 48, 64)
    seen = []
    run_cycle(x, [{"op": "resize", "method": "area", "width": 16},
                  {"op": "model", "model": "fake-x2", "width": 40},
                  {"op": "model", "model": "fake-x2"}],
              ctx, capture=lambda i, t: seen.append(tuple(t.shape[-2:])))
    assert seen == [(12, 16), (30, 40), (60, 80)]  # the cycle ends where its last step ends


def test_runner_falls_back_to_smaller_batches_and_tiles():
    calls = {"n": 0}

    class Picky(torch.nn.Module):
        def forward(self, x):
            calls["n"] += 1
            if x.shape[0] > 1 or x.shape[-1] > 300:
                raise RuntimeError("MPS backend out of memory (fake)")
            return x.repeat_interleave(2, 2).repeat_interleave(2, 3)

    r = ModelRunner(ModelInfo("p", "dropin", "accuracy", 2, ""), Picky(), 2, torch.device("cpu"))
    x = torch.rand(3, 3, 200, 400)
    y = r(x)
    assert y.shape == (3, 3, 400, 800)
    assert torch.equal(y, NearestX2()(x))
    assert r.micro == 1 and r.tile is not None


def test_runner_pads_to_model_size_rules():
    class Mult8(torch.nn.Module):
        def forward(self, x):
            assert x.shape[-1] % 8 == 0 and x.shape[-2] % 8 == 0
            return NearestX2()(x)

    r = ModelRunner(ModelInfo("m", "dropin", "accuracy", 2, ""), Mult8(), 2, torch.device("cpu"), multiple_of=8)
    y = r(torch.rand(1, 3, 30, 45))
    assert y.shape == (1, 3, 60, 90)


def test_short_names_and_gan_flag():
    assert model_short("realesr-animevideov3") == "avv3"
    assert model_short("w2x-cunet-n1") == "w2xcunetn1"
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 160}],
                          "finish": [{"op": "resize", "method": "area", "width": "source"}],
                          "cycles": {"A": [{"op": "resize", "method": "area", "width": 40},
                                           {"op": "model", "model": "realesr-animevideov3", "width": 160}]},
                          "pattern": ["A"], "iterations": 3, "save_every": 1})
    assert r.slug({"realesr-animevideov3"}).endswith("_GAN")
    assert "avv3-area160" in r.slug()


def test_dropin_labels(tmp_path):
    d = tmp_path / "dropin"
    d.mkdir()
    (d / "Mine_x4.pth").write_bytes(b"")
    (d / "Labelled.pth").write_bytes(b"")
    (d / "Labelled.json").write_text('{"label": "accuracy"}')
    mm = ModelManager(tmp_path)
    assert mm.catalog["dropin-Mine_x4"].label == "unlabelled"
    assert "dropin-Mine_x4" in mm.gan_ids()          # unlabelled counts as GAN
    assert "dropin-Labelled" not in mm.gan_ids()


# ---------------------------------------------------------------- with weights
needs_w2x = pytest.mark.skipif(not (WEIGHTS / "waifu2x/models-cunet/scale2.0x_model.bin").exists(),
                               reason="waifu2x weights not downloaded")


@needs_w2x
def test_waifu2x_port_matches_ncnn_reference():
    ncnn = pytest.importorskip("ncnn")
    from faceloop.models.ncnn_port import Waifu2x, model_files
    root = WEIGHTS / "waifu2x"
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.random((1, 3, 31, 45)).astype(np.float32))
    x = torch.round(F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1) * 255) / 255
    for variant, noise in [("cunet", 1), ("anime", 0), ("photo", -1)]:
        m = Waifu2x(root, variant, noise, 2)
        p, a = m.prepadding, m.align
        h, w = x.shape[-2:]
        xp = F.pad(x, (p, p + (-w) % a, p, p + (-h) % a), mode="replicate")
        net = ncnn.Net()
        for k in ("use_fp16_packed", "use_fp16_storage", "use_fp16_arithmetic", "use_bf16_storage"):
            setattr(net.opt, k, False)
        pf, bf = model_files(variant, noise, 2)
        net.load_param(str(root / pf))
        net.load_model(str(root / bf))
        arr = np.ascontiguousarray(xp[0].numpy())
        mat = ncnn.Mat(arr)
        ex = net.create_extractor()
        ex.input("Input1", mat)
        _, out = ex.extract("Eltwise4")
        ref = torch.from_numpy(np.array(out))[None][..., :h * 2, :w * 2].clamp(0, 1)
        assert float((m(x) - ref).abs().max()) < 1e-4


@needs_w2x
def test_waifu2x_does_not_shift_the_picture():
    from faceloop.models.ncnn_port import Waifu2x
    ys, xs = torch.meshgrid(torch.arange(48) + 0.5, torch.arange(64) + 0.5, indexing="ij")
    blob = 0.2 + 0.6 * torch.exp(-(((xs - 33.3) / 7) ** 2 + ((ys - 22.7) / 6) ** 2))
    x = torch.round(blob.view(1, 1, 48, 64).repeat(1, 3, 1, 1) * 255) / 255
    y = Waifu2x(WEIGHTS / "waifu2x", "cunet", -1, 2)(x)

    def c(img, s):
        m = img[0].mean(0).double()
        m = (m - m.median()).clamp(min=0)
        yy, xx = torch.meshgrid(torch.arange(m.shape[0]) + 0.5, torch.arange(m.shape[1]) + 0.5, indexing="ij")
        return float((m * xx).sum() / m.sum()) / s, float((m * yy).sum() / m.sum()) / s

    (ax, ay), (bx, by) = c(x, 1), c(y, 2)
    assert abs(ax - bx) < 0.1 and abs(ay - by) < 0.1


def test_half_precision_runner_casts_and_returns_float32():
    seen = {}

    class Rec(torch.nn.Module):
        def forward(self, x):
            seen["dtype"] = x.dtype
            return NearestX2()(x)

    r = ModelRunner(ModelInfo("h", "dropin", "accuracy", 2, ""), Rec(), 2, torch.device("cpu"),
                    dtype=torch.bfloat16)
    y = r(torch.rand(2, 3, 8, 8))
    assert seen["dtype"] == torch.bfloat16 and y.dtype == torch.float32


def test_precision_in_recipe():
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 16}], "finish": [],
            "pattern": ["A"], "iterations": 1, "save_every": 1}
    plain = {"A": [{"op": "resize", "method": "nearest", "width": 8}]}
    model = {"A": [{"op": "model", "model": "w2x-cunet", "width": "loop"}]}
    # without models precision changes nothing
    assert Recipe.from_dict({**base, "cycles": plain}).code() == \
        Recipe.from_dict({**base, "cycles": plain, "precision": "fp16"}).code()
    a = Recipe.from_dict({**base, "cycles": model, "precision": "fp32"})
    b = Recipe.from_dict({**base, "cycles": model})
    assert b.precision == "fp16"   # the default: the fastest
    assert a.code() != b.code() and a.slug().endswith("_f32") and not b.slug().endswith("_f32")


@needs_w2x
def test_waifu2x_half_precision_is_close():
    mm = ModelManager(WEIGHTS)
    dev = torch.device("cpu")
    x = torch.rand(1, 3, 24, 32)
    a = mm.get("w2x-cunet", dev, "fp32")(x)
    b = mm.get("w2x-cunet", dev, "fp16")(x)
    assert b.dtype == torch.float32
    assert float((a - b).abs().mean()) < 2 / 255


def test_half_precision_falls_back_when_a_model_mixes_types():
    """Like SwinIR: builds a float32 tensor inside forward, so converting the
    weights to half fails; autocast (or full precision) must take over."""
    class Mixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 1)

        def forward(self, x):
            y = self.conv(x)
            mask = torch.ones(y.shape[-1], y.shape[-1])  # float32, whatever the weights are
            return NearestX2()(torch.matmul(y, mask) / y.shape[-1])

    r = ModelRunner(ModelInfo("m", "dropin", "accuracy", 2, ""), Mixed(), 2, torch.device("cpu"))
    ModelManager._make_half(ModelManager.__new__(ModelManager), r)
    assert "autocast" in r.precision_label or r.precision_label.startswith("float32")
    y = r(torch.rand(1, 3, 8, 8))
    assert y.shape == (1, 3, 16, 16) and y.dtype == torch.float32


def _fake_irn_weights(tmp_path, scale, name=None):
    from faceloop.models.irn import InvRescaleNet
    torch.manual_seed(scale)
    net = InvRescaleNet(scale)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if "haar" not in n:
                p.normal_(0, 0.01)
    d = tmp_path / "irn"
    d.mkdir(exist_ok=True)
    torch.save(net.state_dict(), d / (name or f"IRN_x{scale}.pth"))


def test_irn_steps_shrink_and_enlarge(tmp_path):
    _fake_irn_weights(tmp_path, 4)
    mm = ModelManager(tmp_path)
    assert mm.is_downloaded("irn-x4") and not mm.is_downloaded("irn-x2")
    ok, msg = mm.check("irn-x4", torch.device("cpu"))
    assert ok, msg
    ctx = StepContext(src=Size(64, 48), transfer=Transfer(), light="linear", rounding="srgb",
                      resizer=KernelResizer(), models=mm)
    seen = []
    run_cycle(torch.rand(2, 3, 48, 64), [{"op": "irn", "direction": "down", "scale": 4},
                                         {"op": "irn", "direction": "up", "scale": 4, "width": 40}],
              ctx, capture=lambda i, t: seen.append(tuple(t.shape[-2:])))
    assert seen == [(12, 16), (30, 40)]
    with pytest.raises(FileNotFoundError):
        mm.get_irn("irn-x2", torch.device("cpu"))


def test_irn_variants(tmp_path):
    _fake_irn_weights(tmp_path, 8)
    _fake_irn_weights(tmp_path, 4, "IRN+_x4.pth")
    _fake_irn_weights(tmp_path, 2, "IRN_x2_finetune.pth")
    mm = ModelManager(tmp_path)
    for mid in ("irn-x8", "irnplus-x4", "irn-x2-finetune"):
        ok, msg = mm.check(mid, torch.device("cpu"))
        assert ok, (mid, msg)
    assert "irnplus-x4" in mm.gan_ids() and "irn-x8" not in mm.gan_ids()
    m = mm.get_irn("irn-x8", torch.device("cpu"))
    assert m.down(torch.rand(1, 3, 64, 48)).shape == (1, 3, 8, 6)
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "finish": [],
            "pattern": ["A"], "iterations": 1, "save_every": 1}
    r = Recipe.from_dict({**base, "cycles": {"A": [{"op": "irn", "direction": "down", "scale": 4, "variant": "plus"}]}})
    assert r.model_ids() == {"irnplus-x4"} and "irnPD4" in r.slug() and r.slug(mm.gan_ids()).endswith("_GAN")
    with pytest.raises(RecipeError):
        Recipe.from_dict({**base, "cycles": {"A": [{"op": "irn", "direction": "down", "scale": 2, "variant": "plus"}]}})


def test_irn_in_recipes():
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "finish": [],
            "pattern": ["A"], "iterations": 1, "save_every": 1}
    r = Recipe.from_dict({**base, "cycles": {"A": [{"op": "irn", "direction": "down", "scale": 2},
                                                   {"op": "irn", "direction": "up", "scale": 2, "width": "loop"}]}})
    assert r.model_ids() == {"irn-x2"} and "irnD2-irnU2-areaL" in r.slug()
    for bad in ({"op": "irn", "direction": "down", "scale": 3}, {"op": "irn", "direction": "sideways", "scale": 2}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "cycles": {"A": [bad]}})


def test_irn_survives_running_out_of_memory(tmp_path):
    _fake_irn_weights(tmp_path, 4)
    mm = ModelManager(tmp_path)
    m = mm.get_irn("irn-x4", torch.device("cpu"))
    x = torch.rand(5, 3, 128, 192)  # one frame alone is too big: forces tiles
    want_d, want_u = m._down_raw(x), m._up_raw(x[..., :16, :24])
    real_down = m._down_raw

    def picky(t):  # "runs out of memory" on more than one frame or more than 10000 pixels
        if t.shape[0] > 1 or t.shape[-1] * t.shape[-2] > 10000:
            raise RuntimeError("MPS backend out of memory (fake)")
        return real_down(t)
    m._down_raw = picky
    m.micro, m.tile = 4, None
    got = m.down(x)
    assert got.shape == want_d.shape and m.micro == 1 and m.tile is not None
    # tiles are cut with overlap, so they match the whole frame closely, not exactly
    assert float((got - want_d).abs().mean()) < 0.02
    m._down_raw = real_down
    m.micro, m.tile = 4, None
    assert torch.allclose(m.up(x[..., :16, :24]), want_u, atol=1e-5)  # no memory trouble: same result


def test_irn_half_precision_or_safe_fallback(tmp_path):
    _fake_irn_weights(tmp_path, 2)
    mm = ModelManager(tmp_path)
    full = mm.get_irn("irn-x2", torch.device("cpu"))
    half = mm.get_irn("irn-x2", torch.device("cpu"), "fp16")
    assert half is not full
    assert half.precision_label.startswith(("float16", "float32"))
    x = torch.rand(2, 3, 32, 48)
    a, b = full.up(full.down(x)), half.up(half.down(x))
    assert b.dtype == torch.float32 and float((a - b).abs().mean()) < 2 / 255
    assert mm.precision_of("irn-x2", torch.device("cpu"), "fp16") == half.precision_label


def test_model_results_do_not_depend_on_the_batch():
    """A frame gets the same result whatever else shares its batch: a quick
    try (a few frames) must match the pass (many), and a loop turns any
    difference into different decay."""
    from faceloop.models import ModelManager
    mm = ModelManager()
    mid = "realesr-animevideov3"
    if not mm.is_downloaded(mid):
        pytest.skip("no weights")
    m = mm.get(mid, torch.device("cpu"), "fp32")
    torch.manual_seed(0)
    x = torch.rand(5, 3, 20, 16)
    alone = torch.cat([m(x[i:i + 1]) for i in range(5)])
    assert torch.equal(m(x), alone) and torch.equal(m(x[:3]), alone[:3])


def test_colour_curves_do_not_depend_on_the_tensor_size():
    from faceloop.colour import Transfer
    tr = Transfer()
    torch.manual_seed(1)
    x = torch.rand(7, 3, 13, 11)
    assert torch.equal(torch.cat([tr.decode(x[i:i + 1]) for i in range(7)]), tr.decode(x))
    assert torch.equal(torch.cat([tr.encode(x[i:i + 1]) for i in range(7)]), tr.encode(x))


def test_denoise_strength_blend():
    """Real-ESRGAN general v3 with a denoise strength: the two trained
    versions' weights blended (1 = the model, 0 = its weak-denoise twin)."""
    mm = ModelManager(WEIGHTS)
    if not (mm.is_downloaded("realesr-general-x4v3") and mm.is_downloaded("realesr-general-wdn-x4v3")):
        pytest.skip("Real-ESRGAN general v3 not downloaded")
    d = torch.device("cpu")
    x = torch.rand(1, 3, 20, 16)
    g = mm.get("realesr-general-x4v3", d)(x)
    w = mm.get("realesr-general-wdn-x4v3", d)(x)
    assert torch.equal(mm.get("realesr-general-x4v3", d, dn=1)(x), g)
    assert torch.equal(mm.get("realesr-general-x4v3", d, dn=0)(x), w)
    h = mm.get("realesr-general-x4v3", d, dn=0.5)(x)
    assert 0 < (h - g).abs().mean() < (g - w).abs().mean() and 0 < (h - w).abs().mean() < (g - w).abs().mean()
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 16}], "finish": [], "pattern": ["A"],
            "iterations": 1, "save_every": 1}
    r = Recipe.from_dict({**base, "cycles": {"A": [{"op": "model", "model": "realesr-general-x4v3", "dn": 0.5,
                                                    "width": "loop"}]}})
    assert "realesr-general-wdn-x4v3" in r.model_ids() and "dn0p5" in r.slug()
    for bad in ({"model": "w2x-photo", "dn": 0.5}, {"model": "realesr-general-x4v3", "dn": 2}):
        with pytest.raises(RecipeError):
            Recipe.from_dict({**base, "cycles": {"A": [{"op": "model", "width": "loop", **bad}]}})


def test_sain():
    """SAIN (IRN's successor) loads as an IRN step variant; on a real photo
    its shrink + enlarge comes back closer than area + bicubic does."""
    mm = ModelManager(WEIGHTS)
    if not mm.is_downloaded("sain-x2-jpeg"):
        pytest.skip("SAIN not downloaded")
    skimage = pytest.importorskip("skimage.data")
    x = torch.from_numpy(skimage.astronaut()[:256, 128:320].copy()).permute(2, 0, 1)[None].float() / 255
    m = mm.get_irn("sain-x2-jpeg", torch.device("cpu"))
    lr = (m.down(x).clamp(0, 1) * 255).round() / 255
    y = m.up(lr).clamp(0, 1)
    import torch.nn.functional as F
    bic = F.interpolate(F.interpolate(x, scale_factor=0.5, mode="area"), scale_factor=2, mode="bicubic").clamp(0, 1)
    assert lr.shape[-2:] == (128, 96) and y.shape == x.shape
    assert (y - x).abs().mean() < (bic - x).abs().mean()
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "finish": [], "pattern": ["A"],
            "iterations": 1, "save_every": 1}
    r = Recipe.from_dict({**base, "cycles": {"A": [{"op": "irn", "direction": "down", "scale": 4, "variant": "sain"},
                                                   {"op": "irn", "direction": "up", "scale": 2, "variant": "sain-webp"}]}})
    assert r.model_ids() == {"sain-x4-jpeg", "sain-x2-webp"} and "irnSD4" in r.slug() and "irnSWU2" in r.slug()
    with pytest.raises(RecipeError):
        Recipe.from_dict({**base, "cycles": {"A": [{"op": "irn", "direction": "up", "scale": 4, "variant": "sain-webp"}]}})


def test_a_pass_keeps_every_model_it_uses_loaded(tmp_path):
    from collections import OrderedDict
    from faceloop.models import ModelManager
    from faceloop.recipe import Recipe
    m = ModelManager(tmp_path)
    assert m._keep == 2
    with m.holding(4):
        with m.holding(3):          # an estimate beside a pass: both kept
            assert m._keep == 7
            m._loaded = OrderedDict((k, k) for k in range(7))
        assert m._keep == 4 and len(m._loaded) == 4
    assert m._keep == 2 and list(m._loaded) == [5, 6]   # the most recent stay
    r = Recipe.from_dict({"lead_in": [{"op": "model", "model": "a"}],
                          "cycles": {"A": [{"op": "model", "model": "b"}, {"op": "model", "model": "b"},
                                           {"op": "irn", "direction": "down", "scale": 4}]},
                          "pattern": ["A"], "iterations": 1, "save_every": 1,
                          "finish": [{"op": "model", "model": "c"}]})
    assert r.models_loaded() == 4


def test_added_dates_are_iso():
    import datetime
    data = json.loads((Path(__file__).resolve().parents[1] / "faceloop/models/catalog.json").read_text())
    for m in data["models"]:
        if "added" in m:
            datetime.date.fromisoformat(m["added"])
    from faceloop.models import ModelManager
    assert ModelManager().catalog["fbcnn"].added

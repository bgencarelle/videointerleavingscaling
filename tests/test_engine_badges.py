"""Each AI step in the GUI says where it will run (models/engines.py:
planned), read from the choices earlier runs remembered, without loading
anything."""
import json

import torch

from faceloop.models import ModelManager
from faceloop.models import engines


def _setup(tmp_path, monkeypatch):
    import faceloop.models.coreml as cm
    monkeypatch.setattr(cm, "unavailable_reason", lambda: None)
    mm = ModelManager(weights_dir=tmp_path)
    info = mm.catalog["w2x-photo"]
    w = tmp_path / info.files[0]["path"]
    w.parent.mkdir(parents=True, exist_ok=True)
    w.write_bytes(b"weights")
    tag = engines._weights_tag(w)
    mps = torch.device("mps")
    key = lambda size, dt: f"w2x-photo:{tag}|{size}|fp16|{dt}" + engines._versions(mps)   # noqa: E731
    (tmp_path / "coreml").mkdir()
    (tmp_path / "coreml" / "engines.json").write_text(json.dumps(
        {key("64x48", "torch.float16"): "coreml-ne", key("128x96", "torch.float16"): "torch"}))
    return mm, mps


def test_badges_say_neural_engine_gpu_or_not_yet(tmp_path, monkeypatch):
    mm, mps = _setup(tmp_path, monkeypatch)
    st = {"op": "model", "model": "w2x-photo"}
    assert engines.planned(mm, mps, "fp16", st, 64, 48)["where"] == "ne"
    assert engines.planned(mm, mps, "fp16", st, 128, 96)["where"] == "gpu"
    assert engines.planned(mm, mps, "fp16", st, 32, 24)["where"] == "first"
    full = engines.planned(mm, mps, "fp32", st, 64, 48)
    assert full["where"] == "full" and "no Neural Engine" in full["why"]
    assert engines.planned(mm, mps, "fp16", st, 2048, 2048)["where"] == "gpu"          # too big for it
    assert engines.planned(mm, torch.device("cpu"), "fp16", st, 64, 48)["where"] == "cpu"
    assert engines.planned(mm, mps, "fp16", {"op": "resize", "method": "area", "width": 8}, 64, 48) is None


def test_plan_sizes_carries_the_badge(tmp_path, monkeypatch):
    from faceloop.engine import plan_sizes
    from faceloop.recipe import Recipe
    from faceloop.sizes import Size
    mm, mps = _setup(tmp_path, monkeypatch)
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 64}],
                          "cycles": {"A": [{"op": "model", "model": "w2x-photo"},
                                           {"op": "resize", "method": "area", "width": "loop"}]},
                          "pattern": ["A"], "iterations": 2, "save_every": 2, "finish": []})
    from faceloop.engine import placement
    p = plan_sizes(r, Size(128, 96), mm, lambda st, w, h: placement(mm, mps, r.precision, st, w, h))
    rows = p["cycles"]["A"]
    assert rows[0]["engine"]["where"] == "ne" and rows[1]["engine"]["label"] == "GPU"


def test_every_step_says_cpu_or_gpu(tmp_path, monkeypatch):
    from faceloop.engine import placement
    mm, mps = _setup(tmp_path, monkeypatch)
    at = lambda st: placement(mm, mps, "fp16", st, 64, 48)   # noqa: E731
    assert at({"op": "model", "model": "w2x-photo"})["where"] == "ne"
    assert at({"op": "resize", "method": "lanczos", "width": 32})["label"] == "GPU"
    assert at({"op": "edi", "method": "dcci", "scale": 2})["label"] == "GPU"
    for st in ({"op": "edi", "method": "hqx", "scale": 2}, {"op": "edi", "method": "nnedi3", "scale": 2},
               {"op": "compress", "format": "cinepak"}, {"op": "enhance", "mode": "cas"}):
        assert at(st)["label"] == "CPU", st
    assert placement(mm, torch.device("cpu"), "fp16", {"op": "resize", "method": "area", "width": 8}, 64, 48)["label"] == "CPU"

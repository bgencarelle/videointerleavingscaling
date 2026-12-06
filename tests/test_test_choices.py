"""The speed tests choose the engine for each tool; passes follow that at any
size of the tool's kind without timing (one frame checked), a size an earlier
pass chose keeps its choice, and untested tools are timed as before."""
import json

import torch

from faceloop.models import engines


def _no_timing(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("timed, though a test chose")
    monkeypatch.setattr(engines, "_timed", boom)


def test_model_follows_the_tests_choice(tmp_path, monkeypatch):
    from test_engines import _runner
    _no_timing(monkeypatch)
    r, p, calls = _runner(tmp_path, True)
    engines.save_tool_choice(p.folder, "model|toy-x2|small", "ne", r.device, "test")
    x = torch.rand(2, 3, 8, 12)
    y = r(x)
    assert calls["build"] == 1 and torch.allclose(y, r._call_torch(x), atol=1e-6)
    assert any("the speed test's choice" in n for n in r.notes)
    r2, p2, calls2 = _runner(tmp_path / "b", True)
    engines.save_tool_choice(p2.folder, "model|toy-x2|small", "gpu", r2.device, "test")
    r2(x)
    assert calls2["build"] == 0 and p2.chosen[(8, 12)] is None


def test_an_earlier_pass_choice_for_the_size_comes_first(tmp_path, monkeypatch):
    from test_engines import _runner
    _no_timing(monkeypatch)
    r, p, calls = _runner(tmp_path, True)
    p._save(p._key(8, 12), "torch")
    engines.save_tool_choice(p.folder, "model|toy-x2|small", "ne", r.device, "test")
    r(torch.rand(1, 3, 8, 12))
    assert calls["build"] == 0


def test_a_choice_from_other_versions_doesnt_count(tmp_path):
    engines.save_tool_choice(tmp_path, "model|x|small", "ne", torch.device("cpu"), "test")
    data = json.loads((tmp_path / "choices.json").read_text())
    data["model|x|small"]["versions"] = "|cpu|torch 0.1"
    (tmp_path / "choices.json").write_text(json.dumps(data))
    assert engines.tool_choice(tmp_path, "model|x|small", torch.device("cpu")) is None


def test_step_classes():
    st = {"op": "resize", "method": "lanczos", "width": 54}
    assert engines.step_class(st, 162, 216, 54, 72) == "step|resize|lanczos|shrink"
    assert engines.step_class(st, 54, 72, 162, 216) == "step|resize|lanczos|grow"
    assert engines.step_class({"op": "video", "mode": "fields"}, 9, 9, 9, 9) == "step|video|fields|same"


def test_tool_follows_the_tests_choice(tmp_path, monkeypatch):
    import faceloop.models.coreml as cm
    import faceloop.nesteps as ns
    from faceloop.engine import apply_step
    from test_nesteps import _ctx, _fake_build, _frames

    def boom(*a, **k):
        raise AssertionError("timed, though a test chose")
    monkeypatch.setattr(ns, "_median_ms", boom)
    monkeypatch.setattr(cm, "build", _fake_build())
    st = {"op": "resize", "method": "bicubic", "width": 24}
    for choice, moved in (("ne", True), ("gpu", False)):
        folder = tmp_path / choice
        engines.save_tool_choice(folder, "step|resize|bicubic|shrink", choice, torch.device("cpu"), "test")
        ne = ns.StepEngines(folder, torch.device("cpu"))
        ctx = _ctx()
        ctx.ne = ne
        x = _frames()
        assert torch.equal(apply_step(x.clone(), st, ctx), apply_step(x.clone(), st, _ctx()))
        assert any("the speed test's choice" in n for n in ne.notes)
        assert (next(iter(ne.chosen.values())) is not None) == moved


def test_tiles_test_saves_a_verdict_per_size_class(tmp_path):
    from faceloop.speedtest import _save_tiles_choices
    rows = [{"model": "m", "size": "162x216", "gpu_ms": 10, "whole_ms": 3, "whole_diff": 0.2},
            {"model": "m", "size": "810x1080", "gpu_ms": 10, "whole_ms": 30, "whole_diff": 0.2},
            {"model": "m", "size": "405x540", "gpu_ms": 10, "whole_ms": 9, "whole_diff": 0.2},
            {"model": "m", "size": "1080x1440", "tile": engines.TILE, "gpu_ms": 100, "tiles_ms": 300, "tiles_diff": 0.2}]
    _save_tiles_choices("m", rows, tmp_path, torch.device("cpu"), lambda m: None)
    assert engines.tool_choice(tmp_path, "model|m|small", torch.device("cpu")) == "ne"     # two sizes of three
    assert engines.tool_choice(tmp_path, "model|m|big", torch.device("cpu")) == "gpu"

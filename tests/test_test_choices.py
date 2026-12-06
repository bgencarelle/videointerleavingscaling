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


def test_tiles_verdict_takes_a_way_that_wins_at_every_size(tmp_path):
    """rcugan-nose-x2: half-precision tiles fastest at one size, 8-bit tiles at
    the other, both beat the GPU at both: a Neural Engine way, not the GPU."""
    from faceloop.speedtest import _save_tiles_choices
    t = engines.TILE
    rows = [{"model": "m", "size": "1080x1440", "tile": t, "gpu_ms": 446.1, "tiles_ms": 247.5, "tiles_diff": 0.15,
             "tiles_w8a8_ms": 300.0, "tiles_w8a8_diff": 3.3},
            {"model": "m", "size": "1616x2160", "tile": t, "gpu_ms": 1338.7, "tiles_ms": 415.3, "tiles_diff": 0.15,
             "tiles_w8a8_ms": 204.9, "tiles_w8a8_diff": 3.6}]
    _save_tiles_choices("m", rows, tmp_path, torch.device("cpu"), lambda m: None)
    assert engines.tool_choice(tmp_path, "model|m|big", torch.device("cpu")) == "tiles-w8a8"


def test_eight_bit_ways_are_compared_and_the_fastest_close_one_chosen(tmp_path, monkeypatch):
    """speedtest --engines: PyTorch against the Neural Engine in half
    precision and in Core ML's two 8-bit ways; the fastest that is as fast or
    faster and within the accuracy wins; one too far off doesn't."""
    from test_engines import _runner
    r, p, _ = _runner(tmp_path, True)
    built = []

    def fake(hp, wp, say=None, limit=None, quant=None, calib=None):
        built.append((quant, calib is not None))
        off = {None: 0.0, "w8": 0.001, "w8a8": 0.5}[quant]     # 8-bit activations: far off here
        net = p.cpu_copy

        def run(x):
            xp, h, w = r._pad_req(x)
            with torch.no_grad():
                return (net(xp) + off)[..., :h * 2, :w * 2]
        return run
    p._coreml = fake
    times = iter([10.0, 6.0, 3.0, 1.0])                            # GPU, fp16, w8, w8a8
    monkeypatch.setattr(engines, "_timed", lambda fn, x, repeats=2: (fn(x), next(times)))
    x = torch.rand(2, 3, 8, 12)
    choice, rows = engines.compare_variants(p, x, r._call_torch, 8, 12)
    assert choice == "ne-w8"                                       # w8a8 is faster but too far off
    assert [w["way"] for w in rows] == ["gpu", "ne", "ne-w8", "ne-w8a8"]
    assert rows[3]["within"] is False
    assert built == [(None, False), ("w8", True), ("w8a8", True)]  # 8-bit ways get frames to calibrate on


def test_passes_follow_an_eight_bit_choice(tmp_path, monkeypatch):
    from test_engines import _runner
    _no_timing(monkeypatch)
    r, p, calls = _runner(tmp_path, True)
    got = []
    real = p._coreml

    def spy(hp, wp, say=None, limit=None, quant=None, calib=None):
        got.append(quant)
        return real(hp, wp)
    p._coreml = spy
    engines.save_tool_choice(p.folder, "model|toy-x2|small", "ne-w8a8", r.device, "test")
    r(torch.rand(2, 3, 8, 12))
    assert got == ["w8a8"] and any("8-bit" in n and "speed test" in n for n in r.notes)


def test_eight_bit_weights_convert():
    """Core ML's 8-bit weights on a real conversion (where coremltools is
    installed; activations need a Mac to calibrate)."""
    import pytest
    pytest.importorskip("coremltools")
    import tempfile
    from pathlib import Path

    from faceloop.models.coreml import convert
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 64, 3, padding=1), torch.nn.Conv2d(64, 64, 3, padding=1),
                              torch.nn.Conv2d(64, 3, 3, padding=1))   # one layer over 2048 weights
    d = Path(tempfile.mkdtemp())
    p = convert(net, (1, 3, 16, 16), d / "q.mlpackage", "fp16", quant="w8")
    assert p.exists()
    import coremltools as ct
    assert "constexpr" in str(ct.utils.load_spec(str(p)))         # the weights are stored in 8 bits


def test_eight_bit_only_when_clearly_faster(tmp_path, monkeypatch):
    """A few percent faster (the timing's noise) isn't worth pixels further
    off: half precision stays unless an 8-bit way beats it by more than RULE."""
    from test_engines import _runner
    r, p, _ = _runner(tmp_path, True)
    p._coreml = lambda hp, wp, **kw: (lambda x: r._call_torch(x))
    x = torch.rand(2, 3, 8, 12)
    for ms, want in (([91.2, 5.23, 5.09, 267.0], "ne"), ([51.0, 2.78, 3.01, 1.99], "ne-w8a8")):
        times = iter(ms)
        monkeypatch.setattr(engines, "_timed", lambda fn, x, repeats=2: (fn(x), next(times)))
        assert engines.compare_variants(p, x, r._call_torch, 8, 12)[0] == want

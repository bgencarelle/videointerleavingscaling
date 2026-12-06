import pytest
import torch

from faceloop import speedtest as S


def test_cases_cover_every_kind_and_time_runs():
    cs = S.cases()
    kinds = {c["kind"] for c in cs}
    assert {"resize", "xbr", "edi", "chroma", "video"} <= kinds
    # content-aware and DPID only shrink
    assert not any(c["step"].get("method") in ("dpid", "perceptual") and c["size"].width < S.LOOP.width
                   for c in cs)
    rep = S.run(["cpu"], frames=1, only={"chroma"}, say=lambda *_: None, budget=0.01)
    assert rep["results"] and all(r["ok"] and r["out"] == [S.LOOP.width, S.LOOP.height] for r in rep["results"])


def test_test_frames_are_whole_8bit():
    x = S.test_frames(2, S.Size(20, 10))
    assert x.shape == (2, 3, 10, 20) and torch.equal(torch.round(x * 255) / 255, x)


def test_compile_comparison_labels_fused_runs(monkeypatch):
    from faceloop import fuse
    seen = []
    monkeypatch.setattr(S, "time_case", lambda c, dev, frames, ctx, budget: (seen.append(fuse.ENABLED) or
                        {"ok": True, "ms_per_frame": 1.0, "mpx_per_s": 1.0, "out": [1, 1], "runs": 1, "warmup_s": 0}))
    rep = S.run(["cpu"], frames=1, only={"edi", "chroma", "xbr", "resize"}, say=lambda *_: None, compile_too=True)
    devs = {r["device"] for r in rep["results"]}
    assert devs == {"cpu", "cpu+fused"}
    fz = [r for r in rep["results"] if r["device"] == "cpu+fused"]
    assert {r["kind"] for r in fz} == {"edi", "xbr", "resize"}
    assert {r["step"].get("method") for r in fz if r["kind"] == "resize"} == {"dpid"}
    assert not any(r["step"].get("method") in ("mmpx", "scale2x", "hqx", "nnedi3", "dcci") for r in fz)
    assert True in seen and False in seen and fuse.ENABLED is None


def test_engines_compares_and_reports(monkeypatch):
    """speedtest --engines: each model timed against the other engine (here
    a stand-in for Core ML, which only runs on a Mac), notes reported."""
    import copy
    import torch
    from faceloop import speedtest
    from faceloop.models import ModelManager, engines
    from faceloop.models.basicvsr import ReconstructNet
    mm = ModelManager("weights")
    mids = [m for m in ("w2x-photo", "basicvsr-reds4") if mm.is_downloaded(m)]
    if not mids:
        pytest.skip("no models downloaded")
    monkeypatch.setattr(engines, "can_pick", lambda dev: True)
    monkeypatch.setattr(speedtest, "pick_device", lambda d: torch.device("cpu"))
    monkeypatch.setattr(speedtest, "LOOP", speedtest.Size(24, 32))

    def fake_model(self, hp, wp, **kw):
        net = copy.deepcopy(self.cpu_copy)
        r = self.runner
        return lambda x: net(r._pad_req(x)[0].float())[..., :x.shape[-2] * r.scale, :x.shape[-1] * r.scale]

    def fake_vsr(self, h, w):
        c = self.cpu_copy
        return {"b": c.backward_resblocks, "f": c.forward_resblocks, "r": ReconstructNet(c)}
    monkeypatch.setattr(engines.EnginePicker, "_coreml", fake_model)
    monkeypatch.setattr(engines.VSRPicker, "_coreml", fake_vsr)
    monkeypatch.setattr(engines.EnginePicker, "_save", lambda *a: None)
    monkeypatch.setattr(engines.VSRPicker, "_save", lambda *a: None)
    saved = []
    monkeypatch.setattr(engines, "save_tool_choice", lambda *a: saved.append(a[1:3]))   # not into weights/
    if "basicvsr-reds4" in mids:   # on the CPU the network stays in full precision and gets no picker
        net = mm.get_vsr("basicvsr-reds4", torch.device("cpu"), "fp16")
        engines.attach_vsr(net, "basicvsr-reds4", mm.weights_dir / "x.pth", mm.weights_dir / "coreml")
    lines = []
    rows = speedtest.engines(mm, mids, frames=2, say=lines.append)
    assert {r["model"] for r in rows} == set(mids)
    assert all(("Neural Engine" in r["note"] or "PyTorch" in r["note"]) and "24x32" in r["note"] for r in rows), rows
    assert engines.RETEST is False
    if "w2x-photo" in mids:
        assert [k for k, _ in saved] == ["model|w2x-photo|small"]   # the test's choice, for passes to follow
        assert any("8-bit" in m for m in lines)                     # Core ML's 8-bit ways timed too


def test_neural_lists_every_tool_and_captures_them_as_networks():
    """speedtest --neural: every tool that isn't AI, once; the PyTorch ones
    captured as a fixed network (torch.export) that gives the step's own
    pixels on another frame; the CPU tools listed as not PyTorch."""
    import torch

    from faceloop import fuse
    from faceloop.colour import Transfer
    from faceloop.engine import StepContext, apply_step
    from faceloop.kernels import KernelResizer
    from faceloop.speedtest import LOOP, NOT_PYTORCH, SRC, _StepNet, neural_cases, test_frames
    cs = neural_cases()
    kinds = {c["kind"] for c in cs}
    assert {"resize", "xbr", "edi", "chroma", "video", "enhance", "compress"} <= kinds
    assert not any(c["kind"] in ("model", "irn", "vsr") for c in cs)
    assert sum(1 for c in cs if c["step"]["op"] == "edi" and c["step"]["method"] == "hqx") == 1
    cpu = [c for c in cs if NOT_PYTORCH.get((c["step"]["op"], c["step"].get("method")))
           or NOT_PYTORCH.get((c["step"]["op"], None))]
    assert {c["step"]["op"] for c in cpu} == {"edi", "enhance", "compress"}
    was = fuse.ENABLED
    fuse.set_enabled(False)
    try:
        for st in ({"op": "resize", "method": "bicubic", "width": 54}, {"op": "video", "mode": "fields"}):
            ctx = StepContext(src=SRC, transfer=Transfer(), light="encoded", rounding="srgb", resizer=KernelResizer(),
                              models=None, loop=LOOP, hold_method="off")
            x = test_frames(2, LOOP)
            with torch.no_grad():
                apply_step(x[:1].clone(), st, ctx)
                ep = torch.export.export(_StepNet(st, ctx), (x[:1].clone(),), strict=False)
                assert torch.equal(ep.module()(x[1:2].clone()), apply_step(x[1:2].clone(), st, ctx))
    finally:
        fuse.set_enabled(was)


def test_neural_verdict_is_the_pass_rule():
    from faceloop.speedtest import _verdict
    assert _verdict(0.1, 0.104, "GPU").startswith("Neural Engine as fast")   # within 5%: equal
    assert _verdict(4.0, 1.0, "GPU").startswith("Neural Engine as fast")
    assert _verdict(0.09, 0.1, "GPU") == "GPU faster: would stay"
    assert _verdict(1.0, 4.0, "CPU") == "CPU faster: would stay"
    assert _verdict(1.0, 0.5, "GPU", share=0.4, worst=25).startswith("values too far off")


def test_neural_includes_the_old_style_hold():
    """The old-style colour hold runs after every step: --neural times it
    too, captured with a step's output and input side by side."""
    import torch

    from faceloop import fuse
    from faceloop.colour import Transfer
    from faceloop.engine import StepContext
    from faceloop.kernels import KernelResizer
    from faceloop.speedtest import LOOP, SRC, _case_frames, _run_case, _StepNet, neural_cases
    assert any(c["step"]["op"] == "hold" for c in neural_cases())
    assert [c["kind"] for c in neural_cases({"hold"})] == ["hold"]
    st = {"op": "hold"}
    ctx = StepContext(src=SRC, transfer=Transfer(), light="encoded", rounding="srgb", resizer=KernelResizer(),
                      models=None, loop=LOOP, hold_method="off", cycle=1)
    x = _case_frames(2, LOOP, st)
    assert x.shape[1] == 6
    was = fuse.ENABLED
    fuse.set_enabled(False)
    try:
        with torch.no_grad():
            _run_case(x[:1].clone(), st, ctx)
            ep = torch.export.export(_StepNet(st, ctx), (x[:1].clone(),), strict=False)
            assert torch.equal(ep.module()(x[1:2].clone()), _run_case(x[1:2].clone(), st, ctx))
    finally:
        fuse.set_enabled(was)


def test_configure_runs_every_choosing_test(monkeypatch, tmp_path):
    """speedtest --configure: --engines for every model, --tiles for the image
    models over a megapixel (no whole frames), --neural; one report."""
    import json

    from faceloop import __main__ as m
    from faceloop import speedtest
    calls = []
    monkeypatch.setattr(speedtest, "engines", lambda mm, mids, **k: calls.append(("engines", len(mids))) or [])
    monkeypatch.setattr(speedtest, "tiles", lambda mm, mids, sizes, **k: calls.append(("tiles", k["whole"], [s.width for s in sizes])) or [])
    monkeypatch.setattr(speedtest, "neural", lambda only, **k: calls.append(("neural", only)) or [])
    out = tmp_path / "r.json"
    assert m.main(["speedtest", "--configure", "--out", str(out)]) == 0
    assert [c[0] for c in calls] == ["engines", "tiles", "neural"]
    assert calls[1][1:] == (False, [1080, 1616]) and calls[2][1] is None
    assert set(json.loads(out.read_text())) == {"engines", "tiles", "neural"}

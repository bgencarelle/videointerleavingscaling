"""Tools that aren't AI move to the Neural Engine where they're about as
fast (nesteps.py): captured as a network, timed, remembered."""
import json

import torch

from faceloop.colour import Transfer
from faceloop.engine import StepContext, apply_step
from faceloop.kernels import KernelResizer
from faceloop.models import engines
from faceloop.sizes import Size


def _ctx():
    return StepContext(src=Size(48, 64), transfer=Transfer(), light="encoded", rounding="srgb",
                       resizer=KernelResizer(), models=None, loop=Size(48, 64), hold_method="off")


def _frames(n=4, h=64, w=48):
    torch.manual_seed(0)
    return (torch.rand(n, 3, h, w) * 255).round() / 255


def _timings(monkeypatch, gpu_ms, ne_ms):
    """Timing by numbers given (the first timing is the GPU's, the next the
    Neural Engine's), so the test doesn't depend on this machine's speed."""
    import faceloop.nesteps as ns
    seq = iter([gpu_ms, ne_ms] * 4)
    monkeypatch.setattr(ns, "_median_ms", lambda fn, x, runs=3: (next(seq), fn(x)))


def _fake_build(off=0.0):
    """Stands in for Core ML: runs the captured network itself, with values
    pushed off if asked."""
    def build(ep, shape, path, precision, units, **kw):
        assert isinstance(ep, torch.export.ExportedProgram) and units == "ne"
        m = ep.module()

        def run(t):
            return torch.cat([m(f[None].float().cpu()) for f in t], 0) + off   # a frame at a time, as Core ML does
        return run
    return build


def test_moves_when_about_as_fast_and_remembers(tmp_path, monkeypatch):
    import faceloop.models.coreml as cm
    from faceloop.nesteps import StepEngines
    monkeypatch.setattr(cm, "build", _fake_build())
    _timings(monkeypatch, 1.0, 1.04)                                 # within 5%: as fast
    ne = StepEngines(tmp_path, torch.device("cpu"))
    ctx = _ctx()
    ctx.ne = ne
    st = {"op": "resize", "method": "bicubic", "width": 24}
    x = _frames()
    plain = apply_step(x.clone(), st, _ctx())
    y = apply_step(x.clone(), st, ctx)
    assert torch.equal(y, plain)                                     # the step's own maths, captured
    data = json.loads((tmp_path / "engines.json").read_text())
    assert list(data.values()) == ["coreml-ne"] and list(data)[0].startswith('step:{"method": "bicubic"')
    assert any("moves to the Neural Engine" in n for n in ne.notes)
    ne2 = StepEngines(tmp_path, torch.device("cpu"))                 # a later pass: no timing, just a check
    ctx2 = _ctx()
    ctx2.ne = ne2
    assert torch.equal(apply_step(x.clone(), st, ctx2), plain)
    assert any("earlier run" in n for n in ne2.notes)


def test_stays_when_slower_or_off(tmp_path, monkeypatch):
    import faceloop.models.coreml as cm
    from faceloop.nesteps import StepEngines
    st = {"op": "resize", "method": "area", "width": 24}
    for kw, ms, why in (({}, (1.0, 1.2), "stays on the GPU:"), ({"off": 3 / 255}, (1.0, 0.5), "levels apart")):
        monkeypatch.setattr(cm, "build", _fake_build(**kw))
        _timings(monkeypatch, *ms)
        ne = StepEngines(tmp_path / str(len(why)), torch.device("cpu"))
        ctx = _ctx()
        ctx.ne = ne
        x = _frames()
        assert torch.equal(apply_step(x.clone(), st, ctx), apply_step(x.clone(), st, _ctx()))
        assert any(why in n for n in ne.notes), ne.notes


def test_only_pytorch_tools_small_enough_move(tmp_path):
    from faceloop.nesteps import StepEngines, movable
    assert movable({"op": "resize", "method": "lanczos"}) and movable({"op": "edi", "method": "dcci"})
    assert not movable({"op": "edi", "method": "hqx"}) and not movable({"op": "compress", "format": "jpeg"})
    assert not movable({"op": "enhance", "mode": "cas"}) and not movable({"op": "model", "model": "w2x-photo"})
    ne = StepEngines(tmp_path, torch.device("cpu"))
    big = torch.zeros(1, 3, 1100, 1000)
    assert ne.pick(big, {"op": "resize", "method": "area", "width": 500}, _ctx()) is None   # over a megapixel


def test_ai_uses_the_neural_engine_when_about_as_fast():
    assert engines.RULE == 1.05 and "|rule 1.05" in engines._versions(torch.device("cpu"))

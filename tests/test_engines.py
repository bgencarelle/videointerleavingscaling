"""Engine picking for image models (Neural Engine vs PyTorch), with a
stand-in for Core ML so it runs anywhere."""
import json

import pytest
import torch

from faceloop.models import ModelInfo, ModelRunner
from faceloop.models import engines


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 12, 3, padding=1)

    def forward(self, x):
        return torch.nn.functional.pixel_shuffle(self.conv(x), 2).clamp(0, 1)


def _runner(tmp_path, fake_speed, fail=False, off=0.0):
    torch.manual_seed(0)
    info = ModelInfo("toy-x2", "spandrel", "accuracy", 2, "toy")
    r = ModelRunner(info, _Net().eval(), 2, torch.device("cpu"), multiple_of=4)
    tmp_path.mkdir(parents=True, exist_ok=True)
    weights = tmp_path / "toy.pth"
    if not weights.exists():           # the same weights file on a later run
        weights.write_bytes(b"w")
    p = engines.EnginePicker(r, "toy-x2", weights, tmp_path / "coreml")
    calls = {"build": 0}

    def fake_coreml(hp, wp, **kw):
        calls["build"] += 1
        if fail:
            raise RuntimeError("conversion failed (pretend)")
        net = p.cpu_copy

        def run(x):
            xp, h, w = r._pad_req(x)
            if fake_speed:
                pass
            with torch.no_grad():
                return (net(xp) + off)[..., :h * 2, :w * 2]
        return run
    p._coreml = fake_coreml
    r.picker = p
    return r, p, calls


@pytest.fixture
def fast(monkeypatch):
    """Make the stand-in look faster than PyTorch."""
    times = iter([10.0, 2.0] * 10)
    monkeypatch.setattr(engines, "_timed", lambda fn, x, repeats=2: (fn(x), next(times)))


def test_faster_engine_is_used_and_remembered(tmp_path, fast):
    r, p, calls = _runner(tmp_path, True)
    x = torch.rand(3, 3, 10, 14)
    y = r(x)
    assert y.shape == (3, 3, 20, 28)
    assert torch.allclose(y, r._call_torch(x), atol=1e-6)
    assert any("runs on the Neural Engine: 2.0 ms" in n for n in r.notes)
    saved = json.loads((tmp_path / "coreml" / "engines.json").read_text())
    assert list(saved.values()) == ["coreml-ne"]
    # a new process: builds only the winner and trusts it: PyTorch isn't run to compare
    r2, p2, calls2 = _runner(tmp_path, True)
    torch_runs = []
    real = r2._call_torch
    r2._call_torch = lambda u, *a, **k: (torch_runs.append(1), real(u, *a, **k))[1]
    r2(x)
    assert calls2["build"] == 1 and any("chosen on an earlier run" in n for n in r2.notes)
    assert not torch_runs


def test_slower_or_wrong_stays_on_pytorch(tmp_path, monkeypatch):
    times = iter([2.0, 10.0])
    monkeypatch.setattr(engines, "_timed", lambda fn, x, repeats=2: (fn(x), next(times)))
    r, p, _ = _runner(tmp_path, False)
    x = torch.rand(2, 3, 8, 8)
    r(x)
    assert p.chosen[(8, 8)] is None and any("stays on PyTorch" in n for n in r.notes)
    times2 = iter([10.0, 2.0])
    monkeypatch.setattr(engines, "_timed", lambda fn, x, repeats=2: (fn(x), next(times2)))
    r2, p2, _ = _runner(tmp_path / "b", True, off=0.5)      # fast but far off
    r2(x)
    assert p2.chosen[(8, 8)] is None and any("too far off" in n for n in r2.notes)


def test_conversion_failure_is_remembered(tmp_path, fast):
    r, p, calls = _runner(tmp_path, True, fail=True)
    x = torch.rand(2, 3, 8, 8)
    assert torch.equal(r(x), r._call_torch(x))
    assert any("couldn't run it" in n for n in r.notes)
    r2, p2, calls2 = _runner(tmp_path, True, fail=True)
    r2(x)
    assert calls2["build"] == 0          # not tried again


def test_failure_at_run_time_falls_back(tmp_path, fast):
    r, p, _ = _runner(tmp_path, True)
    x = torch.rand(2, 3, 8, 8)
    r(x)

    def broken(_):
        raise RuntimeError("boom")
    p.chosen[(8, 8)] = broken
    assert torch.equal(r(x), r._call_torch(x)) and p.chosen[(8, 8)] is None


def test_big_frames_go_in_tiles_when_as_fast(tmp_path, monkeypatch, fast):
    """Frames over MAX_PIXELS: the network converted once at one tile size,
    run tile by tile; the same picture as PyTorch on the whole frame, chosen
    by the same rule and remembered as "coreml-tiles"."""
    monkeypatch.setattr(engines, "MAX_PIXELS", 50)
    monkeypatch.setattr(engines, "TILE", 8)
    monkeypatch.setattr(engines, "TILE_OVERLAP", 2)
    r, p, calls = _runner(tmp_path, True)
    x = torch.rand(2, 3, 20, 28)   # a multiple of the network's 4: whole frames need no padding to compare with
    y = r(x)
    assert calls["build"] == 1 and torch.allclose(y, r._call_torch(x), atol=1e-6)
    assert any("in 8px tiles: 2.0 ms" in n for n in r.notes)
    saved = json.loads((tmp_path / "coreml" / "engines.json").read_text())
    assert list(saved.values()) == ["coreml-tiles"]
    r2, p2, calls2 = _runner(tmp_path, True)                 # a later run: checks one frame
    r2(x)
    assert calls2["build"] == 1 and any("tiles (chosen on an earlier run" in n for n in r2.notes)


def test_big_frames_stay_when_tiles_are_slower(tmp_path, monkeypatch):
    monkeypatch.setattr(engines, "MAX_PIXELS", 50)
    monkeypatch.setattr(engines, "TILE", 8)
    times = iter([2.0, 10.0])
    monkeypatch.setattr(engines, "_timed", lambda fn, x, repeats=2: (fn(x), next(times)))
    r, p, _ = _runner(tmp_path, False)
    r(torch.rand(1, 3, 20, 26))
    assert p.chosen[(20, 26)] is None and any("stays on PyTorch" in n for n in r.notes)


def test_only_on_a_mac_with_core_ml():
    assert not engines.can_pick(torch.device("cpu"))


def test_choices_written_at_once_all_land(tmp_path):
    # a pass and an estimate beside it both write engines.json; none may be lost
    import threading
    p = tmp_path / "coreml" / "engines.json"
    ts = [threading.Thread(target=lambda i=i: [engines.update_json(p, lambda d, k=f"{i}-{j}": d.__setitem__(k, "torch"))
                                               for j in range(25)]) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(json.loads(p.read_text())) == 200
    assert not [f for f in p.parent.iterdir() if f.suffix == ".tmp"]


def test_a_new_size_runs_on_pytorch_while_it_is_prepared(tmp_path, fast, monkeypatch):
    """The first run at a size doesn't wait for the Neural Engine
    (coreml.in_background); the next run chooses; a run doesn't switch
    part way through. A crash there before: PyTorch, not remembered."""
    from faceloop import activity
    from faceloop.engine import Progress
    from faceloop.models import coreml
    monkeypatch.setattr(engines, "BACKGROUND", True)
    state = {"now": "busy"}
    monkeypatch.setattr(coreml, "in_background", lambda path, args: (args(), state["now"])[1])
    r, p, calls = _runner(tmp_path, True)
    x = torch.rand(3, 3, 10, 14)
    activity.watch(Progress())
    try:
        r(x)
        assert calls["build"] == 0 and any("prepared for the Neural Engine in the background" in n for n in r.notes)
        state["now"] = "ready"
        r(x)
        assert calls["build"] == 0                                   # the same run stays on PyTorch
        activity.watch(Progress())
        r(x)
        assert calls["build"] == 1 and any("runs on the Neural Engine" in n for n in r.notes)

        r2, p2, calls2 = _runner(tmp_path / "other", True)

        def crashed(path, args):
            raise coreml.CrashedBefore("faceloop quit unexpectedly while preparing toy")
        monkeypatch.setattr(coreml, "in_background", crashed)
        r2(x)
        assert calls2["build"] == 0 and any("quit unexpectedly" in n for n in r2.notes)
        assert not (tmp_path / "other" / "coreml" / "engines.json").exists()   # not a verdict
    finally:
        activity.watch(None)

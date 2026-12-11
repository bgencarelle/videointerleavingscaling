"""Crashes, memory and disk between runs: a faceloop that dies preparing a
network for the Neural Engine doesn't die there again; a new size starts
on the GPU while the network is prepared; memory goes back to macOS when
nothing runs; an unclean exit is noticed; caches and log files stay bounded."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

import faceloop.models.coreml as cm
from faceloop import activity, kernels


# ------------------------------------------------------------------ one-line reasons, antiringing captured
def test_one_line_reason():
    e = RuntimeError("Could not extract u0.  (Size-like symbols: none)\n\nCaused by: x\n" + "y " * 200)
    line = activity.one_line(e)
    assert "\n" not in line and line.startswith("RuntimeError: Could not extract u0.") and line.endswith("…")
    assert activity.one_line(ValueError()) == "ValueError"


def test_antiring_ranges_are_plain_numbers():
    """The same indices as the float64 tensor sums they replace, and a
    resize with antiringing can be captured as a fixed network (it used to
    stop at int(tensor.max()) and dump the graph into the Log)."""
    for n_in, n_out in [(810, 90), (1080, 120), (90, 810), (13, 810), (7, 7), (1000, 999), (999, 1000), (3, 1), (1, 5)]:
        o = torch.arange(n_out, dtype=torch.float64)
        s = n_in / n_out
        if n_out < n_in:
            a, b = torch.floor(o * s), torch.ceil((o + 1) * s) - 1
        else:
            a = torch.floor((o + 0.5) * s - 0.5)
            b = a + 1
        a, b = a.clamp(0, n_in - 1).long(), b.clamp(0, n_in - 1).long()
        got_a, got_b = kernels._axis_ranges(n_in, n_out)
        assert torch.equal(got_a, a) and torch.equal(got_b, b)
        assert kernels._axis_plan(n_in, n_out)[2] == int((b - a).max()) + 1


def test_resize_with_antiring_is_captured(tmp_path, monkeypatch, capfd):
    from faceloop.colour import Transfer
    from faceloop.engine import StepContext
    from faceloop.kernels import KernelResizer
    from faceloop.nesteps import StepEngines
    from faceloop.sizes import Size
    ctx = StepContext(src=Size(81, 108), transfer=Transfer(), light="encoded", rounding="srgb",
                      resizer=KernelResizer(), models=None, loop=Size(81, 108), hold_method="off")
    ne = StepEngines(tmp_path, torch.device("cpu"))
    ep, shape = ne._capture(torch.rand(2, 3, 108, 81), {"op": "resize", "method": "fit_lanczos", "width": 9,
                                                         "antiring": 1.0}, ctx)
    assert isinstance(ep, torch.export.ExportedProgram) and shape == (1, 3, 108, 81)
    assert "def forward" not in capfd.readouterr().err


def test_a_failed_capture_writes_nothing_to_the_terminal(tmp_path, capfd):
    from faceloop.nesteps import _quiet_torch

    class Bad(torch.nn.Module):
        def forward(self, x):
            return x[: int(x.sum() > 0) + 1]
    with pytest.raises(Exception), _quiet_torch():
        torch.export.export(Bad(), (torch.rand(3, 2),), strict=False)
    err = capfd.readouterr().err
    assert "def forward" not in err and not isinstance(sys.stderr, type(None))
    print("still here", file=sys.stderr)
    assert "still here" in capfd.readouterr().err


# ------------------------------------------------------------------ a crash while preparing
class _Runner:
    calls = 0

    def __init__(self, *a):
        pass

    def __call__(self, x):
        _Runner.calls += 1
        return x


def _quick(monkeypatch):
    """build() without Core ML: preparing and converting succeed at once."""
    monkeypatch.setattr(cm, "_prepare", lambda *a: True)
    monkeypatch.setattr(cm, "convert", lambda module, shape, path, *a: path)
    monkeypatch.setattr(cm, "CoreMLRunner", _Runner)


def test_build_loads_once_under_a_marker(tmp_path, monkeypatch):
    _quick(monkeypatch)
    pkg = tmp_path / "net-0123abcd-64x48-fp16-v3.mlpackage"
    _Runner.calls = 0
    cm.build(torch.nn.Identity(), (1, 3, 48, 64), pkg, "fp16", "ne")
    assert _Runner.calls == 1                                       # run once here, under the marker
    assert Path(str(pkg) + ".loaded").exists() and not Path(str(pkg) + ".preparing").exists()
    cm.build(torch.nn.Identity(), (1, 3, 48, 64), pkg, "fp16", "ne")
    assert _Runner.calls == 1                                       # loaded here before: nothing to guard


def test_a_crash_there_keeps_it_on_the_gpu(tmp_path, monkeypatch):
    pkg = tmp_path / "rcugan-pro-x2-0123abcd-812x1083-fp16-v3.mlpackage"
    code = (f"import os, sys; sys.path.insert(0, {str(Path(__file__).parents[1])!r})\n"
            "from pathlib import Path\nimport faceloop.models.coreml as cm\n"
            f"p = Path({str(pkg)!r})\ncm._guard(p, cm._what(p))\nos._exit(9)\n")       # dies with the marker down
    subprocess.run([sys.executable, "-c", code], check=False)
    assert Path(str(pkg) + ".preparing").exists()
    found = cm.crashed_before(tmp_path)
    assert [c["what"] for c in found] == ["rcugan-pro-x2 at 812x1083"] and found[0]["started"]
    _quick(monkeypatch)
    with pytest.raises(cm.CrashedBefore, match="quit unexpectedly while preparing rcugan-pro-x2 at 812x1083"):
        cm.build(torch.nn.Identity(), (1, 3, 1083, 812), pkg, "fp16", "ne")
    nets = cm.networks(tmp_path)
    assert len(nets) == 1 and nets[0]["crashed"]
    cm.try_again(pkg)
    cm.build(torch.nn.Identity(), (1, 3, 1083, 812), pkg, "fp16", "ne")   # tried again
    assert Path(str(pkg) + ".loaded").exists()


def test_a_failure_python_sees_is_not_a_crash(tmp_path, monkeypatch):
    def fail(*a):
        raise RuntimeError("preparing failed: no")
    monkeypatch.setattr(cm, "_prepare", fail)
    pkg = tmp_path / "net.mlpackage"
    with pytest.raises(RuntimeError, match="no"):
        cm.build(torch.nn.Identity(), (1, 3, 8, 8), pkg, "fp16", "ne")
    assert not list(tmp_path.glob("*.preparing")) and not list(tmp_path.glob("*.crashed"))


def test_not_converted_unwatched(tmp_path, monkeypatch):
    """A network that can't be handed to the preparing process stays on the
    GPU; it isn't converted in faceloop itself, where a crash takes it down."""
    monkeypatch.setattr(cm, "convert", lambda *a: pytest.fail("converted in this process"))

    class Unpicklable(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.f = lambda x: x

        def forward(self, x):
            return self.f(x)
    with pytest.raises(RuntimeError, match="separate process"):
        cm.build(Unpicklable(), (1, 3, 8, 8), tmp_path / "net.mlpackage", "fp16", "ne")


def test_clean_exit_leaves_no_marker(tmp_path):
    m = cm._guard(tmp_path / "a.mlpackage", "a")
    assert m.exists()
    cm.shutdown()
    assert not m.exists() and cm.crashed_before(tmp_path) == []


# ------------------------------------------------------------------ the GPU while it's prepared
def test_prepared_in_the_background(tmp_path, monkeypatch):
    pkg = tmp_path / "net.mlpackage"

    def slow(module, shape, path, *a):
        time.sleep(0.5)
        Path(str(path) + ".prepared").write_text("ok")
        return True
    monkeypatch.setattr(cm, "_prepare", slow)
    args = lambda: {"module": torch.nn.Identity(), "shape": (1, 3, 8, 8)}   # noqa: E731
    assert cm.in_background(pkg, args) == "busy"
    assert cm.busy() == ["net.mlpackage"] and Path(str(pkg) + ".preparing").exists()
    t = time.time()
    while cm.in_background(pkg, args) == "busy":
        assert time.time() - t < 10
        time.sleep(0.05)
    assert cm.prepared(pkg) and not Path(str(pkg) + ".preparing").exists()
    assert cm.in_background(pkg, args) == "ready"

    def fail(*a):
        raise RuntimeError("Core ML said no")
    monkeypatch.setattr(cm, "_prepare", fail)
    other = tmp_path / "other.mlpackage"
    cm.in_background(other, args)
    t = time.time()
    with pytest.raises(RuntimeError, match="said no"):
        while cm.in_background(other, args) == "busy":
            assert time.time() - t < 10
            time.sleep(0.05)


def test_a_step_stays_on_the_gpu_for_the_run_that_meets_it(tmp_path, monkeypatch):
    """The first run at a size doesn't wait for the Neural Engine; the next
    run chooses. A run never switches part way through."""
    import faceloop.nesteps as ns
    from tests.test_nesteps import _ctx, _fake_build, _frames, _timings
    from faceloop.engine import apply_step
    monkeypatch.setattr(ns, "BACKGROUND", True)
    monkeypatch.setattr(cm, "build", _fake_build())
    _timings(monkeypatch, 1.0, 0.5)
    state = {"now": "busy"}
    monkeypatch.setattr(cm, "in_background", lambda path, args: (args(), state["now"])[1])
    ne = ns.StepEngines(tmp_path, torch.device("cpu"))
    ctx = _ctx()
    ctx.ne = ne
    st = {"op": "resize", "method": "bicubic", "width": 24}
    from faceloop.engine import Progress
    run1, run2 = Progress(), Progress()
    activity.watch(run1)
    try:
        x = _frames()
        apply_step(x.clone(), st, ctx)
        assert any("in the background" in n for n in ne.notes)
        state["now"] = "ready"
        apply_step(x.clone(), st, ctx)                               # the same run: still the GPU
        assert not (tmp_path / "engines.json").exists()
        activity.watch(run2)                                         # the next run chooses
        apply_step(x.clone(), st, ctx)
        assert list(json.loads((tmp_path / "engines.json").read_text()).values()) == ["coreml-ne"]
    finally:
        activity.watch(None)


# ------------------------------------------------------------------ memory
def test_frames_per_call_shrink_with_frame_size(monkeypatch):
    from faceloop import throttle
    from faceloop.models import ModelRunner
    monkeypatch.setattr(throttle, "gpu_budget_bytes", lambda: 12 * 1024 ** 3)
    r = ModelRunner.__new__(ModelRunner)
    r.micro, r.scale, r.dtype, r.autocast = 16, 2, torch.float16, None
    assert r._frames_per_call(torch.zeros(1, 3, 120, 90)) == 16
    big = r._frames_per_call(torch.zeros(1, 3, 1083, 812))
    assert 1 <= big <= 4
    assert r._frames_per_call(torch.zeros(5, 3, 1083, 812)) == big   # the frame size decides, not the batch


def test_batches_sized_on_the_gpu_cap(monkeypatch):
    from faceloop import throttle
    from faceloop.engine import batch_sizes
    from faceloop.recipe import Recipe
    from faceloop.sizes import Size
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 162}],
                          "cycles": {"A": [{"op": "resize", "method": "bicubic", "width": "loop"}]},
                          "pattern": ["A"], "iterations": 1, "save_every": 1,
                          "finish": [{"op": "resize", "method": "bicubic", "width": "source"}]})
    monkeypatch.setattr(throttle, "gpu_budget_bytes", lambda: 12 * 1024 ** 3)
    small = batch_sizes(Size(812, 1083), r)
    assert small == batch_sizes(Size(812, 1083), r, ram=12 * 1024 ** 3)
    assert small[0] <= batch_sizes(Size(812, 1083), r, ram=16 * 1024 ** 3)[0]


def test_room_for_preparing_lowers_and_restores_the_cap(monkeypatch):
    from faceloop import throttle
    seen = []
    monkeypatch.setattr(throttle, "_set_fraction", seen.append)
    monkeypatch.setattr(throttle, "_CAP", {"frac": 1.2, "rec": 10 * 1024 ** 3, "allowed": 12 * 1024 ** 3})
    with throttle.room_for_preparing():
        with throttle.room_for_preparing():
            assert throttle.preparing()
    assert not throttle.preparing()
    assert seen == [pytest.approx(0.9), 1.2]                  # 3 GB less while preparing; once each way


def test_weights_cache_is_small_and_forgotten():
    assert kernels.weights_1d.cache_info().maxsize <= 64
    kernels.weights_1d(40, 30, "lanczos")
    kernels.forget()
    assert kernels.weights_1d.cache_info().currsize == 0


@pytest.fixture
def app(tmp_path):
    from faceloop.gui import App
    return App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")


def test_memory_handed_back_when_idle(app, monkeypatch):
    app.models._loaded["x"] = object()
    app.models._loaded["y"] = object()
    app.tries["t"] = {"status": "running"}
    assert not app.release_memory_when_idle()                  # a quick try running
    assert len(app.models._loaded) == 2
    app.tries["t"]["status"] = "done"
    app.ran()
    gen = app._run_gen
    app.ran()                                                  # ran again since: the older timer does nothing
    assert not app.release_memory_when_idle(gen)
    assert app.release_memory_when_idle(app._run_gen)
    assert not app.models._loaded and "2 models unloaded" in app.logbook.text()


def test_models_held_by_a_pass_stay(app):
    app.models._loaded["x"] = object()
    with app.models.holding(1):
        assert app.models.unload_all() == 0
    assert app.models.unload_all() == 1


# ------------------------------------------------------------------ how the last run ended
def test_unclean_exit_is_noticed(app, tmp_path):
    from faceloop import gui
    reports = tmp_path / "reports"
    reports.mkdir()
    gui.mark_running(app.state_dir, "16e2d04abc")
    pid = json.loads((app.state_dir / gui.RUNNING).read_text())["pid"]
    app.logbook.add("finish: rcugan-pro-x2 x2 -> 1624x2166", "try")
    (reports / "JetsamEvent-2026-12-11-002905.ips").write_text(f'{{"processes": [{{"pid" : {pid}, "name": "Python"}}]}}')
    (reports / "Other-2026-12-11.ips").write_text("x")
    w = tmp_path / "weights"
    pkg = w / "coreml" / "rcugan-pro-x2-0123abcd-812x1083-fp16-v3.mlpackage"
    cm._guard(pkg, cm._what(pkg))
    data = json.loads(next((w / "coreml").glob("*.preparing")).read_text())
    data["pid"] = 999_999_999                                   # a process that's gone
    next((w / "coreml").glob("*.preparing")).write_text(json.dumps(data))
    note = gui.last_exit(app.state_dir, app.logbook, w, dirs=(reports,))
    assert note.startswith("faceloop didn't quit cleanly last time (started ") and "code 16e2d04" in note
    assert "finish: rcugan-pro-x2 x2 -> 1624x2166" in note
    assert "preparing rcugan-pro-x2 at 812x1083 for the Neural Engine" in note
    assert "JetsamEvent-2026-12-11-002905.ips" in note and "faceloop's is among them" in note
    assert "Other-" not in note
    cm.shutdown()
    app.clean_exit()
    assert gui.last_exit(app.state_dir, app.logbook, w, dirs=(reports,)) is None


def test_terminal_file_trimmed_in_place(tmp_path):
    from faceloop.gui import trim_terminal_log
    p = tmp_path / "gui-terminal.txt"
    writer = open(p, "a")                                       # as launchd / nohup hold it
    writer.write("".join(f"line {i}\n" for i in range(20000)))
    writer.flush()
    assert trim_terminal_log(p, most=50_000, keep=10_000)
    writer.write("after\n")
    writer.flush()
    writer.close()
    text = p.read_text()
    assert len(text) < 11_000 and text.startswith("--- cut") and text.endswith("line 19999\nafter\n")
    assert not trim_terminal_log(p, most=50_000, keep=10_000)


def test_unused_networks_cleared(app, tmp_path):
    app.models.weights_dir = tmp_path / "weights"             # never the real converted networks
    w = app.models.weights_dir / "coreml"
    w.mkdir(parents=True, exist_ok=True)
    old, new = w / "old-0123abcd-64x48-fp16-v3.mlpackage", w / "new-0123abcd-64x48-fp16-v3.mlpackage"
    for p in (old, new):
        p.mkdir(exist_ok=True)
        (p / "weights.bin").write_bytes(b"x" * 1000)
        Path(str(p) + ".used").touch()
    t = time.time() - 40 * 86400
    os.utime(str(old) + ".used", (t, t))
    info = app.api_model_engines({})
    assert info["networks"] == 2 and info["unused"] == 1 and info["unused_bytes"] == 1000
    r = app.api_model_engines_clear_unused({})
    assert r == {"removed": 1, "bytes": 1000} and not old.exists() and new.exists()
    assert not Path(str(old) + ".used").exists()

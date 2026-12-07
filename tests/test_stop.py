"""Stop reaches into a Core ML preparation (minutes, in a helper process)
and isn't taken for a failure by the fallbacks around it."""
import threading
import time

import pytest
import torch

from faceloop import stop
from faceloop.engine import Controls, StopRequested
from faceloop.models import coreml


class _Hung:
    """A preparation that never finishes, as a spawned process would look."""
    killed = False

    def __init__(self, *a, **k):
        self.exitcode = None

    def start(self):
        pass

    def join(self, t=None):
        time.sleep(min(t or 0, 0.05))

    def kill(self):
        _Hung.killed = True
        self.exitcode = -9


class _Ctx:
    Process = _Hung


def test_stop_ends_a_core_ml_preparation_at_once(tmp_path, monkeypatch):
    import multiprocessing
    monkeypatch.setattr(multiprocessing, "get_context", lambda *_: _Ctx())
    ctl = Controls()
    stop.watch(ctl)
    try:
        threading.Timer(0.3, ctl.stop).start()
        t0 = time.time()
        with pytest.raises(StopRequested):
            coreml.build(torch.nn.Conv2d(3, 3, 1), (1, 3, 8, 8), tmp_path / "m.mlpackage", "fp16", "ne",
                         limit=600, say=lambda *_: None)
        assert time.time() - t0 < 5 and _Hung.killed
    finally:
        stop.watch(None)


def test_a_stop_gets_past_the_fallbacks():
    """`except Exception` (a model staying on the GPU, remembered) doesn't catch it."""
    caught = None
    try:
        try:
            raise StopRequested()
        except Exception as e:  # noqa: BLE001
            caught = e
    except StopRequested:
        pass
    assert caught is None


def test_no_stop_no_effect():
    stop.watch(None)
    stop.check()
    ctl = Controls()
    stop.watch(ctl)
    try:
        stop.check()
    finally:
        stop.watch(None)


def test_a_long_preparation_says_what_it_is(tmp_path, monkeypatch):
    """While Core ML prepares a model, the pass's progress says so (the
    quick try and the queue show it with how long it's taken)."""
    import multiprocessing

    from faceloop import activity
    from faceloop.engine import Progress
    monkeypatch.setattr(multiprocessing, "get_context", lambda *_: _Ctx())
    ctl, prog, seen = Controls(), Progress(), []
    stop.watch(ctl)
    activity.watch(prog)
    try:
        threading.Timer(0.2, lambda: seen.append(prog.activity)).start()
        threading.Timer(0.4, ctl.stop).start()
        with pytest.raises(StopRequested):
            coreml.build(torch.nn.Conv2d(3, 3, 1), (1, 3, 216, 162), tmp_path / "w2x-cunet-n0-0123abcd-162x216-fp16-v3.mlpackage",
                         "fp16", "ne", limit=600, say=lambda *_: None)
    finally:
        stop.watch(None)
        activity.watch(None)
    assert seen == ["preparing w2x-cunet-n0 for the Neural Engine at 162x216 (once per size; can take minutes)"]
    assert prog.activity == ""                       # gone when it ends, however it ends

"""Update + restart from the page: git pull, check the new code starts,
stop a running pass at a resume point, requeue it, restart in place."""
import subprocess
import sys
import threading
import time

import pytest
import torch

from faceloop import gui
from faceloop.engine import Controls


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                   capture_output=True)


def _package(root, gui_src="X = 1\n"):
    (root / "faceloop").mkdir(exist_ok=True)
    for name, text in {"__init__.py": "", "gui.py": gui_src, "engine.py": "", "recipe.py": ""}.items():
        (root / "faceloop" / name).write_text(text)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A clone of a little repo with one new commit waiting upstream."""
    if subprocess.run(["git", "--version"], capture_output=True).returncode:
        pytest.skip("no git")
    origin, work, clone = tmp_path / "origin.git", tmp_path / "work", tmp_path / "clone"
    _git(tmp_path, "init", "-q", "--bare", str(origin))
    _git(tmp_path, "clone", "-q", str(origin), str(work))
    _package(work)
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", "first")
    _git(work, "push", "-q", "origin", "HEAD")
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    monkeypatch.setattr(gui, "REPO", clone)
    app = gui.App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    execs = []
    app.exec_new = lambda: execs.append(time.time())
    return app, work, clone, execs


def _push(work, gui_src, msg):
    _package(work, gui_src)
    _git(work, "commit", "-q", "-am", msg)
    _git(work, "push", "-q", "origin", "HEAD")


def _wait(app, states, timeout=60):
    t = time.time()
    while app.restart["state"] not in states:
        assert time.time() - t < timeout, app.restart
        time.sleep(0.05)


def test_pulls_then_restarts(setup):
    app, work, clone, execs = setup
    _push(work, "X = 2\n", "second")
    app.api_update({})
    _wait(app, ("restarting", "failed"))
    time.sleep(0.5)
    assert app.restart["state"] == "restarting" and execs
    assert (clone / "faceloop" / "gui.py").read_text() == "X = 2\n"
    assert "second" in app.logbook.text()
    with pytest.raises(ValueError, match="already"):
        app.api_update({})


def test_already_running_the_latest_restarts_nothing(setup):
    app, _work, _clone, execs = setup
    app.api_update({})
    _wait(app, ("done", "failed"))
    time.sleep(0.3)
    assert not execs and app.restart["same"] is True
    assert "nothing restarts" in app.restart["message"]
    assert app.queue.hold is False                     # nothing was stopped either
    app.api_update({"pull": False})                    # the page's "Restart anyway"
    _wait(app, ("restarting", "failed"))
    time.sleep(0.5)
    assert execs and app.restart["same"] is False


def test_up_to_date_but_changed_since_start_restarts(setup):
    """A patch applied in Terminal (git am) after faceloop started: nothing
    new to pull, but the running code isn't what's on disk."""
    app, _work, clone, execs = setup
    (clone / "faceloop" / "engine.py").write_text("Y = 1\n")
    _git(clone, "commit", "-q", "-am", "applied in Terminal")
    app.api_update({})
    _wait(app, ("restarting", "failed"))
    time.sleep(0.5)
    assert execs and "changed since faceloop started" in app.logbook.text()


def test_force_restarts_even_when_the_same(setup):
    app, _work, _clone, execs = setup
    app.api_update({"force": True})
    _wait(app, ("restarting", "failed"))
    time.sleep(0.5)
    assert execs


def test_broken_update_keeps_this_one_running(setup):
    app, work, _clone, execs = setup
    _push(work, "def (:\n", "broken")
    app.api_update({})
    _wait(app, ("failed",))
    assert not execs and "doesn't start" in app.restart["message"]
    assert app.queue.hold is False
    app.restart["state"] = "idle"


def test_pull_that_cant_fast_forward_restarts_nothing(setup):
    app, work, clone, execs = setup
    _push(work, "X = 3\n", "upstream")
    (clone / "faceloop" / "gui.py").write_text("X = 4\n")
    _git(clone, "commit", "-q", "-am", "local")
    app.api_update({})
    _wait(app, ("failed",))
    assert not execs and "git pull" in app.restart["message"]


def test_running_pass_stops_and_is_queued_again(setup):
    app, _work, _clone, execs = setup
    q = app.queue
    job = {"id": "j1", "status": "running", "message": "", "recipe": {"iterations": 1}, "source": "s", "out": "o",
           "created": "", "estimate": None, "folder": None, "started": None, "finished": None}
    ctl = Controls()
    with q.lock:
        q.jobs.append(job)
        q.current, q.controls = job, ctl

    def fake_pass():   # stands in for run_pass reaching its next checkpoint
        while not ctl.stop_requested:
            time.sleep(0.05)
        time.sleep(0.3)
        assert not execs                     # no restart before the pass has stopped
        with q.lock:
            job["status"] = "stopped"
            q.current = q.controls = None
    threading.Thread(target=fake_pass, daemon=True).start()
    app.api_update({"force": True})
    _wait(app, ("restarting", "failed"))
    time.sleep(0.5)
    assert execs and job["status"] == "queued" and "after the restart" in job["message"]
    assert q.hold and q._next() is None      # nothing else starts in the meantime
    assert any(j["id"] == "j1" and j["status"] == "queued" for j in q.store.read())


def test_exec_keeps_the_command_without_browser_or_new_key(monkeypatch):
    seen = {}
    monkeypatch.setattr(sys, "orig_argv", ["/v/bin/python", "-m", "faceloop", "gui", "--lan", "--new-key"])
    monkeypatch.setattr(gui.os, "execv", lambda exe, args: seen.update(exe=exe, args=args))
    gui._exec_self()
    assert seen["exe"] == sys.executable
    assert seen["args"] == ["/v/bin/python", "-m", "faceloop", "gui", "--lan", "--no-browser"]


def test_children_and_restarts_survive_a_closed_stdin():
    """Started with nohup over ssh, faceloop's stdin is the dead ssh terminal
    after logout; Pythons it starts must still start, and a restart in
    place must not inherit it."""
    code = ("import os, sys; os.close(0)\n"
            "from faceloop.gui import _run, _sane_std_fds\n"
            "r = _run([sys.executable, '-c', 'import sys; print(sys.stdin is not None)'], capture_output=True, text=True)\n"
            "print(r.returncode, r.stdout.strip())\n"
            "_sane_std_fds(); os.fstat(0); print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       cwd=str(gui.REPO))
    assert r.stdout.split() == ["0", "True", "ok"], r.stderr[-500:]

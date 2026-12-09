"""Check setup, speed tests, download sizes and group downloads (GUI)."""
import io
import time

import pytest
import torch

from faceloop import checks
from faceloop.gui import App


@pytest.fixture
def app(tmp_path):
    return App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")


def _until(fn, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_checks_rows():
    rows = checks.run_checks(torch.device("cpu"), None, with_models=False)
    names = [r["name"] for r in rows]
    assert names[0] == "native Python" and any(n.startswith("resizing on") for n in names)
    assert all(r["status"] in ("ok", "warn", "fail") for r in rows)


def test_gpu_problem_only_on_a_mac(monkeypatch):
    monkeypatch.setattr(checks.platform, "system", lambda: "Linux")
    assert checks.gpu_problem(torch.device("cpu")) is None
    monkeypatch.setattr(checks.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(checks.platform, "machine", lambda: "arm64")
    assert "CPU" in checks.gpu_problem(torch.device("cpu"))
    assert checks.gpu_problem(torch.device("mps")) is None


def test_check_setup_runs_and_warns(app, monkeypatch):
    def fake(device, models, say=None, with_models=True):
        rows = [{"name": "native Python", "status": "ok", "detail": "", "fix": ""},
                {"name": "WebP writer", "status": "fail", "detail": "missing", "fix": "brew install webp"}]
        for r in rows:
            say(r)
        return rows
    monkeypatch.setattr(checks, "run_checks", fake)
    app.api_check_start({})
    c = _until(lambda: (lambda c: c if c["state"] == "done" else None)(app.api_check_status(None)))
    assert [r["status"] for r in c["rows"]] == ["ok", "fail"]
    assert "WebP writer" in app.setup_warning()
    assert app.api_models(None)["setup_warning"]


def test_header_warns_when_a_mac_runs_on_the_cpu(app, monkeypatch):
    monkeypatch.setattr(checks.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(checks.platform, "machine", lambda: "arm64")
    assert "Mac GPU" in app.setup_warning()


def test_download_sizes_and_groups(app, monkeypatch):
    mids = [m for m in sorted(app.models.catalog) if not app.models.is_downloaded(m)
            and all("url" in f for f in app.models.catalog[m].files)][:3]
    urls = {f["url"] for m in mids for f in app.models.catalog[m].files}
    app.sizes.write({u: 5_000_000 for u in urls})
    rows = {r["id"]: r for r in app.api_models(None)["models"]}
    for m in mids:
        assert rows[m]["download_bytes"] == 5_000_000 * len(app.models.catalog[m].files)
    order = []

    def fake_download(mid, progress=None):
        order.append(mid)
        time.sleep(0.05)
    monkeypatch.setattr(app.models, "download", fake_download)
    got = app.api_model_download_many({"ids": mids})
    assert got["queued"] == mids
    _until(lambda: all(app.downloads[m]["status"] == "done" for m in mids))
    assert order == mids   # one after another, in order


def test_size_lookup_uses_head(app, monkeypatch):
    import urllib.request

    class Resp(io.BytesIO):
        headers = {"Content-Length": "123456"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    seen = []

    def fake_open(req, timeout=0):
        seen.append(req.get_method())
        return Resp()
    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    app._sizing = True
    app._look_up_sizes()
    known = app.sizes.read()
    assert known and set(known.values()) == {123456} and set(seen) == {"HEAD"}


def test_speed_tests_hold_the_queue(app, monkeypatch):
    import subprocess

    class P:
        def __init__(self, *a, **k):
            k["stdout"].write("part 1/3 ...\n")
            k["stdout"].flush()
            self.done = False

        def wait(self):
            while not self.done:
                time.sleep(0.02)
            return 0

        def terminate(self):
            self.done = True
    procs = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: procs.append(P(*a, **k)) or procs[-1])
    s = app.api_speedtest_start({})
    assert s["state"] == "running" and app.queue.hold
    assert "part 1/3" in app.api_speedtest_status(None)["lines"][0]
    with pytest.raises(ValueError):
        app.api_try_start({})
    procs[0].done = True
    _until(lambda: app.api_speedtest_status(None)["state"] == "done")
    assert not app.queue.hold

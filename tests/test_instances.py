"""Updates stop every other faceloop GUI. The stand-ins here are small
`python -m faceloop gui` processes from a fake package; the search is
limited to their pids, so a real faceloop on this machine is never touched."""
import socket
import subprocess
import sys
import textwrap
import time

import pytest

from faceloop import gui

POLITE = textwrap.dedent("""
    import os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers()
            self.wfile.write(b"{}"); self.wfile.flush(); os._exit(0)
    HTTPServer(("127.0.0.1", int(sys.argv[-1])), H).serve_forever()
""")
DEAF = "import time\nwhile True: time.sleep(1)"
STUBBORN = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nwhile True: time.sleep(1)"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake(tmp_path):
    """A folder holding a stand-in `faceloop` package: `python -m faceloop gui`
    run there looks, to ps, exactly like the real GUI."""
    def make(code):
        d = tmp_path / f"fake{len(list(tmp_path.iterdir()))}"
        (d / "faceloop").mkdir(parents=True)
        (d / "faceloop" / "__init__.py").write_text("")
        (d / "faceloop" / "__main__.py").write_text(code)
        return d
    return make


def _spawn(folder, port, cmd="gui"):
    return subprocess.Popen([sys.executable, "-m", "faceloop", cmd, "--no-browser", "--port", str(port)], cwd=folder)


def _wait_listening(port):
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise AssertionError("stand-in never listened")


@pytest.fixture
def procs():
    ps = []
    yield ps
    for p in ps:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_finds_gui_and_mattes_with_ports(procs, fake):
    a, b = _free_port(), _free_port()
    d = fake(DEAF)
    procs += [_spawn(d, a), _spawn(d, b, "mattes"),
              _spawn(d, 1, "speedtest"),                                                    # not a GUI
              subprocess.Popen([sys.executable, "-c", DEAF, "-m", "faceloop", "gui"]),      # only mentions it
              subprocess.Popen(["/bin/sh", "-c", f"sleep 30; {sys.executable} -m faceloop gui --port 9"])]  # a shell
    time.sleep(0.5)
    found = dict(gui.other_instances({p.pid for p in procs}))
    assert found == {procs[0].pid: a, procs[1].pid: b}


def test_stop_others_clean_then_forced(tmp_path, procs, fake):
    polite, deaf, stubborn = _free_port(), _free_port(), _free_port()
    procs += [_spawn(fake(POLITE), polite), _spawn(fake(DEAF), deaf), _spawn(fake(STUBBORN), stubborn, "mattes")]
    _wait_listening(polite)
    time.sleep(0.3)
    app = gui.App.__new__(gui.App)          # just what stop_others needs
    app.port, app.restart = 8765, {}
    app.logbook = gui.Logbook(tmp_path / "logs" / "log.txt")
    t = time.time()
    out = app.stop_others({p.pid for p in procs}, grace=5, term_wait=1)
    assert time.time() - t < 15
    for p in procs:
        p.wait(5)
    msgs = {m.split()[1]: m for m in out}
    assert msgs[str(procs[0].pid)].endswith("quit")                      # asked, and went
    assert "SIGTERM" in msgs[str(procs[1].pid)]                          # nothing listening: terminated
    assert "SIGKILL" in msgs[str(procs[2].pid)]                          # ignored SIGTERM: killed
    assert "other instances" in (tmp_path / "logs" / "log.txt").read_text()
    assert app.stop_others({p.pid for p in procs}) == []                 # none left


def test_restart_args_for_mattes():
    py = "/x/.venv/bin/python"
    assert gui._as_gui([py, "-m", "faceloop", "mattes", "--port", "8766"]) == \
        [py, "-m", "faceloop", "gui", "--tab", "mattes", "--port", "8766"]
    assert gui._as_gui([py, "-m", "faceloop", "gui", "--lan"]) == [py, "-m", "faceloop", "gui", "--lan"]

import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from faceloop import matte as matte_mod
from faceloop.matte import MatteJob, cut, matte_alpha, out_dir, plan

W, H, N = 12, 8, 11   # 11 frames: natural order differs from text order (10 < 2)


def _mattes(d: Path, alpha=True, n=N):
    d.mkdir(parents=True)
    for i in range(n):
        a = np.zeros((H, W), np.uint8)
        a[:, : i + 1] = 255          # matte i keeps the first i+1 columns
        if alpha:
            Image.fromarray(np.dstack([np.full((H, W, 3), 9, np.uint8), a]), "RGBA").save(d / f"matt{i}.png")
        else:
            Image.fromarray(a, "L").save(d / f"matt{i}.png")
    return d


def _targets(d: Path, ext=".jpg", n=N, size=(W, H)):
    d.mkdir(parents=True)
    for i in range(n):
        Image.fromarray(np.full((size[1], size[0], 3), 10 + i * 10, np.uint8)).save(d / f"f{i}{ext}")
    return d


@pytest.fixture
def tree(tmp_path):
    m = _mattes(tmp_path / "matte")
    parent = tmp_path / "targetparent"
    _targets(parent / "a", ".jpg")
    _targets(parent / "b", ".png")
    _targets(parent / "c" / "deep", ".webp")
    return m, parent


def test_plan_matches(tree):
    m, parent = tree
    p = plan(str(m), str(parent))
    assert p["ok"], p
    assert [f["rel"] for f in p["folders"]] == ["a", "b", "c/deep"]
    assert p["outs"] == [str(parent.with_name("targetparentfloat")), str(parent.with_name("targetparentface"))]
    assert p["folders"][2]["outs"][0].endswith("targetparentfloat/cfloat/deepfloat")
    assert p["matte"]["first"] == "matt0.png" and p["matte"]["last"] == "matt10.png"


def test_plan_problems(tree, tmp_path):
    m, parent = tree
    _targets(parent / "short", n=N - 1)
    _targets(parent / "big", size=(W * 2, H))
    p = plan(str(m), str(parent))
    assert not p["ok"]
    probs = {f["rel"]: f["problem"] for f in p["folders"]}
    assert "10 frames" in probs["short"]
    assert "24×8" in probs["big"]
    assert probs["a"] == ""
    with pytest.raises(ValueError):
        plan(str(m), str(parent), "x", "x")
    with pytest.raises(ValueError):
        plan(str(tmp_path / "nope"), str(parent))


def test_matte_beside_the_targets(tree, tmp_path):
    _, parent = tree
    m = _mattes(parent / "matte")
    for given in (m, parent / "a" / ".." / "matte", tmp_path / "link"):
        if given.name == "link":
            given.symlink_to(m)
        p = plan(str(given), str(parent))
        assert p["ok"], p
        assert [f["rel"] for f in p["folders"]] == ["a", "b", "c/deep"] and p["matte_rel"] == "matte"
    job = MatteJob(plan(str(m), str(parent))).start()
    job.thread.join(30)
    assert job.state == "done" and not out_dir(parent, Path("matte"), "float").exists()
    with pytest.raises(ValueError):
        plan(str(m), str(m))


def test_compiled_matches_numpy():
    rng = np.random.default_rng(3)
    for ch in (3, 4):
        src = rng.integers(0, 256, (37, 53, ch), dtype=np.uint8)
        a = rng.integers(0, 256, (37, 53), dtype=np.uint8)
        a[::3] = 0
        a[1::5] = 255
        for rec in (False, True):
            got = [np.empty((37, 53, 4), np.uint8) for _ in range(4)]
            matte_mod._cut_kernel(src, a, got[0], got[1], rec)
            matte_mod._cut_numpy(src, a, got[2], got[3], rec)
            assert (got[0] == got[2]).all() and (got[1] == got[3]).all()


def test_effort_and_default_format(tree):
    m, parent = tree
    p = plan(str(m), str(parent))
    with pytest.raises(ValueError):
        MatteJob(p, effort=3)
    job = MatteJob(p, test=2, effort=0).start()
    job.thread.join(30)
    assert job.fmt == "webp95" and job.state == "done"
    assert (out_dir(parent, Path("b"), "face") / "f10.webp").exists()


def test_cut_values(tmp_path):
    m = _mattes(tmp_path / "m", alpha=False)
    t = _targets(tmp_path / "t", ".png")
    a = matte_alpha(m / "matt3.png")
    keep, inv = cut(t / "f3.png", a)
    assert (keep[:, :4, 3] == 255).all() and (keep[:, 4:, 3] == 0).all()
    assert (keep[:, 4:, :3] == 0).all() and (keep[:, :4, :3] == 40).all()      # hidden colour is black
    assert (inv[..., 3] == 255 - a).all() and (inv[:, :4, :3] == 0).all() and (inv[:, 4:, :3] == 40).all()


def test_recover_over_black(tmp_path):
    p = tmp_path / "x.png"
    Image.fromarray(np.dstack([np.full((H, W, 3), 200, np.uint8), np.full((H, W), 128, np.uint8)]), "RGBA").save(p)
    keep, _ = cut(p, np.full((H, W), 255, np.uint8), recover=True)
    assert keep[0, 0, 0] == 100 and keep[0, 0, 3] == 255


def test_job_pairs_naturally_and_resumes(tree):
    m, parent = tree
    job = MatteJob(plan(str(m), str(parent)), fmt="webp").start()
    job.thread.join(30)
    assert job.state == "done", job.status()
    for rel in ("a", "b", "c/deep"):
        for i in range(N):
            k = np.asarray(Image.open(out_dir(parent, Path(rel), "float") / f"f{i}.webp"))
            c = np.asarray(Image.open(out_dir(parent, Path(rel), "face") / f"f{i}.webp"))
            assert (k[..., 3] > 0).sum(axis=1)[0] == i + 1       # f{i} got matt{i}
            assert (k[..., 3].astype(int) + c[..., 3] == 255).all()
    again = MatteJob(plan(str(m), str(parent))).start()
    again.thread.join(30)
    assert again.state == "done" and again.skipped == 3 * N


def test_webp95_keeps_the_matte_exact(tree):
    m, parent = tree
    job = MatteJob(plan(str(m), str(parent)), fmt="webp95").start()
    job.thread.join(30)
    assert job.state == "done", job.status()
    for i in range(N):
        k = np.asarray(Image.open(out_dir(parent, Path("a"), "float") / f"f{i}.webp"))
        assert (k[..., 3] > 0).sum(axis=1)[0] == i + 1 and set(np.unique(k[..., 3])) <= {0, 255}
        assert abs(int(k[0, 0, 0]) - (10 + i * 10)) <= 3                    # colour close, not exact


def test_job_test_mode_and_refuses_bad_plan(tree):
    m, parent = tree
    job = MatteJob(plan(str(m), str(parent)), fmt="png", test=3).start()
    job.thread.join(30)
    assert job.total == 9
    names = sorted(p.name for p in out_dir(parent, Path("a"), "float").iterdir())
    assert names == ["f0.png", "f10.png", "f5.png"]
    _targets(parent / "short", n=2)
    with pytest.raises(ValueError):
        MatteJob(plan(str(m), str(parent)))


def test_gui_routes(tree, tmp_path):
    torch = pytest.importorskip("torch")
    from faceloop.gui import App, make_handler
    m, parent = tree
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, 0))
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_handler(app, port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    try:
        body = {"matte": str(m), "parent": str(parent)}
        assert call("/api/matte/status")["state"] == "idle"
        assert call("/api/matte/check", body)["ok"]
        assert call("/api/settings")["matte"]["parent"] == str(parent)
        call("/api/matte/start", body)
        t = time.time()
        while call("/api/matte/status")["state"] == "running" and time.time() - t < 30:
            time.sleep(0.1)
        st = call("/api/matte/status")
        assert st["state"] == "done" and st["done"] == st["total"] == 3 * N
    finally:
        httpd.shutdown()

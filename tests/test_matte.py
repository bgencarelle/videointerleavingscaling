import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from faceloop import matte as matte_mod
from faceloop.matte import MatteJob, cut, matte_alpha, out_dir, plan

W, H, N = 12, 8, 11


def od(parent: Path, rel: str, side: str) -> Path:
    """Where the outputs of target folder rel went on one side ("float" or
    "face"), whatever number it got: parent<side>/<dirs>/[255_]<n>_<name>."""
    rel = Path(rel)
    base = parent.with_name(parent.name + side).joinpath(*rel.parts[:-1])
    hits = [d for d in base.glob(f"*{rel.name}") if re.fullmatch(rf"(255_)?\d+_{re.escape(rel.name)}", d.name)]
    assert len(hits) == 1, (base, rel, hits)
    return hits[0]   # 11 frames: natural order differs from text order (10 < 2)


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
    assert [f["number"] for f in p["folders"]] == [24, 25, 26]           # by creation: a, b, c/deep
    assert p["folders"][0]["outs"] == [str(parent.with_name("targetparentfloat") / "255_24_a"),
                                       str(parent.with_name("targetparentface") / "24_a")]
    assert p["folders"][2]["outs"][0].endswith("targetparentfloat/c/255_26_deep")
    assert p["folders"][2]["outs"][1].endswith("targetparentface/c/26_deep")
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
    assert job.state == "done" and not list(parent.with_name(parent.name + "float").rglob("*matte*"))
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
    assert (od(parent, "b", "face") / "f10.webp").exists()


def test_recheck_only_named_folders(tree):
    from faceloop.matte import recheck
    m, parent = tree
    short = _targets(parent / "short", n=N - 2)
    p = plan(str(m), str(parent))
    assert [f["rel"] for f in p["folders"] if f["problem"]] == ["short"]
    r = recheck(str(m), str(parent), ["short"])
    assert r["folders"][0]["problem"] == "9 frames, the matte has 11" and r["matte"] == p["matte"]
    for i in (N - 2, N - 1):     # add the missing frames
        Image.fromarray(np.full((H, W, 3), 50, np.uint8)).save(short / f"f{i}.jpg")
    r = recheck(str(m), str(parent), ["short"])
    assert [f["rel"] for f in r["folders"]] == ["short"] and r["folders"][0]["problem"] == ""
    import shutil
    shutil.rmtree(short)
    assert recheck(str(m), str(parent), ["short"])["folders"][0]["problem"] == "the folder isn't there any more"
    with pytest.raises(ValueError):
        recheck(str(m), str(parent), ["../matte"])


def test_unreadable_first_frame_is_a_problem_not_a_crash(tree):
    m, parent = tree
    (parent / "a" / "f0.jpg").write_bytes(b"not an image")
    p = plan(str(m), str(parent))
    bad = next(f for f in p["folders"] if f["rel"] == "a")
    assert "can't be read" in bad["problem"] and not p["ok"]


def test_clean_snaps_faint_matte_values(tmp_path):
    from faceloop.matte import clean_lut, junk
    lut = clean_lut(8, 247)
    assert lut[0] == lut[1] == lut[8] == 0 and lut[247] == lut[254] == lut[255] == 255
    assert (np.diff(lut.astype(int)) >= 0).all() and 120 <= lut[128] <= 135     # smooth, monotonic
    assert clean_lut(0, 255) is None
    d = tmp_path / "m"
    d.mkdir()
    a = np.full((H, W), 1, np.uint8)          # "nothing" stored as 1, as a model often does
    a[:, W // 2:] = 254
    a[0, 0] = 128
    Image.fromarray(np.dstack([np.zeros((H, W, 3), np.uint8), a]), "RGBA").save(d / "m0.png")
    assert junk([d / "m0.png"], 8, 247)["low_pct"] > 40
    raw, cleaned = matte_alpha(d / "m0.png"), matte_alpha(d / "m0.png", (8, 247))
    assert raw[1, 0] == 1 and cleaned[1, 0] == 0 and cleaned[1, -1] == 255 and 0 < cleaned[0, 0] < 255
    t = _targets(tmp_path / "t", ".png")
    k, c = cut(t / "f3.png", cleaned)
    assert (k[1:, : W // 2, :3] == 0).all() and (k[1:, : W // 2, 3] == 0).all()   # nothing left behind
    with pytest.raises(ValueError):
        plan(str(d), str(tmp_path), clean=(200, 100))


def test_job_uses_the_checked_cleaning(tmp_path):
    m = tmp_path / "matte"
    m.mkdir()
    for i in range(3):
        a = np.full((H, W), 2, np.uint8)
        a[:, :4] = 253
        Image.fromarray(a, "L").save(m / f"m{i}.png")
    parent = tmp_path / "tp"
    _targets(parent / "a", ".png", n=3)
    for clean, inside, outside in (((8, 247), 255, 0), ((0, 255), 253, 2)):
        job = MatteJob(plan(str(m), str(parent), clean=clean), skip_done=False, fmt="png").start()
        job.thread.join(30)
        k = np.asarray(Image.open(od(parent, "a", "float") / "f1.png"))
        assert k[0, 0, 3] == inside and k[0, -1, 3] == outside


def test_numbering_by_creation(tmp_path):
    from faceloop.matte import recheck
    m = _mattes(tmp_path / "matte")
    parent = tmp_path / "tp"
    for name, age in (("zeta", 300), ("alpha", 100), ("mid", 200)):    # older = bigger age
        d = _targets(parent / name)
        t = 1_700_000_000 - age
        os.utime(d, (t, t))
    p = plan(str(m), str(parent))
    if not hasattr(os.stat(parent), "st_birthtime"):      # Linux: modification time stands in
        assert {f["rel"]: f["number"] for f in p["folders"]} == {"zeta": 24, "mid": 25, "alpha": 26}
        assert p["folders"][-1]["outs"][0].endswith("tpfloat/255_24_zeta")
    assert sorted(f["number"] for f in p["folders"]) == [24, 25, 26]
    assert sorted(f["number"] for f in plan(str(m), str(parent), number_from=1)["folders"]) == [1, 2, 3]
    plain = plan(str(m), str(parent), number_from=None)
    assert {Path(f["outs"][0]).name for f in plain["folders"]} == {"zeta", "alpha", "mid"}
    _targets(parent / "newest", n=3)                                        # added later: next number, and short
    r = recheck(str(m), str(parent), ["newest"])
    assert r["folders"][0]["number"] == 27 and r["folders"][0]["problem"]
    assert {k: v["number"] for k, v in r["numbers"].items()} == {f["rel"]: f["number"] for f in p["folders"]} | {"newest": 27}
    import shutil
    shutil.rmtree(parent / "newest")
    job = MatteJob(plan(str(m), str(parent)), test=1, fmt="png").start()
    job.thread.join(30)
    assert job.state == "done"
    outs = sorted(d.name for d in (tmp_path / "tpfloat").iterdir())
    assert len(outs) == 3 and all(re.fullmatch(r"255_2[4-6]_[a-z]+", o) for o in outs)
    assert sorted(d.name for d in (tmp_path / "tpface").iterdir()) == sorted(o[4:] for o in outs)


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
            k = np.asarray(Image.open(od(parent, rel, "float") / f"f{i}.webp"))
            c = np.asarray(Image.open(od(parent, rel, "face") / f"f{i}.webp"))
            assert (k[..., 3] > 0).sum(axis=1)[0] == i + 1       # f{i} got matt{i}
            assert (k[..., 3].astype(int) + c[..., 3] == 255).all()
    st = job.status()
    assert st["cut"] == st["done"] == 3 * N and st["mattes_done"] == st["mattes_total"] == N and st["eta"] is None
    assert st["folders"] == [["a", N, N], ["b", N, N], ["c/deep", N, N]] and job.bytes > 0 and st["speed"] > 0
    again = MatteJob(plan(str(m), str(parent))).start()
    again.thread.join(30)
    assert again.state == "done" and again.skipped == 3 * N
    assert again.status()["cut"] == 0 and again.status()["mattes_done"] == N


def test_webp95_keeps_the_matte_exact(tree):
    m, parent = tree
    job = MatteJob(plan(str(m), str(parent)), fmt="webp95").start()
    job.thread.join(30)
    assert job.state == "done", job.status()
    for i in range(N):
        k = np.asarray(Image.open(od(parent, "a", "float") / f"f{i}.webp"))
        assert (k[..., 3] > 0).sum(axis=1)[0] == i + 1 and set(np.unique(k[..., 3])) <= {0, 255}
        assert abs(int(k[0, 0, 0]) - (10 + i * 10)) <= 3                    # colour close, not exact


def test_job_test_mode_and_refuses_bad_plan(tree):
    m, parent = tree
    job = MatteJob(plan(str(m), str(parent)), fmt="png", test=3).start()
    job.thread.join(30)
    assert job.total == 9
    names = sorted(p.name for p in od(parent, "a", "float").iterdir())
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
        chk = call("/api/matte/check", body)
        assert chk["ok"] and chk["matte"]["clean"] == [8, 247] and "low_pct" in chk["matte"]["junk"]
        assert call("/api/matte/check", {**body, "clean": [0, 255]})["matte"]["clean"] == [0, 255]
        assert call("/api/matte/recheck", {**body, "folders": ["a", "c/deep"]})["folders"][1]["problem"] == ""
        assert call("/api/settings")["matte"]["parent"] == str(parent)
        call("/api/matte/start", body)
        t = time.time()
        while call("/api/matte/status")["state"] == "running" and time.time() - t < 30:
            time.sleep(0.1)
        st = call("/api/matte/status")
        assert st["state"] == "done" and st["done"] == st["total"] == 3 * N
        # destinations: the last three that checked out, newest first; the default isn't one
        ds = [tmp_path / f"dest{i}" for i in range(4)]
        for d in ds:
            d.mkdir()
            assert call("/api/matte/check", {**body, "dest": str(d)})["dest"] == str(d)
        call("/api/matte/check", {**body, "dest": str(ds[2])})
        call("/api/matte/check", body)
        saved = call("/api/settings")["matte"]
        assert saved["dests"] == [str(ds[2]), str(ds[3]), str(ds[1])] and not saved.get("dest")
        with pytest.raises(urllib.error.HTTPError):
            call("/api/matte/check", {**body, "dest": str(tmp_path / "nope")})
        assert len(call("/api/settings")["matte"]["dests"]) == 3
        # the page's own folder browser (works from other devices, where Finder can't)
        (parent / "b10").mkdir(); (parent / "b2").mkdir(); (parent / ".hidden").mkdir()
        r = call("/api/dirs?path=" + urllib.parse.quote(str(parent)))
        assert r["dirs"] == ["a", "b", "b2", "b10", "c"] and r["parent"] == str(parent.parent) and r["frames"] == 0
        assert call("/api/dirs?path=" + urllib.parse.quote(str(parent / "a")))["frames"] == N
        assert call("/api/dirs?path=" + urllib.parse.quote(str(parent / "gone" / "x")))["path"] == str(parent)
        with pytest.raises(urllib.error.HTTPError):
            call("/api/dirs?exact=1&path=" + urllib.parse.quote(str(parent / "gone")))
        with pytest.raises(urllib.error.HTTPError):
            call("/api/dirs?path=relative")
    finally:
        httpd.shutdown()


def test_destination(tree, tmp_path):
    m, parent = tree
    dest = tmp_path / "elsewhere"
    dest.mkdir()
    p = plan(str(m), str(parent), dest=str(dest))
    assert p["outs"] == [str(dest / "targetparentfloat"), str(dest / "targetparentface")]
    assert all(f["outs"][0].startswith(str(dest / "targetparentfloat") + "/") for f in p["folders"])
    job = MatteJob(p, fmt="png", test=1).start()
    t = time.time()
    while job.state == "running" and time.time() - t < 30:
        time.sleep(0.05)
    assert job.state == "done"
    assert (dest / "targetparentfloat").is_dir() and not (tmp_path / "targetparentfloat").exists()
    r = matte_mod.recheck(str(m), str(parent), ["a"], dest=str(dest))
    assert r["folders"][0]["outs"][1].startswith(str(dest / "targetparentface"))
    # the parent's own folder is the default; empty is the default
    assert plan(str(m), str(parent), dest=str(tmp_path))["outs"] == plan(str(m), str(parent), dest="")["outs"]
    for bad in (tmp_path / "nope", parent / "a", "relative/path"):
        with pytest.raises(ValueError):
            plan(str(m), str(parent), dest=str(bad))
    # a matte folder that sits where an output parent would go
    (dest / "targetparentface").rename(dest / "x")
    m2 = _mattes(dest / "targetparentface")
    with pytest.raises(ValueError, match="matte folder is in an output folder"):
        plan(str(m2), str(parent), dest=str(dest))

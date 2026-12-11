import json
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import quote
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
import torch
from PIL import Image

from faceloop.gui import App, make_handler

RECIPE = {
    "name": "t",
    "lead_in": [{"op": "resize", "method": "area", "width": 24}],
    "cycles": {"A": [{"op": "resize", "method": "nearest", "width": 12},
                     {"op": "xbr", "scale": 2, "width": "loop"}],
               "B": [{"op": "chroma", "mode": "420"},
                     {"op": "resize", "method": "bicubic", "width": 8}]},
    "pattern": ["A", "B"], "iterations": 6, "save_every": 3,
    "finish": [{"op": "resize", "method": "bicubic", "width": "source"}],
}


@pytest.fixture
def server(tmp_path):
    src = tmp_path / "faces"
    src.mkdir()
    rng = np.random.default_rng(0)
    for i in range(10):
        Image.fromarray((rng.random((64, 48, 3)) * 255).astype(np.uint8)).save(src / f"f{i:03d}.png")
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, 0))
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_handler(app, port)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def call(path, body=None, host=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        if host:
            req.add_header("Host", host)
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return json.loads(raw) if r.headers.get("Content-Type") == "application/json" else raw

    call.base = base
    yield call, src, tmp_path / "out", app
    httpd.shutdown()


def _wait(call, jid, states, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        j = next(j for j in call("/api/queue")["jobs"] if j["id"] == jid)
        if j["status"] in states:
            return j
        time.sleep(0.1)
    raise AssertionError(f"job stuck in {j['status']}")


def _estimate(call, recipe, src, timeout=60):
    eid = call("/api/estimate/start", {"recipe": recipe, "source": str(src)})["id"]
    t = time.time()
    while time.time() - t < timeout:
        st = call(f"/api/estimate/status?id={eid}")
        if st["status"] in ("done", "failed", "cancelled"):
            return st
        time.sleep(0.1)
    raise AssertionError("estimate never finished")


def test_page_and_preview(server):
    call, src, out, app = server
    assert b"faceloop" in call("/")
    assert any(m["id"] == "w2x-cunet" for m in call("/api/models")["models"])
    info = call("/api/source", {"path": str(src)})
    assert info["frames"] == 10 and (info["width"], info["height"]) == (48, 64)
    p = call("/api/preview", {"recipe": RECIPE, "source": str(src)})
    assert p["ok"] and p["sizes"]["loop"] == [24, 32]
    a = p["sizes"]["cycles"]["A"]
    assert [(r["width"], r["height"]) for r in a] == [(12, 16), (24, 32), (24, 32)]   # xbr x2, then its area resize
    b = p["sizes"]["cycles"]["B"]
    assert [(r["width"], r["height"]) for r in b] == [(24, 32), (8, 11)]  # no landing between cycles
    assert p["sizes"]["cycle_starts"] == {"A": [24, 32], "B": [24, 32]}  # first runs: A from the loop size
    assert p["sizes"]["cycle_later"] == {"A": [8, 11]}                     # later runs start where B ended
    assert b[1]["error"] > 0  # 8 wide can't keep 3:4 exactly
    bad = call("/api/preview", {"recipe": {**RECIPE, "pattern": ["C"]}, "source": str(src)})
    assert not bad["ok"] and "C" in bad["errors"][0]
    grows = call("/api/preview", {"recipe": {**RECIPE, "cycles": {"A": [{"op": "xbr", "scale": 2}]}, "pattern": ["A"]},
                                  "source": str(src)})
    assert grows["ok"] and len(grows["sizes"]["cycle_auto"]["A"]) == 1  # the lead-in, added automatically
    assert "automatically" in grows["sizes"]["cycle_auto"]["A"][0]["note"]


def test_presets(server):
    call, src, _out, app = server
    call("/api/presets/save", {"name": "my pass", "recipe": RECIPE})
    assert call("/api/presets")["presets"] == ["my pass"]
    # what each preset makes, so pages can mark recipes that are already saved:
    # names, cycle counts and saves aside
    info = call("/api/presets")["info"]["my pass"]
    same = call("/api/preview", {"recipe": {**RECIPE, "name": "other", "iterations": 7}, "source": str(src)})
    other = call("/api/preview", {"recipe": {**RECIPE, "pattern": ["B"]}, "source": str(src)})
    assert info["ident"] == same["ident"] != other["ident"] and len(info["ident"]) == 64
    assert same["code"] == info["ident"][:4]
    assert info["iterations"] == RECIPE["iterations"]
    assert call("/api/presets/load", {"name": "my pass"})["cycles"] == RECIPE["cycles"]
    # saving never overwrites: a taken name is refused unless replacing is asked for by name
    other_recipe = {**RECIPE, "iterations": 9}
    import contextlib
    import urllib.error

    @contextlib.contextmanager
    def refused(match):
        try:
            yield
        except urllib.error.HTTPError as e:
            assert match in json.loads(e.read())["error"]
        else:
            raise AssertionError("not refused")
    with refused("already a preset"):
        call("/api/presets/save", {"name": "my pass", "recipe": other_recipe})
    assert call("/api/presets/load", {"name": "my pass"})["iterations"] == RECIPE["iterations"]
    with refused("no preset"):
        call("/api/presets/save", {"name": "nope", "recipe": other_recipe, "mode": "replace"})
    call("/api/presets/save", {"name": "my pass", "recipe": other_recipe, "mode": "replace"})
    assert call("/api/presets/load", {"name": "my pass"})["iterations"] == 9
    call("/api/presets/save", {"name": "second", "recipe": RECIPE})
    with refused("already a preset"):
        call("/api/presets/rename", {"name": "my pass", "to": "second"})
    # near-copies show up: the nearest other preset, and what differs
    info = call("/api/presets")["info"]
    assert info["second"]["closest"] == {"name": "my pass", "pixels": 0, "all": 1}
    diffs = call("/api/presets/compare", {"a": "second", "b": "my pass"})["differences"]
    assert diffs == [{"what": f"cycles total: {RECIPE['iterations']} → 9", "pixels": False}]
    call("/api/presets/rename", {"name": "my pass", "to": "renamed"})
    assert call("/api/presets")["presets"] == ["renamed", "second"]
    # the preset's name is the recipe's name: it names the pass folders and saved loops
    assert call("/api/presets/load", {"name": "renamed"})["name"] == "renamed"
    assert json.loads((app.presets_dir / "renamed.json").read_text())["name"] == "renamed"
    call("/api/presets/save", {"name": "third", "recipe": {**RECIPE, "name": "og"}})
    assert call("/api/presets/load", {"name": "third"})["name"] == "third"
    (app.presets_dir / "old.json").write_text(json.dumps({**RECIPE, "name": "og"}))   # saved before: name inside differs
    assert call("/api/presets/load", {"name": "old"})["name"] == "old"
    for n in ("third", "old"):
        call("/api/presets/delete", {"name": n})
    for n in ("renamed", "second"):
        call("/api/presets/delete", {"name": n})
    assert call("/api/presets")["presets"] == []


def test_estimate_queue_results_and_files(server):
    call, src, out, app = server
    est = _estimate(call, RECIPE, src)
    assert est["status"] == "done", est
    est = est["result"]
    assert est["est_seconds"] > 0 and est["loop"] == "24x32"
    job = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out),
                                  "estimate": {"text": est["est_text"], "disk": est["disk_text"]}})
    j = _wait(call, job["id"], {"done", "failed"})
    assert j["status"] == "done", j["message"]
    res = call("/api/results?out=" + quote(str(out)))
    (p,) = res["passes"]
    assert p["complete"] and p["saves"] == [3, 6] and sorted(p["sheets"]) == ["3", "6"] and len(p["sheets"]["6"]) == 2
    img = call("/api/file?path=" + quote(p["sheets"]["6"][0]))
    assert img[:8] == b"\x89PNG\r\n\x1a\n"
    # thumbnails: small WebP, made once, and a 304 while the file is unchanged
    from io import BytesIO
    th = call("/api/thumb?w=100&path=" + quote(p["sheets"]["6"][0]))
    assert th[:4] == b"RIFF" and Image.open(BytesIO(th)).width <= 100
    assert len(list((app.state_dir / "thumbs").glob("*.webp"))) == 1
    req = urllib.request.Request(call.base + "/api/thumb?w=100&path=" + quote(p["sheets"]["6"][0]))
    with urllib.request.urlopen(req, timeout=10) as r:
        tag = r.headers["ETag"]
    req.add_header("If-None-Match", tag)
    with pytest.raises(urllib.error.HTTPError) as e304:
        urllib.request.urlopen(req, timeout=10)
    assert e304.value.code == 304
    assert p["sample"] and p["sample"].endswith(".webp")
    with pytest.raises(urllib.error.HTTPError):  # outside any output folder
        call("/api/file?path=" + quote(str(src / "f000.png")))
    with pytest.raises(urllib.error.HTTPError):  # wrong Host header (DNS rebinding)
        call("/api/queue", host="evil.example:80")
    # it shows up under Recent, and loads back as the same recipe
    rec = call("/api/recent")["recent"]
    assert rec and rec[0]["code"] == p["code"]
    back = call("/api/recent/load", {"folder": rec[0]["folder"]})
    from faceloop.recipe import split_landing                 # stored in today's form
    assert back["cycles"] == {k: split_landing(v) for k, v in RECIPE["cycles"].items()}
    assert back["iterations"] == RECIPE["iterations"]
    with pytest.raises(urllib.error.HTTPError):
        call("/api/recent/load", {"folder": str(src)})
    # run again: everything is skipped
    call("/api/queue/action", {"id": job["id"], "action": "requeue"})
    j = _wait(call, job["id"], {"done", "failed"})
    assert j["status"] == "done"
    # the Log tab has the estimate, the pass and this machine
    log = call("/api/log")
    assert "packages: torch" in log["env"]
    assert "estimate · estimate started" in log["text"] and "ms per frame per cycle" in log["text"]
    assert "pass started" in log["text"] and "recipe: {" in log["text"] and "done in" in log["text"]


def test_log_sends_only_new_lines(server):
    call, src, out, app = server
    app.logbook.add("first line")
    r = call("/api/log?since=0")
    assert r["reset"] and "first line" in r["text"]
    app.logbook.add("second line")
    r2 = call(f"/api/log?since={r['size']}")
    assert not r2["reset"] and "second line" in r2["text"] and "first line" not in r2["text"]
    r3 = call(f"/api/log?since={r2['size']}")
    assert r3["text"] == "" and not r3["reset"]
    call("/api/log/clear", {})
    r4 = call(f"/api/log?since={r2['size']}")       # shorter than before: the whole log again
    assert r4["reset"] and "log cleared" in r4["text"] and "second line" not in r4["text"]


def test_failures_land_in_the_log(server, monkeypatch):
    call, src, out, app = server
    import faceloop.gui as gui

    def boom(*a, **k):
        raise RuntimeError("MPS backend out of memory (pretend)")
    monkeypatch.setattr(gui, "run_pass", boom)
    job = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out)})
    j = _wait(call, job["id"], {"done", "failed"})
    assert j["status"] == "failed"
    text = call("/api/log")["text"]
    assert "FAILED: Traceback" in text and "out of memory (pretend)" in text and 'File "' in text


def test_pause_stop_continue(server):
    call, src, out, app = server
    slow = {**RECIPE, "iterations": 400, "save_every": 400}
    job = call("/api/queue/add", {"recipe": slow, "source": str(src), "out": str(out)})
    _wait(call, job["id"], {"running"})
    call("/api/queue/action", {"id": job["id"], "action": "pause"})
    assert _wait(call, job["id"], {"paused"})["status"] == "paused"
    call("/api/queue/action", {"id": job["id"], "action": "resume"})
    call("/api/queue/action", {"id": job["id"], "action": "stop"})
    assert _wait(call, job["id"], {"stopped", "done"})["status"] in ("stopped", "done")
    call("/api/queue/action", {"id": job["id"], "action": "requeue"})
    assert _wait(call, job["id"], {"done", "failed"}, timeout=120)["status"] == "done"


def test_estimate_cancel_frees_the_gpu(server):
    call, src, out, app = server
    slow = {**RECIPE, "iterations": 100000}
    eid = call("/api/estimate/start", {"recipe": slow, "source": str(src)})["id"]
    time.sleep(0.3)
    call("/api/estimate/cancel", {"id": eid})
    t = time.time()
    while call(f"/api/estimate/status?id={eid}")["status"] not in ("cancelled", "done", "failed"):
        assert time.time() - t < 20, "cancel didn't stop the estimate"
        time.sleep(0.1)
    assert app.gpu_lock.acquire(timeout=5)  # the GPU is free again
    app.gpu_lock.release()
    # and a queued pass runs
    job = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out)})
    assert _wait(call, job["id"], {"done", "failed"})["status"] == "done"


def test_estimate_has_a_hard_limit(server, monkeypatch):
    call, src, out, app = server
    monkeypatch.setattr(App, "ESTIMATE_LIMIT", 0.5)
    st = _estimate(call, {**RECIPE, "iterations": 100000}, src)
    assert st["status"] in ("failed", "done")
    if st["status"] == "failed":
        assert "longer than" in st["error"]


def test_reserve_setting(server):
    call, src, out, app = server
    from faceloop.throttle import THROTTLE
    try:
        r = call("/api/throttle", {"level": "10"})
        assert r["level"] == "10" and call("/api/queue")["throttle"]["level"] == "10"
        assert app.settings.read()["reserve"] == "10"
        with pytest.raises(urllib.error.HTTPError):
            call("/api/throttle", {"level": "99"})
    finally:
        THROTTLE.set("off")


def test_logbook_collects_and_trims(tmp_path):
    from faceloop.gui import Logbook, _Tee, environment
    import io
    b = Logbook(tmp_path / "log.txt")
    b.add("[2026-01-02 03:04:05] batch 1 done", "pass")
    b.add("line one\nline two\r50%\r100%\n", "terminal")
    t = b.text()
    assert "[2026-01-02 03:04:05] pass · batch 1 done" in t
    assert "terminal · line two" not in t and "terminal · 100%" in t and "terminal · line one" in t
    out = io.StringIO()
    tee = _Tee(out, b, "terminal")
    tee.write("partial ")
    tee.write("warning here\nnext")
    assert out.getvalue() == "partial warning here\nnext"
    assert "terminal · partial warning here" in b.text() and "next" not in b.text().splitlines()[-1]
    b.TRIM_AT, b.KEEP = 2000, 10
    for i in range(200):
        b.add(f"filler {i}")
    assert len(b.text().splitlines()) <= 60
    assert "packages: torch" in environment()
    b.clear()
    assert b.text() == ""


def _wait_try(call, tid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        t = call(f"/api/try/status?id={tid}")
        if t["status"] not in ("waiting", "running"):
            return t
        time.sleep(0.1)
    raise AssertionError("quick try didn't finish")


def test_quick_try_runs_a_few_frames(server):
    call, src, out, app = server
    r = call("/api/try/start", {"recipe": {**RECIPE, "iterations": 8}, "source": str(src), "frames": 3, "cycles": 8})
    t = _wait_try(call, r["id"])
    assert t["status"] == "done", t
    assert t["frames"] == ["f003.png", "f004.png", "f005.png"]          # consecutive, from the middle
    assert [x["cycle"] for x in t["saves"]] == [2, 4, 6, 8] and all(x["count"] == 3 for x in t["saves"])
    # the viewer can list and fetch them
    fr = call("/api/frames?dir=" + quote(t["saves"][-1]["dir"]))
    assert fr["frames"] == ["f003.webp", "f004.webp", "f005.webp"]
    img = call("/api/thumb?w=64&path=" + quote(t["saves"][-1]["first"]))
    assert img[:4] == b"RIFF"
    # the frames before, for reference: listed and fetched through the try's own links
    assert call("/api/frames?dir=" + quote(t["before"]))["frames"] == ["f003.png", "f004.png", "f005.png"]
    assert call("/api/thumb?w=64&path=" + quote(t["before"] + "/f004.png"))[:4] == b"RIFF"
    with pytest.raises(urllib.error.HTTPError):                     # but not the rest of the source
        call("/api/file?path=" + quote(str(src / "f000.png")))
    # nothing was queued, and the try doesn't show up in Results
    assert call("/api/queue")["jobs"] == []
    with pytest.raises(urllib.error.HTTPError):                     # only saved-loop folders
        call("/api/frames?dir=" + quote(str(src)))


def test_quick_try_runs_no_more_cycles_than_the_pass(server):
    call, src, out, app = server
    r = call("/api/try/start", {"recipe": {**RECIPE, "iterations": 5}, "source": str(src), "frames": 2, "cycles": 100})
    t = _wait_try(call, r["id"])
    assert t["status"] == "done" and t["cycles"] == 5 and max(x["cycle"] for x in t["saves"]) == 5


def test_quick_try_can_be_stopped_and_old_ones_go(server, monkeypatch):
    call, src, out, app = server
    monkeypatch.setattr(App, "TRY_KEEP", 2)
    ids = []
    for _ in range(3):
        r = call("/api/try/start", {"recipe": RECIPE, "source": str(src), "frames": 2, "cycles": 2})
        _wait_try(call, r["id"])
        ids.append(r["id"])
    r = call("/api/try/start", {"recipe": RECIPE, "source": str(src), "frames": 2, "cycles": 400})
    call("/api/try/cancel", {"id": r["id"]})
    assert _wait_try(call, r["id"])["status"] in ("stopped", "done")
    left = sorted(d.name for d in (app.state_dir / "try").iterdir())
    assert len(left) <= 3 and ids[0] not in left


def test_saved_loops_for_the_live_look(tmp_path):
    from faceloop.gui import saved_loops
    for c, names in ((2, ["b.webp", "a.webp", ".a.webp.tmp"]), (10, [])):
        d = tmp_path / f"c{c:04d}"
        d.mkdir()
        for n in names:
            (d / n).write_bytes(b"x")
    got = saved_loops(tmp_path)
    assert [(g["cycle"], g["count"], g["first"] and g["first"].endswith("a.webp")) for g in got] == \
        [(2, 2, True), (10, 0, None)]


def test_models_tab_download_delete_engines(server, monkeypatch, tmp_path):
    call, src, out, app = server
    mm = app.models
    monkeypatch.setattr(mm, "weights_dir", tmp_path / "w")
    mid = "realesr-animevideov3"

    def fake_download(m, progress=None):
        for f in mm.catalog[m].files:
            p = mm.weights_dir / f["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * 2048)
            if progress:
                progress(m, f["path"], 2048, 2048)
    monkeypatch.setattr(mm, "download", fake_download)
    row = next(m for m in call("/api/models")["models"] if m["id"] == mid)
    assert not row["downloaded"] and row["bytes"] == 0
    call("/api/models/download", {"id": mid})
    t0 = time.time()
    while time.time() - t0 < 10:
        row = next(m for m in call("/api/models")["models"] if m["id"] == mid)
        if row["download"]["status"] != "running":
            break
        time.sleep(0.05)
    assert row["downloaded"] and row["bytes"] == 2048 and row["download"]["status"] == "done"
    irn = next(m for m in call("/api/models")["models"] if m["id"] == "irn-x2")
    assert irn["manual"].startswith("https://")
    with pytest.raises(urllib.error.HTTPError):          # Google Drive only: not here
        call("/api/models/download", {"id": "irn-x2"})
    # engine choices, from both remembered files
    (mm.weights_dir / "coreml").mkdir(parents=True)
    (mm.weights_dir / "coreml" / "engines.json").write_text(json.dumps(
        {f"{mid}:ab12|96x128|fp16|torch.float16|mps|torch 2|coremltools 9|v2": "coreml-ne"}))
    (mm.weights_dir / "coreml" / "x.mlpackage").mkdir()
    (mm.weights_dir / "irn" / "coreml").mkdir(parents=True)
    (mm.weights_dir / "irn" / "coreml" / "engines.json").write_text(json.dumps(
        {"IRN_x2.pth:cd34|down|810x1080|fp16|torch.float16|mps|torch 2|coremltools 9|v2": "torch"}))
    e = call("/api/models/engines")
    assert [(c["model"], c["size"], c["direction"], c["engine"]) for c in e["choices"]] == [
        ("irn-x2", "810x1080", "shrink", "PyTorch (GPU)"), (mid, "96x128", "", "Neural Engine")]
    assert call("/api/models/engines/reset", {"id": mid})["forgotten"] == 1
    assert [c["model"] for c in call("/api/models/engines")["choices"]] == ["irn-x2"]
    call("/api/models/engines/reset", {"all": True})
    assert call("/api/models/engines")["choices"] == [] and not (mm.weights_dir / "coreml" / "x.mlpackage").exists()
    # delete: not while something runs
    app.queue.current = {"id": "x"}
    with pytest.raises(urllib.error.HTTPError):
        call("/api/models/delete", {"id": mid})
    app.queue.current = None
    assert call("/api/models/delete", {"id": mid})["removed"]
    assert not next(m for m in call("/api/models")["models"] if m["id"] == mid)["downloaded"]


def test_results_housekeeping(server):
    call, src, out, app = server
    job = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out)})
    assert _wait(call, job["id"], {"done", "failed"})["status"] == "done"
    (p,) = call("/api/results?out=" + quote(str(out)))["passes"]
    assert p["star"] is False and p["note"] == ""
    described = p["description"]
    assert p["ident"] == call("/api/preview", {"recipe": RECIPE, "source": str(src)})["ident"]
    (r,) = [x for x in call("/api/recent")["recent"] if x["folder"] == p["folder"]]
    assert r["ident"] == p["ident"]
    assert described.startswith("lead-in: ")
    (out / "catalog.csv").rename(out / "catalog.bak")   # as a stopped pass: no catalog row yet
    (q,) = call("/api/results?out=" + quote(str(out)))["passes"]
    assert not q["complete"] and q["description"] == described   # the same line, made from its recipe
    (out / "catalog.bak").rename(out / "catalog.csv")
    call("/api/results/note", {"folder": p["folder"], "star": True})
    call("/api/results/note", {"folder": p["folder"], "note": "nice ghosts"})
    (p,) = call("/api/results?out=" + quote(str(out)))["passes"]
    assert p["star"] is True and p["note"] == "nice ghosts"
    size = call("/api/results/size?folder=" + quote(p["folder"]))
    assert size["bytes"] > 0 and size["files"] >= 20
    for bad in (str(src), str(out)):                     # not pass folders
        with pytest.raises(urllib.error.HTTPError):
            call("/api/results/note", {"folder": bad, "star": True})
        with pytest.raises(urllib.error.HTTPError):
            call("/api/results/delete", {"folder": bad})
    with pytest.raises(urllib.error.HTTPError) as e:    # Show in Finder: macOS only
        call("/api/reveal", {"path": p["folder"]})
    assert e.value.code == 400
    call("/api/results/delete", {"folder": p["folder"]})
    assert call("/api/results?out=" + quote(str(out)))["passes"] == []
    assert call("/api/recent")["recent"] == []           # its catalog.csv row went too
    assert src.exists() and (out / "catalog.csv").exists()


def test_lan_needs_the_key_once(tmp_path):
    import http.client
    from faceloop.gui import lan_addresses, lan_key
    ips = [a for a in lan_addresses() if a[0].isdigit()]
    if not ips:
        pytest.skip("no network address to test from")
    ip = ips[0]
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    key = lan_key(app.state_dir)
    assert lan_key(app.state_dir) == key and lan_key(app.state_dir, new=True) != key   # kept; renewable
    key = lan_key(app.state_dir)
    httpd = ThreadingHTTPServer(("0.0.0.0", 0), make_handler(app, 0))
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_handler(app, port, lan=True, key=key)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def get(host, path, cookie=None, method="GET", body=None, hosthdr=None):
        c = http.client.HTTPConnection(host, port, timeout=10)
        h = {"Host": hosthdr or f"{host}:{port}"}
        if cookie:
            h["Cookie"] = cookie
        if body is not None:
            h["Content-Type"] = "application/json"
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()
    try:
        assert get(ip, "/")[0] == 403                                  # another device, no key
        assert get(ip, "/?key=wrong")[0] == 403
        st, hd, _ = get(ip, f"/?key={key}")
        assert st == 303 and hd["Location"] == "/" and f"faceloop_key={key}" in hd["Set-Cookie"]
        cookie = f"faceloop_key={key}"
        st, _, body = get(ip, "/", cookie)
        assert st == 200 and b"faceloop" in body
        assert get(ip, "/api/queue", cookie)[0] == 200
        st, _, body = get(ip, "/api/pick_folder", cookie, "POST", {})   # opens a window on the Mac: not from here
        assert st == 400 and b"type the path" in body
        assert get(ip, "/api/queue", "faceloop_key=nope")[0] == 403
        assert get(ip, "/api/queue", cookie, hosthdr=f"evil.example:{port}")[0] == 403   # DNS rebinding
        assert get(ip, "/api/queue", cookie, hosthdr=f"studio-mac.local:{port}")[0] == 200
        assert get("127.0.0.1", "/api/queue")[0] == 200                # this Mac: no key needed
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_patch_upload_refuses_what_isnt_a_patch(tmp_path):
    import pytest
    from faceloop.gui import App
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    for bad in ("", "hello", "Subject: [PATCH] x\n\nno diff here"):
        with pytest.raises(ValueError):
            app.api_patch({"name": "x.patch", "text": bad})
    assert app.restart["state"] == "idle"
    assert isinstance(app.api_update_status({})["unpushed"], int)


def test_the_page_as_it_was_left_is_kept(server):
    """state/session.json: what the page was doing, for when it's opened
    again (closed tab, restart, another device)."""
    call, src, out, app = server
    assert call("/api/settings")["session"] == {}
    call("/api/session", {"build": RECIPE, "tab": "results", "try_frames": 4, "try_cycles": None})
    call("/api/session", {"tab": "queue"})                      # one thing at a time keeps the rest
    s = call("/api/settings")["session"]
    assert s["build"] == RECIPE and s["tab"] == "queue" and s["try_frames"] == 4 and "saved" in s
    assert json.loads((app.state_dir / "session.json").read_text())["tab"] == "queue"
    with pytest.raises(urllib.error.HTTPError):
        call("/api/session", {"build": {"not": "a recipe"}})
    call("/api/session", {"ignored": 1, "tab": "build"})
    assert "ignored" not in call("/api/settings")["session"]

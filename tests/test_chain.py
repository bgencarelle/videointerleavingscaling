"""A chain: passes queued to run each on a saved loop of the one before, and
a quick try that goes down the chain."""
import json
import urllib.error
from pathlib import Path

import pytest

from faceloop.engine import save_dirs, source_identity
from tests.test_gui import RECIPE, _wait, _wait_try, server  # noqa: F401  (the fixture)

SECOND = {"name": "second", "lead_in": [{"op": "resize", "method": "area", "width": 16}],
          "cycles": {"A": [{"op": "chroma", "mode": "420"}]}, "pattern": ["A"], "iterations": 2, "save_every": 1,
          "finish": []}


def test_a_chain_runs_each_pass_on_the_one_before(server):  # noqa: F811
    call, src, out, app = server
    third = {**SECOND, "name": "third", "iterations": 1}
    job = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out),
                                  "chain": [{"recipe": SECOND, "at_cycle": 3}, {"recipe": third}]})
    jobs = call("/api/queue")["jobs"]
    two, three = jobs[-2], jobs[-1]
    assert two["after"]["id"] == job["id"] and two["after"]["at_cycle"] == 3 and two["after"]["name"] == "t"
    assert three["after"]["id"] == two["id"] and three["after"]["at_cycle"] is None
    for j in (job, two, three):
        assert _wait(call, j["id"], {"done", "failed"}, timeout=120)["status"] == "done"
    jobs = {j["id"]: j for j in call("/api/queue")["jobs"]}
    first_saves = save_dirs(Path(jobs[job["id"]]["folder"]))
    assert jobs[two["id"]]["source"] == str(first_saves[3])            # the cycle asked for
    second_saves = save_dirs(Path(jobs[two["id"]]["folder"]))
    assert jobs[three["id"]]["source"] == str(second_saves[2])         # its last
    ident = source_identity(Path(jobs[three["id"]]["source"]))
    assert "chained_from" in ident


def test_a_chain_can_stop_the_pass_before_at_the_handoff(server):  # noqa: F811
    call, src, out, app = server
    first = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out),
                                    "chain": [{"recipe": SECOND, "at_cycle": 3, "stop_prev": True}]})
    jobs = call("/api/queue")["jobs"]
    two = jobs[-1]
    assert jobs[-2]["stop_at"] == 3
    assert _wait(call, two["id"], {"done", "failed"}, timeout=120)["status"] == "done"
    one = app.queue.find(first["id"])
    assert one["status"] == "stopped" and one["handed_off"] and "handoff" in one["message"]
    saves = save_dirs(Path(one["folder"]))
    assert sorted(saves) == [3]                                         # no further than it was needed
    assert app.queue.find(two["id"])["source"] == str(saves[3])
    call("/api/queue/action", {"id": first["id"], "action": "requeue"})   # Continue: the rest of it
    done = _wait(call, first["id"], {"done", "failed"}, timeout=120)
    assert done["status"] == "done" and "stop_at" not in app.queue.find(first["id"])
    assert sorted(save_dirs(Path(one["folder"]))) == [3, 6]


def test_a_chained_pass_waits_while_the_one_before_isnt_done(server):  # noqa: F811
    call, src, out, app = server
    with app.queue.lock:
        app.queue.hold = True   # nothing starts
    first = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out), "chain": [{"recipe": SECOND}]})
    two = call("/api/queue")["jobs"][-1]
    with app.queue.lock:
        app.queue.find(first["id"])["status"] = "failed"
        assert not app.queue._ready(app.queue.find(two["id"]))
        assert "Continue it" in app.queue.find(two["id"])["message"]
        app.queue.action(first["id"], "remove")
        assert not app.queue._ready(app.queue.find(two["id"]))
        assert "isn't in the queue" in app.queue.find(two["id"])["message"]
        app.queue.undo_remove(first["id"])
        app.queue.find(first["id"])["status"] = "queued"
        assert not app.queue._ready(app.queue.find(two["id"]))
        assert "waits for t to finish" in app.queue.find(two["id"])["message"]
        assert app.queue._next() is None   # held
        app.queue.hold = False
    app.queue.wake.set()
    assert _wait(call, two["id"], {"done", "failed"}, timeout=120)["status"] == "done"


def test_a_chain_is_checked_before_anything_is_queued(server):  # noqa: F811
    call, src, out, app = server
    before = len(call("/api/queue")["jobs"])
    for chain, why in (([{"recipe": {**SECOND, "pattern": ["Z"]}}], "pass 2 of the chain"),
                       ([{"recipe": SECOND, "at_cycle": 4}], "doesn't save there")):
        with pytest.raises(urllib.error.HTTPError) as e:
            call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out), "chain": chain})
        assert why in json.loads(e.value.read())["error"]
    assert len(call("/api/queue")["jobs"]) == before


def test_quick_try_goes_down_the_chain(server):  # noqa: F811
    call, src, out, app = server
    r = call("/api/try/start", {"recipe": RECIPE, "source": str(src), "frames": 3, "cycles": 2,
                                "chain": [{"recipe": SECOND, "at_cycle": 3}, {"recipe": SECOND}], "chain_to": 1})
    t = _wait_try(call, r["id"], timeout=120)
    assert t["status"] == "done", t
    assert [s["name"] for s in t["stages"]] == ["t", "second"]          # only as far as asked
    assert [s["cycles"] for s in t["stages"]] == [3, 2]                 # to the handoff; the last: the cycles asked, at most its own
    assert [x["cycle"] for x in t["stages"][1]["saves"]] == [1, 2]
    assert t["stages"][1]["saves"][-1]["count"] == 3


def _webp_kind(p: Path) -> str:
    """'VP8L' for a lossless WebP, 'VP8 ' for a lossy one (as written: an extended file names its parts)."""
    b = p.read_bytes()
    return "VP8L" if b"VP8L" in b[:64] else "VP8 " if b"VP8 " in b[:64] else "?"


def test_the_handoff_is_saved_losslessly(server):  # noqa: F811
    call, src, out, app = server
    first = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out),
                                    "chain": [{"recipe": SECOND, "at_cycle": 3}]})
    two = call("/api/queue")["jobs"][-1]
    assert _wait(call, two["id"], {"done", "failed"}, timeout=120)["status"] == "done"
    saves = save_dirs(Path(app.queue.find(first["id"])["folder"]))
    assert {_webp_kind(f) for f in saves[3].glob("*.webp")} == {"VP8L"}   # the one handed over
    assert {_webp_kind(f) for f in saves[6].glob("*.webp")} == {"VP8 "}   # the rest as the recipe says
    last = save_dirs(Path(app.queue.find(two["id"])["folder"]))
    assert {_webp_kind(f) for f in last[2].glob("*.webp")} == {"VP8 "}    # the end of the chain: no handoff


def test_chains_are_saved_by_name(server):  # noqa: F811
    call, src, out, app = server
    assert call("/api/chains")["chains"] == {}
    links = [{"preset": "soft", "at": 3, "stop": True}, {"preset": "", "recipe": SECOND, "junk": 1}]
    assert call("/api/chains/save", {"name": "soft then second", "links": links})["name"] == "soft then second"
    got = call("/api/chains")["chains"]["soft then second"]
    assert got[0] == links[0] and got[1]["recipe"]["name"] == "second" and "junk" not in got[1]
    with pytest.raises(urllib.error.HTTPError):   # not over one by accident
        call("/api/chains/save", {"name": "soft then second", "links": links[:1]})
    call("/api/chains/save", {"name": "soft then second", "links": links[:1], "replace": True})
    assert len(call("/api/chains")["chains"]["soft then second"]) == 1
    with pytest.raises(urllib.error.HTTPError):   # a broken recipe
        call("/api/chains/save", {"name": "bad", "links": [{"recipe": {**SECOND, "pattern": ["Z"]}}]})
    call("/api/chains/delete", {"name": "soft then second"})
    assert call("/api/chains")["chains"] == {}


def test_a_recipe_loads_from_a_finished_folder(server, tmp_path):  # noqa: F811
    call, src, out, app = server
    job = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out)})
    folder = Path(_wait(call, job["id"], {"done", "failed"}, timeout=120)["folder"])
    a = call("/api/recipe/from_folder", {"folder": str(folder)})
    assert a["kind"] == "pass" and a["recipe"]["name"] == "t" and a["recipe"]["iterations"] == RECIPE["iterations"]
    b = call("/api/recipe/from_folder", {"folder": str(save_dirs(folder)[3])})
    assert b["kind"] == "saved loop" and b["recipe"] == a["recipe"]
    exp = tmp_path / "x"
    exp.mkdir()
    (exp / "faceloop.json").write_text(json.dumps({"recipe": json.loads((folder / "recipe.json").read_text())}))
    assert call("/api/recipe/from_folder", {"folder": str(exp)})["recipe"] == a["recipe"]
    with pytest.raises(urllib.error.HTTPError) as e:
        call("/api/recipe/from_folder", {"folder": str(src)})
    assert "no recipe here" in json.loads(e.value.read())["error"]


def test_the_estimate_covers_the_whole_chain(server):  # noqa: F811
    import time
    call, src, out, app = server
    eid = call("/api/estimate/start", {"recipe": RECIPE, "source": str(src), "out": str(out),
                                       "chain": [{"recipe": SECOND, "at_cycle": 3, "stop_prev": True}]})["id"]
    t = time.time()
    while (st := call(f"/api/estimate/status?id={eid}"))["status"] not in ("done", "failed", "cancelled"):
        assert time.time() - t < 120
        time.sleep(0.1)
    assert st["status"] == "done", st
    res = st["result"]
    one, two = res["chain"]
    assert one["stops_at"] == 3 and one["saves"] == 1          # it stops where the next takes over
    assert two["name"] == "second" and two["size"] == one["saved_size"]
    assert abs(res["total_seconds"] - one["est_seconds"] - two["est_seconds"]) < 1e-6
    assert res["total_text"] and res["total_disk_text"]
    with pytest.raises(urllib.error.HTTPError):
        call("/api/estimate/start", {"recipe": RECIPE, "source": str(src), "chain": [{"recipe": {**SECOND, "pattern": ["Z"]}}]})

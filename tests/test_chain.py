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

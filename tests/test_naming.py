"""Names: chained sources by their passes' names and cycles, a changed
preset by what changed."""
import json
import urllib.error

import pytest
import torch

from faceloop.engine import place_source, run_pass, save_dir, source_identity
from faceloop.recipe import Recipe, change_tag
from tests.test_core import _make_source
from tests.test_gui import server  # noqa: F401  (the fixture)

BASE = {"name": "soft", "lead_in": [{"op": "resize", "method": "area", "width": 32}],
        "cycles": {"A": [{"op": "resize", "method": "nearest", "width": 16}, {"op": "resize", "method": "bicubic", "width": "loop"}]},
        "pattern": ["A"], "iterations": 2, "save_every": 2, "finish": [], "hold_method": "off", "output": {"format": "png"}}


def _pass(src, out, name, **kw):
    return run_pass(Recipe.from_dict({**BASE, "name": name, **kw}), src, out, device=torch.device("cpu"))


def test_a_chain_is_named_by_its_passes(tmp_path):
    src, _ = _make_source(tmp_path)
    out = tmp_path / "out"
    a = _pass(src, out, "soft")
    b = _pass(save_dir(a.folder, 2), out, "grain2")
    c = _pass(save_dir(b.folder, 2), out, "")
    assert a.folder.parent.name == "faces_src"
    assert b.folder.parent.name == "faces_src+soft2"
    nameless = Recipe.from_dict({**BASE, "name": ""}).code()
    assert c.folder.parent.name == "faces_src+soft2+grain2-2"          # a name ending in a digit: - before the cycle
    assert save_dir(c.folder, 2).name.startswith("faces_src+soft2+grain2-2_")   # saved loops carry the chain
    chain = json.loads((c.folder / "recipe.json").read_text())["source"]["chain"]
    assert chain[0] == "faces_src" and [(x["name"], x["cycle"]) for x in chain[1:]] == [("soft", 2), ("grain2", 2)]
    d = _pass(save_dir(c.folder, 2), out, "x")
    assert d.folder.parent.name == f"faces_src+soft2+grain2-2+{nameless}{'-' if nameless[-1].isdigit() else ''}2"   # no name: its code


def test_another_source_with_the_same_label_gets_the_code(tmp_path):
    src, _ = _make_source(tmp_path)
    out = tmp_path / "out"
    a = _pass(src, out, "soft")
    b = _pass(save_dir(a.folder, 2), out, "next")
    # another recipe, also named soft: its output would get the same readable label
    a2 = _pass(src, out, "soft", cycles={"A": [{"op": "resize", "method": "area", "width": 16}, {"op": "resize", "method": "bicubic", "width": "loop"}]})
    ident = source_identity(save_dir(a2.folder, 2))
    assert ident["label"] == b.folder.parent.name
    placed = place_source(ident, out)
    assert placed["label"] == ident["exact"] and a2.folder.name[-4:] in placed["label"]
    b2 = _pass(save_dir(a2.folder, 2), out, "next")
    assert b2.folder.parent.name == placed["label"] != b.folder.parent.name
    # the first one still finds its own
    assert place_source(source_identity(save_dir(a.folder, 2)), out)["label"] == b.folder.parent.name


def test_a_long_chain_keeps_its_root_and_last_passes(tmp_path):
    p = tmp_path / ("src+" + "+".join(f"pass-number-{i}-{i}" for i in range(12)))
    folder = p / "x_1234"
    folder.mkdir(parents=True)
    (folder / "recipe.json").write_text(json.dumps({"name": "last", "code": "1234", "source": {"label": p.name, "root": "src"}}))
    label = source_identity(folder / "c0004")["label"]
    assert len(label) <= 120 and label.startswith("src+…+") and label.endswith("+last4")


def test_what_changed_names_a_changed_preset():
    b = json.loads(json.dumps(BASE))
    assert change_tag(BASE, {**b, "name": "other", "iterations": 99}) == ""      # not the pixels
    b["cycles"]["A"][0]["width"] = 8
    assert change_tag(BASE, b) == "near8"
    b2 = {**json.loads(json.dumps(BASE)), "hold_method": "source", "hold_strength": 60}
    assert change_tag(BASE, b2) == "source-h60"
    b["cycles"]["B"] = [{"op": "compress", "format": "jpeg", "quality": 30}]
    b["pattern"] = ["A", "B"]
    t = change_tag(BASE, b)
    assert t.startswith("near8-jpg30") and t.endswith("-more") and "+" not in t and "." not in t
    gone = json.loads(json.dumps(BASE))
    gone["cycles"]["A"] = gone["cycles"]["A"][:1]
    assert change_tag(BASE, gone) == "nobicL"


def test_lineage_reads_back_through_the_passes(tmp_path):
    from faceloop.engine import lineage
    src, _ = _make_source(tmp_path)
    out = tmp_path / "out"
    a = _pass(src, out, "soft")
    b = _pass(save_dir(a.folder, 2), out, "grain")
    c = _pass(save_dir(b.folder, 2), out, "last")
    L = lineage(json.loads((c.folder / "recipe.json").read_text())["source"])
    assert L[0] == "faces_src" and [(x["name"], x["cycle"], x["folder"]) for x in L[1:]] == [
        ("soft", 2, str(a.folder)), ("grain", 2, str(b.folder))]
    assert lineage(json.loads((a.folder / "recipe.json").read_text())["source"]) == ["faces_src"]


def test_export_copies_a_saved_loop_under_a_name(server):  # noqa: F811
    import time
    call, src, out, app = server
    from tests.test_gui import RECIPE, _wait
    job = call("/api/queue/add", {"recipe": RECIPE, "source": str(src), "out": str(out)})
    j = _wait(call, job["id"], {"done", "failed"})
    dest = out.parent / "exports"
    dest.mkdir()
    e = call("/api/results/export", {"folder": j["folder"], "cycle": 3, "dest": str(dest), "name": "my loop", "frames": "rename"})
    for _ in range(100):
        e = call(f"/api/results/export_status?id={e['id']}")
        if e["status"] != "running":
            break
        time.sleep(0.05)
    assert e["status"] == "done", e
    got = sorted(p.name for p in (dest / "my_loop").iterdir())
    assert got[0] == "faceloop.json" and got[1:] == [f"my_loop_{i:04d}.webp" for i in range(1, 11)]
    meta = json.loads((dest / "my_loop" / "faceloop.json").read_text())
    assert meta["cycle"] == 3 and meta["made_by"]["code"] and meta["lineage"][0] == src.name
    assert len(meta["frames"]["renamed_from"]) == 10
    with pytest.raises(urllib.error.HTTPError):   # not over files already there
        call("/api/results/export", {"folder": j["folder"], "cycle": 3, "dest": str(dest), "name": "my loop"})
    with pytest.raises(urllib.error.HTTPError):   # no such save
        call("/api/results/export", {"folder": j["folder"], "cycle": 4, "dest": str(dest), "name": "x"})

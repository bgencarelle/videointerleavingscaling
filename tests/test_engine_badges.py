"""Each AI step in the GUI says where it will run (models/engines.py:
planned), read from the choices earlier runs remembered, without loading
anything."""
import json

import torch

from faceloop.models import ModelManager
from faceloop.models import engines


def _setup(tmp_path, monkeypatch):
    import faceloop.models.coreml as cm
    monkeypatch.setattr(cm, "unavailable_reason", lambda: None)
    mm = ModelManager(weights_dir=tmp_path)
    info = mm.catalog["w2x-photo"]
    w = tmp_path / info.files[0]["path"]
    w.parent.mkdir(parents=True, exist_ok=True)
    w.write_bytes(b"weights")
    tag = engines._weights_tag(w)
    mps = torch.device("mps")
    key = lambda size, dt: f"w2x-photo:{tag}|{size}|fp16|{dt}" + engines._versions(mps)   # noqa: E731
    (tmp_path / "coreml").mkdir()
    (tmp_path / "coreml" / "engines.json").write_text(json.dumps(
        {key("64x48", "torch.float16"): "coreml-ne", key("128x96", "torch.float16"): "torch"}))
    return mm, mps


def test_badges_say_neural_engine_gpu_or_not_yet(tmp_path, monkeypatch):
    mm, mps = _setup(tmp_path, monkeypatch)
    st = {"op": "model", "model": "w2x-photo"}
    assert engines.planned(mm, mps, "fp16", st, 64, 48)["where"] == "ne"
    assert engines.planned(mm, mps, "fp16", st, 128, 96)["where"] == "gpu"
    assert engines.planned(mm, mps, "fp16", st, 32, 24)["where"] == "first"
    full = engines.planned(mm, mps, "fp32", st, 64, 48)
    assert full["where"] == "full" and "no Neural Engine" in full["why"]
    assert engines.planned(mm, mps, "fp16", st, 2048, 2048)["where"] == "first"        # big: tiles, timed first
    assert engines.planned(mm, torch.device("cpu"), "fp16", st, 64, 48)["where"] == "cpu"
    assert engines.planned(mm, mps, "fp16", {"op": "resize", "method": "area", "width": 8}, 64, 48) is None


def test_plan_sizes_carries_the_badge(tmp_path, monkeypatch):
    from faceloop.engine import plan_sizes
    from faceloop.recipe import Recipe
    from faceloop.sizes import Size
    mm, mps = _setup(tmp_path, monkeypatch)
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 64}],
                          "cycles": {"A": [{"op": "model", "model": "w2x-photo"},
                                           {"op": "resize", "method": "area", "width": "loop"}]},
                          "pattern": ["A"], "iterations": 2, "save_every": 2, "finish": []})
    from faceloop.engine import placement
    p = plan_sizes(r, Size(128, 96), mm, lambda st, w, h, ow=None, oh=None: placement(mm, mps, r.precision, st, w, h, ow, oh))
    rows = p["cycles"]["A"]
    assert rows[0]["engine"]["where"] == "ne" and rows[1]["engine"]["label"].startswith("GPU")


def test_every_step_says_cpu_or_gpu(tmp_path, monkeypatch):
    from faceloop.engine import placement
    mm, mps = _setup(tmp_path, monkeypatch)
    at = lambda st: placement(mm, mps, "fp16", st, 64, 48)   # noqa: E731
    assert at({"op": "model", "model": "w2x-photo"})["where"] == "ne"
    assert at({"op": "resize", "method": "lanczos", "width": 32})["label"].startswith("GPU")   # not timed yet
    assert at({"op": "edi", "method": "dcci", "scale": 2})["where"] == "first"
    for st in ({"op": "edi", "method": "hqx", "scale": 2}, {"op": "edi", "method": "nnedi3", "scale": 2},
               {"op": "compress", "format": "cinepak"}, {"op": "enhance", "mode": "cas"}):
        assert at(st)["label"] == "CPU", st
    assert placement(mm, torch.device("cpu"), "fp16", {"op": "resize", "method": "area", "width": 8}, 64, 48)["label"] == "CPU"


def test_tiles_stitch_to_the_whole_frame():
    """Big frames through a fixed-size network tile by tile: windows of the
    real frame (shifted in at the edges), only their middles kept, so a
    network that looks no further than the overlap gives the whole-frame
    result exactly; frames smaller than a tile are padded and cropped."""
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 3, 7, padding=3, padding_mode="replicate")

    def net(t):
        return torch.nn.functional.interpolate(conv(t), scale_factor=2, mode="nearest")
    calls = []

    def fixed(t):   # like a Core ML model converted at one shape
        assert t.shape[-2:] == (40, 40)
        calls.append(t.shape[0])
        return net(t)
    with torch.no_grad():
        for h, w in ((131, 97), (40, 40), (23, 17)):
            x = torch.rand(2, 3, h, w)
            assert torch.equal(engines.tiled(fixed, x, 2, 40, 4), net(x)), (h, w)
    assert max(calls) <= 16                    # a batch of tiles at a time, never a whole run's
    x = torch.rand(1, 3, 131, 97)
    with torch.no_grad():
        assert torch.equal(engines.tiled(fixed, x, 2, 40, 4, batch=3), net(x))


def test_tiles_speedtest_reports_without_a_mac(monkeypatch):
    """speedtest --tiles, with a stand-in for the Neural Engine (the same
    network in PyTorch): it times both ways, measures how far apart they are
    and says which would win; nothing a pass does changes."""
    from faceloop import speedtest
    from faceloop.sizes import Size
    monkeypatch.setattr(engines, "can_pick", lambda dev: True)
    monkeypatch.setattr(speedtest, "pick_device", lambda _: torch.device("cpu"))
    net = lambda t: torch.nn.functional.interpolate(t, scale_factor=2, mode="nearest")   # noqa: E731

    class Picker:
        def _coreml(self, h, w, **kw):
            return lambda t: net(t) + 1 / 255   # a level off everywhere, like half precision

    class Runner:
        scale, multiple_of, micro, picker = 2, 1, 16, Picker()

        def _call_torch(self, x):
            return net(x)

        def _pad_req(self, x):
            return x, x.shape[-2], x.shape[-1]

    class Info:
        family = "spandrel"

    class MM:
        catalog = {"fake": Info()}

        def is_downloaded(self, m):
            return True

        def get(self, *a):
            return Runner()
    lines = []
    rows = speedtest.tiles(MM(), ["fake"], [Size(150, 110), Size(1200, 1000)], tile=64, frames=2, say=lines.append)
    small, big = rows
    assert small["size"] == "150x110" and small["frames"] == 16            # small frames timed as a pass batches them
    assert abs(small["whole_diff"] - 1) < 0.01 and abs(small["tiles_diff"] - 1) < 0.01
    assert "whole_ms" not in big and big["frames"] == 2                    # over a megapixel: tiles only
    assert all(r["fastest"] in ("GPU", "Neural Engine, whole frames", "Neural Engine, 64px tiles") for r in rows)
    assert any("Fastest:" in m for m in lines)


def test_tiles_speedtest_pulls_what_is_too_slow_and_goes_on(tmp_path, monkeypatch):
    """Over speedsummary.PULL_MS a frame, timed twice: pulled, bigger sizes
    not tried. A GPU that can't (out of memory) stops that model's bigger
    sizes, not the run; frame times are kept for the recipe check."""
    import json

    from faceloop import speedsummary, speedtest
    from faceloop.sizes import Size
    monkeypatch.setattr(engines, "can_pick", lambda dev: True)
    monkeypatch.setattr(speedtest, "pick_device", lambda _: torch.device("cpu"))
    monkeypatch.setattr(speedsummary, "PULL_MS", -1.0)   # everything is over it
    net = lambda t: torch.nn.functional.interpolate(t, scale_factor=2, mode="nearest")   # noqa: E731

    class Picker:
        def _coreml(self, h, w, **kw):
            return net

    class Runner:
        scale, multiple_of, micro, picker = 2, 1, 16, Picker()

        def __init__(self, oom):
            self.oom = oom

        def _call_torch(self, x):
            if self.oom and x.shape[-1] > 100:
                raise RuntimeError("Invalid buffer size: 13.32 GiB")
            return net(x)

        def _pad_req(self, x):
            return x, x.shape[-2], x.shape[-1]

    class Info:
        family = "spandrel"

    class MM:
        weights_dir = tmp_path
        catalog = {"slow": Info(), "oom": Info()}

        def is_downloaded(self, m):
            return True

        def get(self, mid, *a):
            return Runner(mid == "oom")
    lines = []
    sizes = [Size(200, 150), Size(60, 40)]          # out of order: tried smallest first
    rows = speedtest.tiles(MM(), ["slow"], sizes, tile=64, frames=2, say=lines.append)
    assert [r["size"] for r in rows] == ["60x40"] and rows[0]["pulled"]
    assert any(m.startswith("ALERT slow at 60x40") for m in lines) and any("timing it again" in m for m in lines)
    monkeypatch.setattr(speedsummary, "PULL_MS", 1e9)
    lines.clear()
    rows = speedtest.tiles(MM(), ["oom", "slow"], sizes, tile=64, frames=2, say=lines.append)
    oom = [r for r in rows if r["model"] == "oom"]
    assert oom[0]["size"] == "60x40" and "gpu_ms" in oom[0] and oom[1]["gpu"].startswith("couldn't")
    assert any(r["model"] == "slow" for r in rows)                # the run went on
    times = json.loads((tmp_path / "coreml" / "frametimes.json").read_text())
    assert [p for p, *_ in times["model|oom"]] == [60 * 40]


def test_core_ml_preparing_is_watched(tmp_path, monkeypatch):
    """Core ML's first load of a network can take minutes or never finish,
    and can't be interrupted in the same process; build() does it in another
    process, says how long it's been, and stops it at a time limit."""
    import faceloop.models.coreml as cm
    monkeypatch.setattr(cm, "_prepare_child", _slow_child)
    lines = []
    import pytest
    with pytest.raises(TimeoutError, match="over 2 s"):
        cm.build(torch.nn.Conv2d(3, 3, 1), (1, 3, 8, 8), tmp_path / "net.mlpackage", "fp16", "ne",
                 limit=2, say=lines.append)
    assert not (tmp_path / "net.mlpackage.prepared").exists()


def _slow_child(*a):
    import time
    time.sleep(60)


def test_classic_step_badge_after_it_moved(tmp_path, monkeypatch):
    from faceloop.engine import placement
    mm, mps = _setup(tmp_path, monkeypatch)
    st = {"op": "resize", "method": "bicubic", "width": 24}
    p = tmp_path / "coreml" / "engines.json"
    data = json.loads(p.read_text())
    data['step:' + json.dumps(st, sort_keys=True) + '|48x64|src 48x64|loop 48x64|turn 0|encoded|srgb'
         + engines._versions(mps)] = "coreml-ne"
    p.write_text(json.dumps(data))
    assert placement(mm, mps, "fp16", st, 48, 64)["label"] == "Neural Engine"
    assert placement(mm, mps, "fp16", {**st, "method": "lanczos"}, 48, 64)["where"] == "first"


def test_tiles_badge(tmp_path, monkeypatch):
    mm, mps = _setup(tmp_path, monkeypatch)
    p = tmp_path / "coreml" / "engines.json"
    data = json.loads(p.read_text())
    tag = engines._weights_tag(tmp_path / mm.catalog["w2x-photo"].files[0]["path"])
    data[f"w2x-photo:{tag}|1616x2160|fp16|torch.float16" + engines._versions(mps)] = "coreml-tiles"
    p.write_text(json.dumps(data))
    b = engines.planned(mm, mps, "fp16", {"op": "model", "model": "w2x-photo"}, 1616, 2160)
    assert b["label"] == "Neural Engine, tiles" and b["where"] == "ne"


def test_badges_show_the_tests_choice(tmp_path, monkeypatch):
    from faceloop.engine import placement
    mm, mps = _setup(tmp_path, monkeypatch)
    folder = tmp_path / "coreml"
    engines.save_tool_choice(folder, "model|w2x-photo|big", "tiles", mps, "test")
    engines.save_tool_choice(folder, "step|resize|lanczos|grow", "ne", mps, "test")
    b = engines.planned(mm, mps, "fp16", {"op": "model", "model": "w2x-photo"}, 1616, 2160)
    assert b["label"] == "Neural Engine, tiles" and "speed test" in b["why"]
    st = {"op": "resize", "method": "lanczos", "width": 64}
    assert placement(mm, mps, "fp16", st, 32, 24, 64, 48)["label"] == "Neural Engine"
    assert placement(mm, mps, "fp16", st, 64, 48, 32, 24)["where"] == "first"      # shrinking: not tested

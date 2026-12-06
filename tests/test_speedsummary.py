"""A readable summary of the speed tests' reports, with what passes now use,
after each run."""
import json

import pytest
import torch

from faceloop import speedsummary


def _configure_report():
    ways = [{"way": "gpu", "ms": 10.0, "diff": 0.0}, {"way": "ne", "ms": 4.0, "diff": 0.2, "within": True},
            {"way": "ne-w8", "ms": 3.0, "diff": 0.3, "within": True},
            {"way": "ne-w8a8", "ms": 2.0, "diff": 9.0, "within": False}]
    return {
        "engines": [{"model": "w2x-photo", "note": "…", "size": "162x216", "choice": "ne-w8", "ways": ways},
                    {"model": "irn-x2", "note": "irn-x2 on 162x216 frames runs on the Neural Engine"}],
        "tiles": [{"model": "w2x-photo", "size": "1616x2160", "gpu_ms": 1170.0, "tiles_ms": 531.0,
                   "tiles_w8_ms": 400.0, "tiles_diff": 0.2}],
        "neural": [{"label": "bicubic 54->162", "now_ms": 0.085, "ne_ms": 0.049, "values_off": 2.97, "max_off": 1,
                    "result": "Neural Engine as fast or faster: would move"},
                   {"label": "nearest 54->162", "now_ms": 0.086, "ne_ms": 0.05, "values_off": 0.0, "max_off": 0,
                    "result": "Neural Engine as fast or faster: would move"},
                   {"label": "xbr x2 from 162", "now_ms": 0.7, "ne_ms": 8.7, "values_off": 23.2, "max_off": 255,
                    "result": "values too far off: would stay on the GPU"},
                   {"label": "nedi x2 from 162", "result": "doesn't convert: Could not guard on data-dependent expression"},
                   {"label": "hqx x2 from 162", "result": "not PyTorch (the hqx C library)"}],
    }


def test_summary_of_a_configure_run_with_choices():
    choices = {"model|w2x-photo|small": {"choice": "ne-w8"}, "model|w2x-photo|big": {"choice": "tiles"},
               "step|resize|bicubic|grow": {"choice": "ne"}, "step|resize|lanczos|shrink": {"choice": "gpu"}}
    text = speedsummary.summarize(_configure_report(), choices, "configure-mac.json")
    assert "## What passes will use now" in text
    assert "- w2x-photo: Neural Engine, 8-bit weights / Neural Engine tiles" in text
    assert "Tools on the Neural Engine (1): bicubic (grow)" in text and "Tools on the GPU (1): lanczos (shrink)" in text
    assert "**w2x-photo**: Neural Engine, 8-bit weights, 3.3x the GPU" in text
    assert "Neural Engine, 8-bit 2.0 ms (too far off)" in text
    assert "- irn-x2 on 162x216 frames runs on the Neural Engine" in text           # older rows: their notes
    assert "1616x2160: GPU 1170.0 ms, best Neural Engine way tiles 8-bit weights 400.0 ms (2.9x)" in text
    assert "- bicubic 54->162: 1.7x faster, 2.97% of values up to 1 level apart" in text
    assert "- nearest 54->162: 1.7x faster, identical" in text
    assert "values too far off (1): xbr x2 from 162" in text
    assert "Don't convert (1): nedi x2 from 162 (it depends on the picture)" in text
    assert "Not PyTorch (codecs, C filters, ffmpeg) (1): hqx x2 from 162" in text


def test_each_kind_of_report_and_the_files(tmp_path):
    rep = _configure_report()
    for kind in ("engines", "tiles", "neural"):
        p = tmp_path / f"{kind}-mac-1.json"
        p.write_text(json.dumps(rep[kind]))
        md, text = speedsummary.write(p)
        assert md == p.with_suffix(".md") and md.read_text() == text and "# Speed test summary" in text
    assert speedsummary.latest(tmp_path).name.startswith(("engines", "tiles", "neural"))
    assert speedsummary.latest(tmp_path / "none") is None


def test_every_run_ends_with_its_summary(monkeypatch, tmp_path, capsys):
    from faceloop import __main__ as m
    from faceloop import speedtest
    rep = _configure_report()
    monkeypatch.setattr(speedtest, "engines", lambda *a, **k: rep["engines"])
    monkeypatch.setattr(speedtest, "tiles", lambda *a, **k: rep["tiles"])
    monkeypatch.setattr(speedtest, "neural", lambda *a, **k: rep["neural"])
    for flag in ("--engines", "--tiles", "--neural", "--configure"):
        out = tmp_path / f"r{flag}.json"
        assert m.main(["speedtest", flag, "--out", str(out)]) == 0
        printed = capsys.readouterr().out
        assert "# Speed test summary" in printed and out.with_suffix(".md").exists(), flag
    assert m.main(["speedtest", "--summary", str(tmp_path / "r--neural.json")]) == 0
    assert "## Tools that aren't AI" in capsys.readouterr().out


def test_outliers_and_the_gui_flag(tmp_path):
    ways = lambda ne, w8a8, prep=5: [{"way": "gpu", "ms": 90.0, "diff": 0}, {"way": "ne", "ms": ne, "diff": .2, "within": True, "prepare_s": prep},   # noqa: E731
                                     {"way": "ne-w8a8", "ms": w8a8, "diff": 3, "within": True, "prepare_s": 2}]
    rep = {"engines": [{"model": f"m{i}", "size": "162x216", "scale": 2, "choice": "ne", "ways": ways(3.0, 2.0)}
                       for i in range(5)]
                      + [{"model": "slowpoke", "size": "162x216", "scale": 2, "choice": "ne", "ways": ways(40.0, 30.0)},
                         {"model": "x3", "size": "162x216", "scale": 2, "choice": "ne", "ways": ways(5.0, 265.0, 300)},
                         {"model": "big4", "size": "162x216", "scale": 4, "choice": "ne", "ways": ways(22.0, 21.0)},
                         {"model": "compact4", "size": "162x216", "scale": 4, "choice": "ne",
                          "ways": ways(3.8, 3.7) + [{"way": "ne-w8", "ms": 3.3, "diff": 7277.0, "within": False}]}],
           "neural": [{"label": f"t{i}", "size": "162x216", "now_ms": 0.1, "now": "GPU", "key": f"step|resize|t{i}|shrink",
                       "result": "GPU faster: would stay"} for i in range(5)]
                     + [{"label": "icbi x2 from 162", "size": "162x216", "now_ms": 10.7, "now": "GPU",
                         "key": "step|edi|icbi|grow", "result": "doesn't convert: data-dependent"}]}
    items = speedsummary.outliers(rep)
    whats = {o["what"] for o in items}
    assert "slowpoke" in whats and "icbi x2 from 162" in whats
    assert "x3, Neural Engine, 8-bit" in whats                     # 8-bit fell off the Neural Engine
    assert any("took 300 s to prepare" in o["why"] for o in items)
    assert not any(o["what"].startswith("m1") for o in items)
    big4 = next(o for o in items if o["what"] == "big4")           # against the fastest x4, not the median
    assert "compact4" in big4["why"] and "compact4" not in whats
    assert any(o["what"] == "compact4, Neural Engine, 8-bit weights" and o["why"].startswith("broken") for o in items)
    text = speedsummary.summarize(rep, {}, "r.json")
    assert "## Outliers / stupidly slow" in text and "**slowpoke**" in text
    f = tmp_path / "outliers.json"
    speedsummary.save_outliers(f, items, "r.json")
    assert "85x" in speedsummary.flag(f, "step|edi|icbi|grow") or "107x" in speedsummary.flag(f, "step|edi|icbi|grow")
    assert speedsummary.flag(f, "model|slowpoke|small") and speedsummary.flag(f, "model|m1|small") is None


def test_build_page_flags_a_slow_step(tmp_path, monkeypatch):
    import torch

    from faceloop.engine import placement

    class MM:
        weights_dir = tmp_path
    speedsummary.save_outliers(tmp_path / "coreml" / "outliers.json",
                               [{"key": "step|edi|icbi|grow", "what": "icbi", "why": "10.7 ms a frame"}], "t")
    b = placement(MM(), torch.device("cpu"), "fp16", {"op": "edi", "method": "icbi", "scale": 2}, 54, 72, 108, 144)
    assert b["slow"] == "10.7 ms a frame"
    assert "slow" not in placement(MM(), torch.device("cpu"), "fp16", {"op": "edi", "method": "dcci", "scale": 2},
                                   54, 72, 108, 144)


def test_frame_times_estimate_and_pull(tmp_path):
    rep = {"engines": [{"model": "plk", "size": "162x216", "scale": 4, "choice": "ne",
                        "ways": [{"way": "gpu", "ms": 232.0}, {"way": "ne", "ms": 140.0}]}],
           "tiles": [{"model": "big", "size": "1080x1440", "best_ms": 4328.2, "pulled": True, "pulled_ms": 4328.2},
                     {"model": "big", "size": "1616x2160", "pulled": True, "pulled_ms": 9000,
                      "why": "estimated from 1080x1440"}],
           "neural": [{"label": "icbi", "size": "81x108", "now_ms": 10.7, "key": "step|edi|icbi|grow"}]}
    f = tmp_path / "frametimes.json"
    speedsummary.save_frame_times(f, speedsummary.frame_times(rep))
    assert speedsummary.too_slow(f, "model|plk", 162, 216) is None                      # 140 ms, timed
    why = speedsummary.too_slow(f, "model|plk", 540, 720)                             # ~1.6 s, estimated
    assert why and "estimated from 162x216" in why and "over 300 ms" in why
    assert "timed" in speedsummary.too_slow(f, "model|big", 1080, 1440)
    assert speedsummary.too_slow(f, "model|nothing", 1080, 1440) is None
    items = speedsummary.outliers(rep)
    assert any(o["what"] == "big at 1080x1440" and o["why"].startswith("pulled: 4.3 s") for o in items)


def test_a_step_over_300_ms_is_only_a_warning(tmp_path):
    """The Build page's red "slow", with the time; the recipe still checks
    out, so nothing stops it running."""
    from faceloop.engine import check_pattern, placement
    from faceloop.recipe import Recipe
    from faceloop.sizes import Size

    class MM:
        weights_dir = tmp_path
        catalog = {}
    speedsummary.save_frame_times(tmp_path / "coreml" / "frametimes.json",
                                  {"step|edi|icbi|grow": [[81 * 108, 400.0, "81x108"]]})
    step = {"op": "edi", "method": "icbi", "scale": 2}
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 162}],
                          "cycles": {"A": [{"op": "resize", "method": "area", "width": 81}, step]}, "pattern": ["A"],
                          "iterations": 1, "save_every": 1, "finish": []})
    check_pattern(r, Size(810, 1080), MM())                    # no error
    got = placement(MM(), torch.device("cpu"), "fp32", step, 81, 108, 162, 216)
    assert got["slow"] == "400 ms a frame at 81x108 (timed), over 300 ms"

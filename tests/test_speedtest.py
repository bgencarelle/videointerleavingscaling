import torch

from faceloop import speedtest as S


def test_cases_cover_every_kind_and_time_runs():
    cs = S.cases()
    kinds = {c["kind"] for c in cs}
    assert {"resize", "xbr", "edi", "chroma", "video"} <= kinds
    # content-aware and DPID only shrink
    assert not any(c["step"].get("method") in ("dpid", "perceptual", "kopf") and c["size"].width < S.LOOP.width
                   for c in cs)
    rep = S.run(["cpu"], frames=1, only={"chroma"}, say=lambda *_: None, budget=0.01)
    assert rep["results"] and all(r["ok"] and r["out"] == [S.LOOP.width, S.LOOP.height] for r in rep["results"])


def test_test_frames_are_whole_8bit():
    x = S.test_frames(2, S.Size(20, 10))
    assert x.shape == (2, 3, 10, 20) and torch.equal(torch.round(x * 255) / 255, x)


def test_compile_comparison_labels_fused_runs(monkeypatch):
    from faceloop import fuse
    seen = []
    monkeypatch.setattr(S, "time_case", lambda c, dev, frames, ctx, budget: (seen.append(fuse.ENABLED) or
                        {"ok": True, "ms_per_frame": 1.0, "mpx_per_s": 1.0, "out": [1, 1], "runs": 1, "warmup_s": 0}))
    rep = S.run(["cpu"], frames=1, only={"edi", "chroma", "xbr", "resize"}, say=lambda *_: None, compile_too=True)
    devs = {r["device"] for r in rep["results"]}
    assert devs == {"cpu", "cpu+fused"}
    fz = [r for r in rep["results"] if r["device"] == "cpu+fused"]
    assert {r["kind"] for r in fz} == {"edi", "xbr", "resize"}
    assert {r["step"].get("method") for r in fz if r["kind"] == "resize"} == {"dpid"}
    assert not any(r["step"].get("method") in ("mmpx", "scale2x", "hqx", "nnedi3", "dcci") for r in fz)
    assert True in seen and False in seen and fuse.ENABLED is False

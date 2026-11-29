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

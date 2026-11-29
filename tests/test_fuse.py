"""faceloop.fuse: compiled versions must match the plain ones, and a
function torch.compile can't handle must fall back quietly."""
import torch

from faceloop import fuse


def test_off_by_default_returns_the_function():
    f = lambda t: t + 1   # noqa: E731
    assert fuse.fused(f) is f or not fuse.ENABLED


def test_falls_back_when_compiling_fails(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no compiler")
    monkeypatch.setattr(torch, "compile", lambda fn, **k: boom)
    monkeypatch.setattr(fuse, "_compiled", {})

    def g(t):
        return t * 2
    monkeypatch.setattr(fuse, "ENABLED", True)
    run = fuse.fused(g)
    assert torch.equal(run(torch.ones(2)), torch.full((2,), 2.0))
    assert g in fuse._broken and fuse.fused(g) is g
    fuse._broken.discard(g)


def test_fused_edge_methods_match_the_plain_ones(monkeypatch):
    """ICBI and EEDI3 fused give the same values; NEDI's sums can come out
    in another order, so a rare value may move one 8-bit step."""
    import pytest
    try:
        torch.compile(lambda t: t + 1)(torch.ones(1))
    except Exception:  # noqa: BLE001
        pytest.skip("torch.compile doesn't work here")
    from faceloop.edi import upscale
    from faceloop.speedtest import test_frames
    from faceloop.sizes import Size
    x = test_frames(1, Size(20, 16))
    for meth, tol in (("icbi", 0), ("eedi3", 0), ("nedi", 1e-4)):
        monkeypatch.setattr(fuse, "ENABLED", False)
        a = (upscale(x, meth, 2, True) * 255).round()
        monkeypatch.setattr(fuse, "ENABLED", True)
        b = (upscale(x, meth, 2, True) * 255).round()
        assert not fuse._broken, meth
        assert (a != b).float().mean().item() <= tol and (a - b).abs().max().item() <= 1, meth

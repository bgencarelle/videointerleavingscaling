"""faceloop.fuse: compiled versions must match the plain ones, and a
function torch.compile can't handle must fall back quietly."""
import torch

from faceloop import fuse


def test_automatic_only_on_the_mac_gpu_for_the_measured_ones(monkeypatch):
    monkeypatch.setattr(fuse, "ENABLED", None)
    from faceloop.edi import _icbi_round
    from faceloop.retro import scalefx, superxbr
    from faceloop.pixelart import xbr
    mps, cpu = torch.device("mps"), torch.device("cpu")
    assert fuse.wanted(_icbi_round, mps) and fuse.wanted(superxbr, mps)
    assert not fuse.wanted(_icbi_round, cpu) and not fuse.wanted(superxbr, None)
    from faceloop.pixelart import _xbr_blend, _xbr_rules
    assert not fuse.wanted(scalefx, mps) and not fuse.wanted(xbr, mps)
    assert fuse.wanted(_xbr_rules, mps) and fuse.wanted(_xbr_blend, mps)
    f = lambda t: t + 1   # noqa: E731
    assert fuse.fused(f, cpu) is f
    monkeypatch.setattr(fuse, "ENABLED", False)
    assert not fuse.wanted(_icbi_round, mps)
    monkeypatch.setattr(fuse, "ENABLED", True)
    assert fuse.wanted(scalefx, cpu)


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
    assert g in fuse._broken and fuse.fused(g) is g and "no compiler" in fuse.ERRORS["g"]
    fuse._broken.discard(g)
    fuse.ERRORS.pop("g", None)


def test_fused_edge_methods_match_the_plain_ones(monkeypatch):
    """ICBI, Super-xBR and 2xSaI fused give the same values; NEDI's sums can come out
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
    for meth, tol in (("icbi", 0), ("nedi", 1e-4), ("superxbr", 0), ("2xsai", 0)):
        monkeypatch.setattr(fuse, "ENABLED", False)
        a = (upscale(x, meth, 2, True) * 255).round()
        monkeypatch.setattr(fuse, "ENABLED", True)
        b = (upscale(x, meth, 2, True) * 255).round()
        assert not fuse._broken, meth
        assert (a != b).float().mean().item() <= tol and (a - b).abs().max().item() <= 1, meth


def test_fused_xbr_and_dpid_match(monkeypatch):
    import pytest
    try:
        torch.compile(lambda t: t + 1)(torch.ones(1))
    except Exception:  # noqa: BLE001
        pytest.skip("torch.compile doesn't work here")
    from faceloop.dpid import dpid
    from faceloop.pixelart import xbr
    from faceloop.speedtest import test_frames
    from faceloop.sizes import Size
    from faceloop.engine import StepContext, apply_step
    from faceloop.colour import Transfer
    from faceloop.kernels import KernelResizer
    x = test_frames(1, Size(24, 18))
    ctx = StepContext(src=Size(24, 18), transfer=Transfer(), light="linear", rounding="srgb",
                      resizer=KernelResizer(), models=None, loop=Size(24, 18))
    out = {}
    for on in (False, True):
        monkeypatch.setattr(fuse, "ENABLED", on)
        out[on] = (apply_step(x, {"op": "xbr", "scale": 2}, ctx), dpid(x, 8, 6))
    assert not fuse._broken
    assert torch.equal(out[False][0], out[True][0])
    assert ((out[False][1] - out[True][1]).abs().max() * 255).item() < 0.01

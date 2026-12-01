"""Every image model can be converted for the Neural Engine (whether it then
runs there is timed on the Mac; see models/engines.py). Conversion itself
works anywhere coremltools installs, so it's checked here."""
import copy
import warnings

import pytest
import torch

ct = pytest.importorskip("coremltools")

from faceloop.models import ModelManager
from faceloop.models.coreml import _traceable, convert

MM = ModelManager("weights")


@pytest.mark.parametrize("mid", ["w2x-photo", "w2x-cunet", "rcugan-x2", "rcugan-x3", "rcugan-x4", "realesrgan-x2plus",
                                 "span-pix-x4", "span-multijpg-x2", "realplksr-webphoto-x4", "realplksr-nomos2-x4"])
def test_converts(mid, tmp_path):
    if not MM.is_downloaded(mid):
        pytest.skip(f"{mid} not downloaded")
    r = MM.get(mid, torch.device("cpu"))
    xp = r._pad_req(torch.rand(1, 3, 40, 32))[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert convert(copy.deepcopy(r.module), tuple(xp.shape), tmp_path / "m.mlpackage", "fp16").exists()


def test_unshuffled_esrgan_is_the_same_network():
    if not MM.is_downloaded("realesrgan-x2plus"):
        pytest.skip("realesrgan-x2plus not downloaded")
    m = copy.deepcopy(MM.get("realesrgan-x2plus", torch.device("cpu")).module).float().eval()
    for shape in ((1, 3, 20, 16), (1, 3, 21, 17)):
        x = torch.rand(shape)
        with torch.no_grad():
            assert torch.equal(m(x), _traceable(m)(x))


def _vsr():
    if not MM.is_downloaded("basicvsr-reds4"):
        pytest.skip("basicvsr-reds4 not downloaded")
    return MM.get_vsr("basicvsr-reds4", torch.device("cpu"))


def test_basicvsr_parts_convert(tmp_path):
    """The chains and the reconstruction convert; the flow stays in PyTorch."""
    from faceloop.models.basicvsr import ReconstructNet
    net = copy.deepcopy(_vsr()).float().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, (mod, cin) in {"b": (net.backward_resblocks, 67), "r": (ReconstructNet(net), 131)}.items():
            assert convert(copy.deepcopy(mod), (1, cin, 24, 20), tmp_path / f"{k}.mlpackage", "fp16").exists()


def test_basicvsr_with_parts_swapped_in_is_the_same(monkeypatch, tmp_path):
    """With the parts run elsewhere (here: the same layers, standing in for
    Core ML) BasicVSR gives the same frames; and the picker keeps PyTorch
    when the other engine isn't faster, remembering that."""
    from faceloop.models import engines
    from faceloop.models.basicvsr import ReconstructNet, run_vsr
    net = copy.deepcopy(_vsr()).float().eval()
    x = torch.rand(3, 3, 24, 20)
    ref = run_vsr(net, x, [f"f{i}.png" for i in range(3)], memory=3)
    net.engine = {"b": net.backward_resblocks, "f": net.forward_resblocks, "r": ReconstructNet(net)}
    swapped = run_vsr(net, x, [f"f{i}.png" for i in range(3)], memory=3)
    net.engine = None
    assert torch.allclose(ref, swapped, atol=1e-6)
    p = engines.VSRPicker(net, "basicvsr-reds4", tmp_path / "w.pth", tmp_path)
    monkeypatch.setattr(p, "_coreml", lambda h, w: {"b": net.backward_resblocks, "f": net.forward_resblocks,
                                                    "r": ReconstructNet(net)})
    net.picker = p
    out = run_vsr(net, x, [f"f{i}.png" for i in range(3)], memory=3)
    assert torch.allclose(out, ref, atol=1e-6)
    assert p.chosen[(24, 20)] is None or isinstance(p.chosen[(24, 20)], dict)
    assert any("basicvsr-reds4 on 20x24" in n for n in net.notes)
    assert (tmp_path / "engines.json").exists()


def test_dysample_with_plain_sizes_is_the_same_network():
    if not MM.is_downloaded("realplksr-nomos2-x4"):
        pytest.skip("realplksr-nomos2-x4 not downloaded")
    m = copy.deepcopy(MM.get("realplksr-nomos2-x4", torch.device("cpu")).module).float().eval()
    x = torch.rand(1, 3, 20, 16)
    with torch.no_grad():
        assert torch.equal(m(x), _traceable(copy.deepcopy(m))(x))


@pytest.mark.parametrize("mid", ["sain-x2-jpeg", "sain-x4-jpeg"])
def test_sain_converts(mid, tmp_path):
    from faceloop.models.irn import _Down, _Up
    if not MM.is_downloaded(mid):
        pytest.skip(f"{mid} not downloaded")
    m = MM.get_irn(mid, torch.device("cpu"))
    s = m.scale
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert convert(_Down(copy.deepcopy(m.net)), (1, 3, 8 * s, 6 * s), tmp_path / "d.mlpackage", "fp16").exists()
        assert convert(_Up(copy.deepcopy(m.net), s, 8, 6, m.z), (1, 3, 8, 6), tmp_path / "u.mlpackage", "fp16").exists()

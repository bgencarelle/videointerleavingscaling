"""SCUNet and FBCNN, the x1 cleanup models: noise and JPEG out, size kept."""
import io

import numpy as np
import pytest
import torch
from PIL import Image

from faceloop.models import ModelManager, default_weights_dir
from faceloop.recipe import Recipe


def test_in_a_recipe():
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "pattern": ["A"], "iterations": 2,
            "save_every": 2, "finish": []}
    r = Recipe.from_dict({**base, "cycles": {"A": [{"op": "model", "model": "fbcnn"},
                                                   {"op": "model", "model": "scunet-real-gan"}]}})
    mm = ModelManager(default_weights_dir())
    r.validate(set(mm.catalog))
    assert {"fbcnn", "scunet-real-gan"} <= r.model_ids()
    assert mm.catalog["fbcnn"].scale == 1 and mm.catalog["scunet-real"].scale == 1
    assert "scunet-real-gan" in mm.gan_ids() and "fbcnn" not in mm.gan_ids()


def _scene():
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    img = np.stack([0.5 + 0.3 * np.sin(xx / 9 + yy / 23), 0.5 + 0.3 * np.cos(yy / 11),
                    0.5 + 0.2 * np.sin((xx - yy) / 15)], -1)
    img[40:90, 30:100] = [0.9, 0.3, 0.2]   # a hard-edged block
    return torch.from_numpy(img).permute(2, 0, 1)[None]


def _psnr(a, b):
    return float(-10 * torch.log10(((a.clamp(0, 1) - b) ** 2).mean()))


def _get(mid):
    mm = ModelManager(default_weights_dir())
    if not mm.is_downloaded(mid):
        pytest.skip(f"{mid} weights not downloaded")
    return mm.get(mid, torch.device("cpu"))


def test_scunet_removes_noise():
    t = _scene()
    noisy = (t + torch.from_numpy(np.random.default_rng(0).normal(0, 20 / 255, t.shape)).float()).clamp(0, 1)
    y = _get("scunet-real")(noisy)
    assert y.shape == t.shape
    assert _psnr(y, t) > _psnr(noisy, t) + 3


def test_fbcnn_removes_jpeg_damage():
    t = _scene()
    buf = io.BytesIO()
    Image.fromarray((t[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(buf, "JPEG", quality=10)
    jp = torch.from_numpy(np.array(Image.open(buf))).permute(2, 0, 1)[None].float() / 255
    y = _get("fbcnn")(jp)
    assert y.shape == t.shape
    assert _psnr(y, t) > _psnr(jp, t) + 1

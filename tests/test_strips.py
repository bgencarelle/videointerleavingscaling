"""Big edge / pixel-art upscales in strips, and the lead-in's size rules."""
import pytest
import torch

import faceloop.engine as E
from faceloop.edi import METHODS, SCALES, upscale
from faceloop.recipe import Recipe, RecipeError
from faceloop.sizes import Size


def _strip_budget(monkeypatch, kind, h, w, sc, rows=24):
    per_row = w * sc * sc * 3 * 4 * E.WORK_COPIES[kind]
    monkeypatch.setattr(E, "PIECE_BUDGET", per_row * (rows + 2 * E.EDI_MARGIN))


@pytest.mark.parametrize("method", [m for m in METHODS if "edi_" + m not in E.NO_STRIPS])
def test_strips_give_the_same_picture(monkeypatch, method):
    torch.manual_seed(0)
    x = torch.rand(2, 3, 150, 40)
    sc = SCALES[method][0]
    whole = upscale(x, method, sc).clamp(0, 1)
    _strip_budget(monkeypatch, "edi_" + method, 150, 40, sc)
    calls = []
    fn = lambda p: (calls.append(p.shape[-2]), upscale(p, method, sc).clamp(0, 1))[1]  # noqa: E731
    got = E._edi_pieces(fn, x, sc, "edi_" + method)
    assert max(calls) < 150 and len(calls) > 2           # it really ran in strips
    assert torch.allclose(got, whole, atol=1e-6, rtol=0)   # float rounding at most (matmul blocking)


def test_x8_in_strips():
    torch.manual_seed(1)
    x = torch.rand(1, 3, 120, 24)
    whole = upscale(x, "dcci", 8)
    old = E.PIECE_BUDGET
    try:
        E.PIECE_BUDGET = 24 * 64 * 12 * E.WORK_COPIES["edi_dcci"] * (20 + 2 * E.EDI_MARGIN)
        got = E._edi_pieces(lambda p: upscale(p, "dcci", 8), x, 8, "edi_dcci")
    finally:
        E.PIECE_BUDGET = old
    assert torch.allclose(got, whole, atol=1e-6, rtol=0)


@pytest.mark.parametrize("method", ["eedi2", "eedi3"])
def test_column_methods_keep_whole_frames(monkeypatch, method):
    x = torch.rand(1, 3, 150, 40)
    _strip_budget(monkeypatch, "edi_" + method, 150, 40, 2)
    seen = []
    E._edi_pieces(lambda p: (seen.append(p.shape[-2]), torch.zeros(1, 3, p.shape[-2] * 2, 80))[1], x, 2, "edi_" + method)
    assert seen == [150]


def _recipe(lead_scale):
    return Recipe.from_dict({"lead_in": [{"op": "edi", "method": "dcci", "scale": lead_scale, "width": 405}],
                             "cycles": {"A": [{"op": "model", "model": "swinir-classical-x4", "width": 162}],
                                        "B": [{"op": "resize", "method": "wavelet97", "width": 81}]},
                             "pattern": ["A", "B", "A", "B", "A"], "iterations": 40, "save_every": 1, "finish": []})


def test_lead_in_may_grow_past_16x_when_memory_allows(monkeypatch):
    monkeypatch.setattr(E, "total_ram_bytes", lambda: 16 * 1024 ** 3)
    E.check_pattern(_recipe(8), Size(810, 1080))          # x8 = 64x the pixels, once: fine
    monkeypatch.setattr(E, "total_ram_bytes", lambda: 4 * 1024 ** 3)
    with pytest.raises(RecipeError, match="lead-in makes frames 8.0x"):
        E.check_pattern(_recipe(8), Size(810, 1080))


def test_the_loop_rule_still_holds():
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 810}],
                          "cycles": {"A": [{"op": "edi", "method": "dcci", "scale": 8, "width": None},
                                           {"op": "resize", "method": "area", "width": "loop"}]},
                          "pattern": ["A"], "iterations": 2, "save_every": 1, "finish": []})
    with pytest.raises(RecipeError, match="inside the loop"):
        E.check_pattern(r, Size(810, 1080))

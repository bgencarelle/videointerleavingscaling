import math

import pytest
import torch

from faceloop.kernels import EWA, METHODS, SEPARABLE, KernelResizer, _FILTERS, ewa_plan, weights_1d
from faceloop.recipe import Recipe, RecipeError


@pytest.mark.parametrize("name", sorted(_FILTERS))
def test_filters_are_continuous_and_vanish_at_their_edge(name):
    f, sup = _FILTERS[name]
    for t in [k for k in (1.0, 2.0, 3.0, 4.0) if k < sup]:
        assert abs(f(t - 1e-7) - f(t + 1e-7)) < 1e-5
    assert abs(f(sup - 1e-9)) < 1e-6 and f(sup + 1e-6) == 0.0


@pytest.mark.parametrize("name", SEPARABLE)
def test_rows_sum_to_one(name):
    for n_in, n_out in ((40, 13), (13, 40), (64, 64)):
        W = weights_1d(n_in, n_out, name)
        assert torch.allclose(W.sum(1), torch.ones(n_out, dtype=torch.float64))


@pytest.mark.parametrize("name", ["mitchell", "bspline", "lanczos4"])
def test_linear_ramps_survive_enlarging(name):
    x = torch.arange(32, dtype=torch.float32).view(1, 1, 1, 32).expand(1, 3, 4, 32) / 64
    y = KernelResizer().resize(x, 96, 4, name)
    want = ((torch.arange(96) + 0.5) / 3 - 0.5) / 64
    assert (y[0, 0, 0, 12:-12] - want[12:-12]).abs().max() < (2e-3 if name == "lanczos4" else 1e-5)


@pytest.mark.parametrize("name", EWA)
def test_ewa_keeps_flat_colour_and_is_round(name):
    kr = KernelResizer()
    c = torch.full((2, 3, 30, 40), 0.42)
    for w, h in ((20, 15), (80, 60), (13, 9)):
        assert torch.allclose(kr.resize(c, w, h, name), torch.full((2, 3, h, w), 0.42), atol=1e-5)
    # a single dot comes out round: same spread along x and y
    dot = torch.zeros(1, 1, 21, 21)
    dot[..., 10, 10] = 1
    y = kr.resize(dot, 63, 63, name)[0, 0]
    assert torch.allclose(y, y.t(), atol=1e-6)
    iy, ix, wgt = ewa_plan(30, 40, 15, 20, name)
    assert torch.allclose(wgt.sum((-1, -2)), torch.ones(15, 20, dtype=wgt.dtype))


def test_recipe_knows_the_new_kernels():
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "pattern": ["A"], "iterations": 1,
            "save_every": 1, "finish": []}
    for m in METHODS:
        r = Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", "method": m, "width": 16}]}})
        assert r.slug()
    r = Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", "method": "gaussian", "width": 16, "sigma": 1.2}]}})
    assert "gauss1.2" in r.slug()
    with pytest.raises(RecipeError):
        Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", "method": "bicubic", "width": 16, "sigma": 1}]}})
    with pytest.raises(RecipeError):
        Recipe.from_dict({**base, "cycles": {"A": [{"op": "resize", "method": "ewa_lanczos", "width": 16,
                                                      "fixed_point": True}]}})


def test_fit_shrink_undoes_its_enlarge():
    """fit_X shrinks so that X enlarges back as close as can be: a shrink /
    enlarge loop loses nothing after its first cycle, where an area shrink
    keeps wearing the picture down."""
    import torch
    from faceloop.kernels import KernelResizer, fit_weights, weights_1d
    g = torch.Generator().manual_seed(3)
    x = torch.rand(2, 3, 48, 64, generator=g)
    x[..., 10:30, 20:40] = 1.0                                         # hard edges too
    R = KernelResizer()
    q = lambda t: (t.clamp(0, 1) * 255).round() / 255                  # noqa: E731
    for fit, up in (("fit_bicubic", "bicubic"), ("fit_lanczos", "lanczos")):
        D, U = fit_weights(64, 25, up), weights_1d(25, 64, up)
        assert torch.allclose(D @ U, torch.eye(25, dtype=torch.float64), atol=2e-3)   # shrink after enlarge: unchanged
        assert torch.allclose(D.sum(1), torch.ones(25, dtype=torch.float64))
        errs = {}
        for down in (fit, "area"):
            y, out = x, []
            for _ in range(10):
                y = q(R.resize(q(R.resize(y, 32, 24, down)), 64, 48, up))
                out.append(float(((y - x) ** 2).mean()))
            errs[down] = out
        assert errs[fit][-1] < errs[fit][0] * 1.05                     # no wear after the first cycle
        assert errs["area"][-1] > errs["area"][0] * 1.1
        assert errs[fit][0] < errs["area"][0]                          # and closer from the start
    flat = torch.full((1, 3, 40, 50), 0.37)
    assert (R.resize(flat, 17, 13, "fit_lanczos") - 0.37).abs().max() < 1e-6
    assert R.resize(x, 100, 80, "fit_bicubic").equal(R.resize(x, 100, 80, "bicubic"))   # enlarging: the filter itself


def test_fit_in_a_recipe():
    import pytest
    from faceloop.recipe import Recipe, RecipeError, _step_slug
    base = {"lead_in": [{"op": "resize", "method": "fit_bicubic", "width": 64}],
            "cycles": {"A": [{"op": "resize", "method": "fit_bicubic", "width": 32, "antiring": 0.5},
                             {"op": "resize", "method": "bicubic", "width": "loop"}]},
            "pattern": ["A"], "iterations": 2, "save_every": 2, "finish": []}
    Recipe.from_dict(base)
    assert _step_slug({"op": "resize", "method": "fit_lanczos", "width": 32}).startswith("fitlanc")
    with pytest.raises(RecipeError):
        Recipe.from_dict({**base, "lead_in": [{"op": "resize", "method": "fit_bicubic", "width": 64, "fixed_point": True}]})


def test_removed_face_step_is_dropped():
    from faceloop.recipe import Recipe
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "area", "width": 32}], "pattern": ["A"],
                          "iterations": 2, "save_every": 2, "finish": [],
                          "cycles": {"A": [{"op": "face", "model": "gfpgan"}, {"op": "resize", "method": "area", "width": 16}]}})
    assert [s["op"] for s in r.cycles["A"]] == ["resize"]

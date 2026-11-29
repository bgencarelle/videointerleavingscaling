"""Colour hold: AI steps can't drift the colour across cycles, but keep the
detail they add."""
import torch

from faceloop.colour import Transfer
from faceloop.engine import StepContext, apply_step
from faceloop.kernels import KernelResizer
from faceloop.recipe import Recipe
from faceloop.sizes import Size


class _Models:
    """A fake x2 'model': darkens by 3/255, tints pink, and adds a fine
    checker pattern (its 'detail')."""
    def get(self, mid, device, precision):
        def run(x):
            y = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
            checker = ((torch.arange(y.shape[-1]) + torch.arange(y.shape[-2])[:, None]) % 2).float() * 0.04 - 0.02
            return y - 3 / 255 + torch.tensor([0.02, -0.02, 0.02]).view(1, 3, 1, 1) + checker
        return run


def _ctx(light, hold):
    return StepContext(src=Size(32, 24), transfer=Transfer(), light=light, rounding="srgb",
                       resizer=KernelResizer(), models=_Models(), loop=Size(32, 24), colour_hold=hold)


def test_hold_keeps_colour_and_detail():
    torch.manual_seed(0)
    x = (torch.rand(1, 3, 24, 32) * 0.6 + 0.2)
    for light in ("encoded", "linear"):
        off = apply_step(x, {"op": "model", "model": "fake"}, _ctx(light, False))
        on = apply_step(x, {"op": "model", "model": "fake"}, _ctx(light, True))
        tr = Transfer()
        m = (lambda t: t.mean((0, 2, 3))) if light == "encoded" else (lambda t: tr.decode(t).mean((0, 2, 3)))
        assert (m(off) - m(x)).abs().max() > 0.015          # the fake model drifts ...
        assert (m(on) - m(x)).abs().max() < 0.004           # ... the hold takes it out
        checker = lambda t: (t[..., ::2, ::2] - t[..., ::2, 1::2]).mean().abs()
        assert checker(on) > 0.6 * checker(off)            # its fine detail stays


def test_hold_is_part_of_the_recipe_code_only_with_ai_steps():
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "pattern": ["A"], "iterations": 1,
            "save_every": 1, "finish": []}
    plain = {**base, "cycles": {"A": [{"op": "resize", "method": "area", "width": 16}]}}
    ai = {**base, "cycles": {"A": [{"op": "model", "model": "w2x-photo"}]}}
    assert Recipe.from_dict(plain).code() == Recipe.from_dict({**plain, "colour_hold": False}).code()
    on, off = Recipe.from_dict(ai), Recipe.from_dict({**ai, "colour_hold": False})
    assert on.code() != off.code() and on.colour_hold and not off.colour_hold
    assert "drift" in off.slug() and "drift" not in on.slug()
    assert Recipe.from_dict(on.to_dict()).colour_hold is True

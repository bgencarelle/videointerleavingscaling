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
                       resizer=KernelResizer(), models=_Models(), loop=Size(32, 24), colour_hold=hold, cycle=1)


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


def test_no_hold_outside_cycles():
    """The lead-in and finish run once: nothing piles up, so no hold (and
    no extra copies of what can be very big frames)."""
    x = torch.rand(1, 3, 24, 32) * 0.6 + 0.2
    ctx = _ctx("encoded", True)
    ctx.cycle = 0
    plain = _Models().get("fake", None, None)(x).clamp(0, 1)
    from faceloop.colour import quantize
    assert torch.equal(apply_step(x, {"op": "model", "model": "fake"}, ctx), quantize(plain, "srgb", ctx.transfer))


def test_log_spells_out_the_recipe_and_warns_about_a_huge_finish():
    from faceloop.engine import describe_plan, finish_warning
    from faceloop.models import ModelManager
    mm = ModelManager()
    r = Recipe.from_dict({"lead_in": [{"op": "resize", "method": "bicubic", "width": 101}],
                          "cycles": {"A": [{"op": "model", "model": "realesr-animevideov3"}, {"op": "xbr", "scale": 2}]},
                          "pattern": ["A"], "iterations": 100, "save_every": 25,
                          "finish": [{"op": "model", "model": "rcugan-x4-dn3"}, {"op": "model", "model": "realesr-animevideov3"}]})
    text = "\n".join(describe_plan(r, Size(810, 1080), mm))
    assert "resize bicubic -> 101x135" in text and "realesr-animevideov3 x4 -> 404x540" in text
    assert "xBR x2 -> 808x1080" in text and "12928x17280" in text and "resize area -> 810x1080" in text
    assert "added automatically" in text and "AI colour hold on" in text
    assert "12928x17280" in (finish_warning(r, Size(810, 1080), mm) or "")
    small = Recipe.from_dict({**r.to_dict(), "finish": []})
    assert finish_warning(small, Size(810, 1080), mm) is None


def test_big_frames_convert_in_bands_with_the_same_values(monkeypatch):
    """Per-pixel colour maths on huge frames runs a band of rows at a time
    (a finish at 12928x17280 ran out of memory otherwise); same values."""
    import faceloop.colour as C
    from faceloop.colour import quantize
    torch.manual_seed(1)
    tr = Transfer()
    x = torch.rand(2, 3, 301, 177)
    ref = [tr.decode(x), tr.encode(x), tr.decode8(x), quantize(x, "linear", tr), quantize(x, "srgb", tr)]
    monkeypatch.setattr(C, "BAND_ELEMS", 5000)
    got = [tr.decode(x), tr.encode(x), tr.decode8(x), quantize(x, "linear", tr), quantize(x, "srgb", tr)]
    # the curves themselves can differ in the last float bit (the CPU's vector
    # maths treats a block's leftover elements differently); 8-bit results can't
    assert all((a - b).abs().max() < 3e-7 for a, b in zip(ref[:2], got[:2]))
    assert all(torch.equal(a, b) for a, b in zip(ref[2:], got[2:]))

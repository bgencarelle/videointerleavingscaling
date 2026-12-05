"""Colour hold, chosen by hold_method: the old style (block averages after
every step, engine.hold_colour, the default), curves (each cycle's tones
pulled toward the lead-in's by at most a few levels, hold.py), grey (one gain
per channel back to the lead-in's averages), ffmpeg grayworld, or off. Drift
can't pile up, while what the step really does, and its detail, stay."""
import numpy as np
import torch

from faceloop.colour import Transfer
from faceloop.engine import StepContext, apply_step, run_cycle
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


def _ctx(light, hold, source=None, method=None):
    """hold: the curves window (0: off), unless method names another hold."""
    method = method or ("curves" if hold else "off")
    c = StepContext(src=Size(32, 24), transfer=Transfer(), light=light, rounding="srgb",
                    resizer=KernelResizer(), models=_Models(), loop=Size(32, 24), colour_hold=hold or 3,
                    hold_method=method, cycle=1)
    if source is not None:   # each frame's reference, as run_pass reads them after the lead-in
        from faceloop.hold import reference
        read = reference(method)
        if read is not None:
            c.marks = np.stack([read(f) for f in _u8(source)])
    return c


def _u8(t):
    return (t.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def test_hold_pulls_at_most_its_window_and_keeps_detail():
    """The fake model pushes 3 to 8 levels a pass. A 3-level window takes 3
    of it off, a 12-level one all of it; the fine checker (its 'detail')
    stays either way."""
    torch.manual_seed(0)
    x = ((torch.rand(1, 3, 24, 32) * 0.6 + 0.2) * 255).round() / 255
    m = lambda t: t.mean((0, 2, 3)) * 255   # noqa: E731
    step = [{"op": "model", "model": "fake"}, {"op": "resize", "method": "nearest", "width": "loop"}]
    off = run_cycle(x, step, _ctx("encoded", 0, x))
    three = run_cycle(x, step, _ctx("encoded", 3, x))
    twelve = run_cycle(x, step, _ctx("encoded", 12, x))
    push = (m(off) - m(x)).abs()
    c = int(push.argmax())                                       # the channel it pushes most (green)
    assert push[c] > 4
    assert (m(three) - m(x)).abs()[c] < push[c] - 2             # pulled back by about the window
    assert (m(twelve) - m(x)).abs().max() < 1.2                 # all of it
    checker = lambda t: (t[..., ::2, ::2] - t[..., ::2, 1::2]).mean().abs()   # noqa: E731
    assert checker(twelve) > 0.6 * checker(off)


def test_hold_is_ffmpegs_curves():
    """The pixels are ffmpeg's: a monotone curve per channel, so a value's
    order never changes and nothing moves."""
    from faceloop.hold import marks, pull
    rng = np.random.default_rng(1)
    a = rng.integers(20, 230, (40, 30, 3), dtype=np.uint8)
    ref = marks(a) + np.array([[6.0], [-6.0], [2.0]])
    y = pull(a, ref, 3)
    for c in range(3):
        order = np.argsort(a[..., c].ravel(), kind="stable")
        assert (np.diff(y[..., c].ravel()[order].astype(int)) >= 0).all()      # monotone
    moved = marks(y) - marks(a)
    assert np.abs(moved).max() <= 3 + 1.2 and moved[0].mean() > 1.5 and moved[1].mean() < -1.5   # within the window (and a level's rounding)
    assert pull(a, marks(a), 3) is a                                             # nothing to pull: untouched


def test_hold_is_part_of_the_recipe_code():
    base = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "pattern": ["A"], "iterations": 1,
            "save_every": 1, "finish": []}
    turns = {**base, "cycles": {"A": [{"op": "rotate", "angle": 180}]}}
    ai = {**base, "cycles": {"A": [{"op": "model", "model": "w2x-photo"}]}}
    plain = {**base, "cycles": {"A": [{"op": "resize", "method": "area", "width": 16}]}}
    assert Recipe.from_dict(turns).code() == Recipe.from_dict({**turns, "hold_method": "off"}).code()
    assert Recipe.from_dict(plain).code() != Recipe.from_dict({**plain, "hold_method": "off"}).code()
    on = Recipe.from_dict(ai)
    assert on.hold_method == "classic" and on.colour_hold == 3                         # the default: the old style
    assert on.pixel_identity()["colour_hold"] is True                                       # as it always was: same folder codes
    assert Recipe.from_dict({**ai, "colour_hold": True}).code() == on.code()          # older recipes: true was the old style
    off = Recipe.from_dict({**ai, "colour_hold": False})
    assert off.hold_method == "off" and off.code() != on.code() and "drift" in off.slug()
    assert Recipe.from_dict({**ai, "colour_hold": 0}).hold_method == "off"
    six = Recipe.from_dict({**ai, "colour_hold": 6})                                  # saved with a curves window
    assert six.hold_method == "curves" and six.colour_hold == 6 and "curves6" in six.slug()
    codes = {on.code(), off.code(), six.code()}
    for m in ("curves", "grey", "grayworld"):
        r = Recipe.from_dict({**ai, "hold_method": m})
        assert m in r.slug() and r.code() not in codes
        codes.add(r.code())
        assert Recipe.from_dict(r.to_dict()).code() == r.code()
    assert "curves" not in on.slug() and "drift" not in on.slug()
    import pytest
    from faceloop.recipe import RecipeError
    for bad in (33, 0, -1, 2.5, "3"):
        with pytest.raises(RecipeError):
            r = Recipe.from_dict({**ai, "hold_method": "curves"})
            r.colour_hold = bad
            r.validate()
    with pytest.raises(RecipeError):
        Recipe.from_dict({**ai, "hold_method": "auto"}).validate()


def test_old_style_holds_every_step():
    """The old style puts each step's block averages back to its input's,
    after every step (not once per cycle), and leaves the colour steps and
    the lead-in alone."""
    torch.manual_seed(4)
    x = ((torch.rand(1, 3, 24, 32) * 0.6 + 0.2) * 255).round() / 255
    m = lambda t: t.mean((0, 2, 3)) * 255   # noqa: E731
    ctx = _ctx("encoded", 0, method="classic")
    held = apply_step(x, {"op": "model", "model": "fake"}, ctx)           # a step alone: held
    off = apply_step(x, {"op": "model", "model": "fake"}, _ctx("encoded", 0))
    assert (m(off) - m(x)).abs().max() > 4 and (m(held) - m(x)).abs().max() < 0.6
    checker = lambda t: (t[..., ::2, ::2] - t[..., ::2, 1::2]).mean().abs()   # noqa: E731
    assert checker(held) > 0.6 * checker(off)                                # the detail stays
    pal = {"op": "compress", "format": "rgb16"}
    assert torch.equal(apply_step(x, pal, ctx), apply_step(x, pal, _ctx("encoded", 0)))
    ctx.cycle = 0
    assert torch.equal(apply_step(x, {"op": "model", "model": "fake"}, ctx), off)


def test_grey_balance_brings_the_averages_back():
    """grey: one gain per channel (ffmpeg's colorchannelmixer) back to each
    frame's averages as the lead-in left them; the checker detail stays."""
    torch.manual_seed(5)
    x = ((torch.rand(1, 3, 24, 32) * 0.6 + 0.2) * 255).round() / 255
    m = lambda t: t.mean((0, 2, 3)) * 255   # noqa: E731
    step = [{"op": "model", "model": "fake"}, {"op": "resize", "method": "nearest", "width": "loop"}]
    off = run_cycle(x, step, _ctx("encoded", 0, x))
    grey = run_cycle(x, step, _ctx("encoded", 0, x, method="grey"))
    assert (m(off) - m(x)).abs().max() > 4 and (m(grey) - m(x)).abs().max() < 0.8
    from faceloop.hold import balance, means
    a = _u8(x)[0]
    assert balance(a, means(a)) is a                                         # nothing to balance: untouched


def test_grayworld_is_ffmpegs():
    """grayworld: ffmpeg's filter as it is, at the end of the cycle: a
    pink frame comes out with its average colour nearer neutral."""
    from faceloop import ffilter
    from faceloop.hold import grayworld
    torch.manual_seed(6)
    x = ((torch.rand(1, 3, 24, 32) * 0.4 + 0.3) * 255).round() / 255
    x[:, 1] *= 0.7                                                             # pink
    y = run_cycle(x, [{"op": "resize", "method": "nearest", "width": "loop"}], _ctx("encoded", 0, method="grayworld"))
    assert np.array_equal(_u8(y)[0], grayworld(_u8(x)[0]))
    spread = lambda t: float(np.ptp(_u8(t)[0].reshape(-1, 3).mean(0)))   # noqa: E731
    assert spread(y) < spread(x) / 2
    assert ffilter.available("grayworld")


def test_no_hold_outside_cycles():
    """The lead-in and finish run once: nothing piles up, so no hold (and
    no extra copies of what can be very big frames)."""
    x = torch.rand(1, 3, 24, 32) * 0.6 + 0.2
    ctx = _ctx("encoded", 3)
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
    assert "added automatically" in text and "colour hold: old style" in text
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


def test_hold_keeps_sub_level_drift_from_piling_up():
    """hq2x darkens about 0.37 of 255 a pass, less than rounding shows on
    any one pixel; held against the source frame, 30 cycles stay put.
    Chroma subsampling, which rounding pulls back by itself, isn't pushed
    off either."""
    from faceloop.engine import apply_step
    g = torch.Generator().manual_seed(0)
    x0 = ((torch.rand(1, 3, 40, 30, generator=g) * 0.5 + 0.25) * 255).round() / 255
    x0[..., 10:30, 8:22] = 0.85
    for steps in ([{"op": "edi", "method": "hqx", "scale": 2}, {"op": "resize", "method": "area", "width": "loop"}],
                  [{"op": "chroma", "mode": "420"}]):
        drift = {}
        for hold in (3, 0):
            ctx = _ctx("encoded", hold, x0)
            ctx.loop = Size(30, 40)
            y = x0
            for c in range(30):
                ctx.cycle = c + 1
                y = run_cycle(y, steps, ctx)
            drift[hold] = (y - x0).mean((0, 2, 3)).abs().max().item() * 255
        # hq2x's drift is held; chroma subsampling really narrows the colours, and the
        # pull toward the source's spread settles within the window, not at zero
        assert drift[3] < (0.8 if steps[0]["op"] == "edi" else 2.0), (steps, drift)


def test_lead_in_is_not_held():
    """The lead-in runs once on source-size frames: no hold there, even
    though the context's cycle starts at 1 (the hold's copies of huge
    frames ran a Mac out of GPU memory)."""
    from faceloop.engine import run_lead_in
    x = torch.rand(1, 3, 24, 32)
    lead = [{"op": "resize", "method": "nearest", "width": 16}, {"op": "edi", "method": "hqx", "scale": 2}]
    r = Recipe.from_dict({"lead_in": lead, "cycles": {"A": [{"op": "resize", "method": "area", "width": "loop"}]},
                          "pattern": ["A"], "iterations": 1, "save_every": 1, "finish": []})
    outs = []
    for hold in (3, 0):
        ctx = _ctx("encoded", hold)
        ctx.loop = None
        outs.append(run_lead_in(x.clone(), r, ctx))
        assert ctx.cycle == 1
    assert torch.equal(outs[0], outs[1])


def test_steps_pushing_different_ways_dont_walk_off():
    """One step pushes green up, the next red up, cycle after cycle: held
    against where the loop started, the pushes can't add up."""
    class Push:
        def get(self, mid, device, precision):
            ch = {"green": 1, "red": 0}[mid]

            def run(x):
                d = torch.zeros(1, 3, 1, 1)
                d[0, ch] = 2 / 255
                return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest") + d
            return run
    torch.manual_seed(2)
    x0 = ((torch.rand(1, 3, 24, 32) * 0.6 + 0.2) * 255).round() / 255
    ctx = _ctx("encoded", 3, x0)
    ctx.models = Push()
    cyc = [{"op": "model", "model": "green"}, {"op": "resize", "method": "area", "width": "loop"},
           {"op": "model", "model": "red"}, {"op": "resize", "method": "area", "width": "loop"}]
    y = x0
    for c in range(20):
        ctx.cycle = c + 1
        y = run_cycle(y, cyc, ctx)
    from faceloop.hold import marks
    moved = marks(_u8(y)[0]) - marks(_u8(x0)[0])
    assert np.abs(moved).max() < 3.5, moved                        # unheld: 40 levels green, 40 red
    assert ((y - x0).mean((0, 2, 3)) * 255).abs().max() < 4


def test_hold_runs_once_per_cycle_and_not_after_colour_steps():
    """Inside a cycle the steps work on each other untouched; the hold comes
    once at the end, and not when the cycle ends with a palette or fax."""
    from faceloop.engine import cycle_held
    assert cycle_held([{"op": "resize", "method": "area", "width": 10}])
    assert not cycle_held([{"op": "resize", "method": "area", "width": 10}, {"op": "compress", "format": "palette"}])
    assert cycle_held([{"op": "compress", "format": "fax"}, {"op": "resize", "method": "bicubic", "width": "loop"},
                       {"op": "rotate", "angle": 180}])
    assert not cycle_held([{"op": "rotate", "angle": 180}])
    torch.manual_seed(3)
    x = ((torch.rand(1, 3, 24, 32) * 0.6 + 0.2) * 255).round() / 255
    ctx = _ctx("encoded", 3, x)
    mid = apply_step(x, {"op": "model", "model": "fake"}, ctx)          # a step alone: nothing held
    plain = _Models().get("fake", None, None)(x).clamp(0, 1)
    from faceloop.colour import quantize
    assert torch.equal(mid, quantize(plain, "srgb", ctx.transfer))


def test_recipe_differences_read_like_the_recipe():
    from faceloop.recipe import recipe_differences
    a = {"lead_in": [{"op": "resize", "method": "area", "width": 32}], "pattern": ["A"], "iterations": 4,
         "save_every": 2, "finish": [],
         "cycles": {"A": [{"op": "resize", "method": "nearest", "width": 16},
                          {"op": "resize", "method": "bicubic", "width": "loop"}]}}
    b = {**a, "iterations": 8, "hold_method": "grey",
         "cycles": {"A": [{"op": "resize", "method": "nearest", "width": 16},
                          {"op": "resize", "method": "lanczos", "width": "loop"},
                          {"op": "compress", "format": "jpeg", "quality": 30}]}}
    d = recipe_differences(a, b)
    assert {"what": "cycle A, step 2 (resize): method bicubic → lanczos", "pixels": True} in d
    assert any(x["what"].startswith("cycle A, step 3: only in the second: compress") for x in d)
    assert {"what": "cycles total: 4 → 8", "pixels": False} in d
    assert {"what": "colour hold: classic → grey", "pixels": True} in d
    assert recipe_differences(a, {**a, "colour_hold": True}) == []   # older spelling of the same thing

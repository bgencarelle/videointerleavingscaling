"""Settings that move over the run.

A step can carry "ramp": {key: {"to": value, "cycles": n}}: the key starts at
the value written on the step (in the lead-in and the first cycle) and moves
in a straight line to `to`, which it reaches at cycle n and keeps after. A
pass made longer later goes on with `to`, so how many cycles run never
changes what an earlier cycle made (the folder code doesn't count them).
The finish run at a save uses the value of the cycle it saves.

The recipe's hold strength can ramp the same way ("hold_ramp": {"to": %,
"cycles": n}).
"""
from __future__ import annotations

# what can ramp, by step: numbers whose every value in between is a setting
RAMPS = {
    "compress": ("quality",),
    "enhance": ("la", "ca", "sigma", "strength", "amount", "size", "colour", "midtones"),
    "resize": ("blur", "antiring"),
    "slice": ("band", "cut", "shift"),
    "gaps": ("band", "cut", "shift"),   # in place only (recipe.gaps_check)
    "rotate": ("angle",),
    "colour": ("angle", "scale", "offset"),   # hue turns, adjust (recolour.py); converted back with the cycle's own value
}
INTS = {"quality", "band", "cut", "shift"}          # whole numbers: rounded on the way
MAX_CYCLES = 100000


def at(start: float, to: float, cycles: int, cycle) -> float:
    """The value at `cycle` (0: the lead-in, the start; 1: the start too; n
    and after: `to`)."""
    if cycle is None or cycle <= 0:
        return start
    if cycle >= cycles:
        return to
    if cycle <= 1:
        return start
    return start + (to - start) * (cycle - 1) / (cycles - 1)


def resolve(step: dict, cycle) -> dict:
    """The step as it runs at `cycle`: ramped keys set, "ramp" gone."""
    r = step.get("ramp")
    if not r:
        return step
    out = {k: v for k, v in step.items() if k != "ramp"}
    for k, spec in r.items():
        v = at(float(step[k]), float(spec["to"]), int(spec["cycles"]), cycle)
        out[k] = int(round(v)) if k in INTS else round(v, 4)
    return out


def ends(step: dict) -> list[dict]:
    """The step without its ramp, and as it is at the far end of each:
    what validation checks (a straight line between two good values stays
    good for every setting here)."""
    base = {k: v for k, v in step.items() if k != "ramp"}
    return [base] + [{**base, k: spec["to"]} for k, spec in (step.get("ramp") or {}).items()]


def _cycles_ok(c) -> bool:
    return isinstance(c, int) and not isinstance(c, bool) and 1 <= c <= MAX_CYCLES


def check(step: dict, where: str) -> None:
    from .recipe import RecipeError
    r = step["ramp"]
    op = step.get("op")
    if not isinstance(r, dict) or not r:
        raise RecipeError(f"{where}: ramp is {{setting: {{\"to\": value, \"cycles\": n}}}}")
    if op not in RAMPS:
        raise RecipeError(f"{where}: only {', '.join(RAMPS)} steps can ramp")
    for k, spec in r.items():
        if k not in RAMPS[op]:
            raise RecipeError(f"{where}: {op} can ramp {', '.join(RAMPS[op])}, not {k}")
        if k not in step:
            raise RecipeError(f"{where}: set {k} on the step too: the ramp starts from it")
        if not isinstance(spec, dict) or set(spec) != {"to", "cycles"}:
            raise RecipeError(f"{where}: ramp {k} is {{\"to\": value, \"cycles\": n}}")
        to = spec["to"]
        if not isinstance(to, (int, float)) or isinstance(to, bool) or (k in INTS and not isinstance(to, int)):
            raise RecipeError(f"{where}: ramp {k} must go to a {'whole ' if k in INTS else ''}number")
        if not _cycles_ok(spec["cycles"]):
            raise RecipeError(f"{where}: ramp {k} reaches its value by a cycle from 1 to {MAX_CYCLES}")


def check_hold(r, where: str = "hold_ramp") -> None:
    from .recipe import RecipeError
    if not isinstance(r, dict) or set(r) != {"to", "cycles"}:
        raise RecipeError(f"{where} is {{\"to\": %, \"cycles\": n}}")
    to = r["to"]
    if not isinstance(to, int) or isinstance(to, bool) or not 0 <= to <= 100:
        raise RecipeError(f"{where}: the hold strength it goes to is 0 to 100 (%)")
    if not _cycles_ok(r["cycles"]):
        raise RecipeError(f"{where}: it reaches that by a cycle from 1 to {MAX_CYCLES}")


def slug(step: dict) -> str:
    """'' or e.g. 'rq20by40' for the step's name."""
    short = {"quality": "q", "antiring": "ar"}
    return "".join(f"r{short.get(k, k)}{spec['to']:g}by{spec['cycles']}".replace(".", "p").replace("-", "m")
                   for k, spec in (step.get("ramp") or {}).items())


def describe(step: dict) -> str:
    return "".join(f", {k} to {spec['to']:g} by cycle {spec['cycles']}" for k, spec in (step.get("ramp") or {}).items())

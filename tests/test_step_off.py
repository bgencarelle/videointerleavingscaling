"""Steps turned off (the Build tab's on/off button) don't run: the recipe is the one without them."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from faceloop.recipe import Recipe, RecipeError

ON = {
    "lead_in": [{"op": "resize", "method": "area", "width": 32}],
    "cycles": {"A": [{"op": "resize", "method": "area", "width": 16},
                     {"op": "resize", "method": "lanczos", "width": "loop"}]},
    "pattern": ["A"], "iterations": 4, "save_every": 2,
    "finish": [{"op": "resize", "method": "lanczos", "width": "source"}],
}
OFF = {**ON,
       "lead_in": [{"op": "mirror", "axis": "x", "off": True}, *ON["lead_in"]],
       "cycles": {"A": [ON["cycles"]["A"][0], {"op": "compress", "format": "jpeg", "quality": 30, "off": True},
                        ON["cycles"]["A"][1]]},
       "finish": [*ON["finish"], {"op": "chroma", "mode": "420", "off": True}]}


def test_off_steps_dont_run():
    on, off = Recipe.from_dict(ON), Recipe.from_dict(OFF)
    assert off.code() == on.code() and off.slug() == on.slug()
    assert off.to_dict() == on.to_dict()
    assert all(not s.get("off") for _, s in off.all_steps())


def test_a_cycle_with_every_step_off():
    d = {**ON, "cycles": {"A": [{**s, "off": True} for s in ON["cycles"]["A"]]}}
    with pytest.raises(RecipeError, match="turned off"):
        Recipe.from_dict(d)


def test_build_sizes_and_presets(tmp_path):
    from faceloop.gui import App
    src = tmp_path / "src"
    src.mkdir()
    for i in range(3):
        Image.fromarray(np.full((48, 64, 3), 40 * i, np.uint8)).save(src / f"f{i:03d}.png")
    app = App(state_dir=tmp_path / "state", device=torch.device("cpu"), presets_dir=tmp_path / "presets")
    pv = app.api_preview({"recipe": OFF, "source": str(src)})
    on = app.api_preview({"recipe": ON, "source": str(src)})
    assert pv["ok"] and pv["code"] == on["code"]
    # a row for each step that runs (the page lines them up, skipping the ones that are off)
    assert len(pv["sizes"]["cycles"]["A"]) == len(on["sizes"]["cycles"]["A"]) == 2
    # a preset keeps the steps that are off, to turn back on later
    app.api_preset_save({"name": "t", "recipe": OFF})
    kept = json.loads((tmp_path / "presets" / "t.json").read_text())
    assert kept["cycles"]["A"][1] == {"op": "compress", "format": "jpeg", "quality": 30, "off": True}

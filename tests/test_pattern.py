"""Patterns as runs: "25A - 3B - 34A - B - 12C"."""
import pytest

from faceloop.recipe import Recipe, RecipeError, parse_pattern, pattern_text


def test_runs_read_and_write():
    p = parse_pattern("25A - 3B - 34 A - B - 12C")
    assert p == ["A"] * 25 + ["B"] * 3 + ["A"] * 34 + ["B"] + ["C"] * 12
    assert pattern_text(p) == "25A - 3B - 34A - B - 12C"
    assert parse_pattern(pattern_text(p)) == p
    assert parse_pattern("A, A, B") == parse_pattern("A A B") == parse_pattern("2A-B") == ["A", "A", "B"]
    assert parse_pattern("25×A,3*B") == ["A"] * 25 + ["B"] * 3
    assert pattern_text(["A"]) == "A" and pattern_text(["A", "B", "A"]) == "A - B - A"


@pytest.mark.parametrize("bad, why", [("0A", "0 times"), ("25", "can't read '25'"), ("A ? B", "can't read '? B'"),
                                      ("100001A", "over 100,000")])
def test_bad_patterns_say_why(bad, why):
    with pytest.raises(RecipeError, match=why.replace("?", r"\?")):
        parse_pattern(bad)


def test_a_recipe_file_can_write_it_short():
    step = [{"op": "resize", "method": "area", "width": 64}]
    base = {"lead_in": [], "cycles": {"A": step, "B": step}, "iterations": 10, "save_every": 5, "finish": []}
    short = Recipe.from_dict({**base, "pattern": "3A - B"})
    assert short.pattern == ["A", "A", "A", "B"]
    assert short.to_dict()["pattern"] == ["A", "A", "A", "B"]       # saved as before
    assert short.ident() == Recipe.from_dict({**base, "pattern": ["A", "A", "A", "B"]}).ident()

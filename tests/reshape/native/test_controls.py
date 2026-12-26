"""Which numbers may be changed, why the others may not, and how a change is written."""

from __future__ import annotations

import pytest
from toycad import KEYS, Flange

from reshape.native.controls import (
    Policy,
    digits_for,
    free_numbers,
    protected_values,
    reaching,
    text_of,
    unknown_names,
)
from reshape.native.records import NativeHistory


def _history(change=lambda row: None):
    row = Flange().history()
    change(row)
    return NativeHistory.from_dict(row)


def _reason(history, name, policy=None):
    _, frozen = free_numbers(history, policy or Policy(), 130.0)
    return frozen.get(KEYS[name], "")


def test_only_free_lengths_and_angles_are_controls():
    controls, frozen = free_numbers(_history(), Policy(), 130.0)
    assert {c.label for c in controls} == {"Ro", "e", "T", "H", "Dhub", "Dbore", "Dh", "Phase"}
    assert frozen == {KEYS["Rb"]: "given by a formula", KEYS["n"]: "a count or a ratio"}
    phase = next(c for c in controls if c.label == "Phase")
    assert (phase.unit, phase.low, phase.high) == ("deg", -10.0, 10.0)


@pytest.mark.parametrize(("mark", "why"), [("locked", "locked"), ("measured", "a measurement"),
                                           ("linked", "linked to another part")])  # fmt: skip
def test_what_the_part_itself_holds_is_left_alone(mark, why):
    def change(row):
        next(n for n in row["expressions"] if n["name"] == "Dh")[mark] = True

    assert _reason(_history(change), "Dh") == why


def test_protection_goes_by_number_and_by_feature():
    history = _history()
    assert _reason(history, "Dh", Policy(protected=("Dh",))) == "protected"

    def change(row):
        next(n for n in row["expressions"] if n["name"] == "Dh")["owner"] = "F3"

    assert _reason(_history(change), "Dh", Policy(protected=("HOLES",))) == "protected"
    assert unknown_names(history, ["Dh", "HOLES", "HOLE(3)", "Nobody"]) == ["Nobody"]


def test_a_number_of_suppressed_features_moves_nothing():
    def change(row):
        for f in row["features"]:
            f["suppressed"] = f["name"] == "HOLES"

    assert _reason(_history(change), "Dh") == "used by suppressed features only"


def test_limits_can_be_given():
    controls, _ = free_numbers(_history(), Policy(ranges={"Dh": (8.9, 9.1)}), 130.0)
    dh = next(c for c in controls if c.label == "Dh")
    assert (dh.low, dh.high) == (8.9, 9.1)


def test_a_protected_formula_has_a_place_of_its_own():
    history = _history()
    held = protected_values(history, Policy(protected=("Rb",)))
    assert held == {"Rb": 46.0}
    controls, _ = free_numbers(history, Policy(protected=("Rb",)), 130.0)
    reach = {c.label: c.reach for c in reaching(controls, history, held)}
    assert [name for name in reach if -1 in reach[name]] == ["Ro", "e"]


@pytest.mark.parametrize(("value", "digits", "text"), [(60.18, 6, "60.18"), (-0.0, 3, "0"),
                                                       (100.0, 0, "100"), (9.05999, 3, "9.06"),
                                                       (1e-7, 9, "0.0000001")])  # fmt: skip
def test_numbers_are_written_short(value, digits, text):
    assert text_of(value, digits) == text


def test_as_many_digits_as_the_shape_can_tell_apart():
    assert digits_for(1.0) == 3  # half of the last digit is 0.0005 mm
    assert digits_for(0.1) == 2
    assert digits_for(100.0) == 5
    assert digits_for(0.0) == 3

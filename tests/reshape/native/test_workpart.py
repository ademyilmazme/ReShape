"""The working copy: edits made again after a fault, and the joining of edits."""

from __future__ import annotations

import numpy as np
import pytest
from occad import Plate, part_file

from reshape.native.workpart import NotRecovered, NotReplayed, WorkPart, merged


def _value(name, text):
    return {"kind": "value", "name": name, "text": text}


@pytest.fixture
def plate(tmp_path):
    with Plate(part_file(tmp_path / "hot.plate"), tmp_path / "s") as session:
        session.open()
        yield session


def _watched(session):
    work = WorkPart(session)
    points = np.array([[5.0, 5.0, 20.0], [60.0, 20.0, 9.0]])
    work.anchors(points.tobytes(), [0, 1], [("top",), ("x1",)], ["H"])
    return work


def test_edits_of_numbers_that_follow_each_other_are_joined():
    a, b, c = _value("H", "21"), _value("H", "22"), _value("L", "61")
    lean = {"kind": "direction", "key": "F1", "direction": [0, 0, 1]}
    assert merged([[a], [c], [b], [lean], [a]]) == [[b, c], [lean], [a]]
    assert merged([[], [a]]) == [[a]]


def test_after_the_end_of_the_system_the_kept_edits_are_made_again(plate):
    work = _watched(plate)
    assert work.trial([_value("H", "21")], keep=True)["kept"]

    def die(what, session):
        if what == "trial" and not work.recovered:
            session.alive = False

    plate.faults = die
    got = work.trial([_value("H", "22")])
    assert (got["ok"], got["restored"]) == (False, True)
    assert len(work.recovered) == 1
    assert plate.part["formulas"]["H"] == "21"
    assert work.trial([_value("H", "22")])["ok"]


def test_a_trial_that_stays_behind_is_taken_back_by_a_new_start(plate):
    work = _watched(plate)
    plate.fail_undo = True
    got = work.trial([_value("H", "25")])
    assert (got["ok"], got["restored"]) == (False, True)
    assert plate.part["formulas"]["H"] == "20"
    assert len(work.recovered) == 1


def test_it_gives_up_when_the_part_comes_back_different(plate):
    work = _watched(plate)
    plate.fail_undo = True
    part_file(plate.source, formulas={**plate.part["formulas"], "H": "20.5"})
    with pytest.raises(NotRecovered, match="differs by 0.5 mm"):
        work.trial([_value("H", "25")])


def test_it_starts_again_only_a_few_times(plate):
    work = _watched(plate)
    plate.fail_undo = True
    refused = 0
    while refused < 12:
        try:
            work.trial([_value("H", "25")])
        except NotRecovered:
            break
        refused += 1
    assert 3 <= refused < 12


def test_the_untouched_part_takes_the_kept_edits_in_order(plate):
    work = _watched(plate)
    for batch in ([_value("H", "21")], [_value("L", "61"), _value("H", "22")]):
        assert work.trial(batch, keep=True)["kept"]
    assert len(work.again()) == 1
    assert (plate.part["formulas"]["H"], plate.part["formulas"]["L"]) == ("22", "61")
    work.back_to(1)
    assert (plate.part["formulas"]["H"], plate.part["formulas"]["L"]) == ("21", "60")
    assert len(work.log) == 1


def test_edits_that_do_not_go_through_again_are_told(plate):
    work = _watched(plate)
    assert work.trial([_value("H", "21")], keep=True)["kept"]
    part_file(plate.source, formulas={**plate.part["formulas"], "Dh": "0"})
    plate.open, was = (lambda: setattr(plate, "part", was)), {
        **plate.part, "formulas": {**plate.part["formulas"], "Dh": "0"}}  # fmt: skip
    with pytest.raises(NotReplayed, match="edit 1 of 1"):
        work.again()

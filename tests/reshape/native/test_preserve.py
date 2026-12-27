"""What is counted as kept, and which changes are told as faults."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from toycad import KEYS, Flange, on_faces

from reshape.native.controls import Policy
from reshape.native.preserve import changes, count_kept, failures
from reshape.native.records import NativeHistory

SKETCH = {"key": "S0", "name": "PROFILE", "feature": "F0", "frame": {}, "status": "WellConstrained",
          "free": 0,
          "curves": [{"key": "c1", "kind": "line", "shape": {"start": [0, 0], "end": [60, 0]}},
                     {"key": "c2", "kind": "line", "shape": {"start": [60, 0], "end": [60, 12]}}],
          "relations": [{"kind": "Horizontal", "of": [["c1"]]},
                        {"kind": "Coincident", "of": [["c1", "end"], ["c2", "start"]]}],
          "dimensions": [{"kind": "Horizontal", "number": KEYS["Ro"], "state": "Driving",
                          "of": [["c1"]]}]}  # fmt: skip


@pytest.fixture
def row():
    out = Flange().history()
    out["sketches"] = [copy.deepcopy(SKETCH)]
    return out


def _both(row, change=lambda row: None):
    after = copy.deepcopy(row)
    change(after)
    return NativeHistory.from_dict(row), NativeHistory.from_dict(after)


def _number(row, name):
    return next(n for n in row["expressions"] if n["name"] == name)


def _asked(*names):
    return [[{"kind": "value", "name": n, "text": "1"} for n in names]]


def test_nothing_changed_is_all_kept_and_no_fault(row):
    before, after = _both(row)
    assert all(k.kept == k.of and not k.lost for k in count_kept(before, after))
    assert failures(before, after, [], Policy()) == []
    assert changes(before, after) == []


def test_a_number_may_change_only_by_an_edit(row):
    def grow(r):
        _number(r, "T").update(formula="12.5", value=12.5)

    before, after = _both(row, grow)
    assert failures(before, after, _asked("T"), Policy()) == []
    assert failures(before, after, _asked("H"), Policy()) == \
        ["the number T was changed from 12 to 12.5 without an edit"]
    assert [(c["name"], c["before"], c["after"]) for c in changes(before, after)] == \
        [("T", 12.0, 12.5)]


def test_a_formula_that_became_a_number_is_a_fault(row):
    def freeze(r):
        _number(r, "Rb").update(formula="46", inputs=[])

    before, after = _both(row, freeze)
    said = failures(before, after, [], Policy())
    assert "the formula of Rb is not what it was" in said
    assert any(s.startswith("lost, dependency: formula: Ro -> Rb") for s in said)


def test_a_feature_that_was_made_again_is_not_the_same_one(row):
    def remake(r):
        text = {"F3": "F9"}
        for f in r["features"]:
            f["key"] = text.get(f["key"], f["key"])
            f["children"] = [text.get(c, c) for c in f["children"]]

    before, after = _both(row, remake)
    kept = {k.kind: k for k in count_kept(before, after)}
    assert (kept["feature"].of, kept["feature"].kept) == (4, 3)
    assert kept["feature"].share == (0.75, 0.75)
    assert any("is gone or another one" in s for s in failures(before, after, [], Policy()))


def test_a_deleted_relation_is_a_fault_even_if_the_curves_agree(row):
    before, after = _both(row, lambda r: r["sketches"][0]["relations"].pop())
    assert failures(before, after, [], Policy()) == \
        ["lost, sketch relation: PROFILE: Coincident of c1 end, c2 start"]
    before, after = _both(row, lambda r: r["sketches"][0]["dimensions"].pop())
    assert "lost, sketch dimension: PROFILE: Horizontal Ro Driving of c1" in \
        failures(before, after, [], Policy())  # fmt: skip


def test_a_seed_one_pitch_off_is_a_fault_although_the_shape_is_the_same(row):
    """The third decision of report 43, section 28: no distance can tell, the record does."""
    turned = Flange({"Phase": "60"})
    feet = [f for _, f in turned.faces(turned.values(turned.formulas)).values()]
    off = [min(np.linalg.norm(foot(p)[0] - p) for foot in feet) for p in on_faces(Flange())[0]]
    assert max(off) < 1e-9

    def turn(r):
        _number(r, "Phase").update(formula="60", value=60.0)

    def select(r, instance=1):
        next(f for f in r["features"] if f["name"] == "HOLES")["rules"] = [["hole", str(instance)]]

    select(row, 0)
    before, after = _both(row, turn)
    assert failures(before, after, [], Policy()) == \
        ["the number Phase was changed from 0 to 60 without an edit"]
    before, after = _both(row, select)
    assert [s for s in failures(before, after, [], Policy()) if "selection rule" in s and
            "HOLES" in s]  # fmt: skip


def test_a_curve_that_moved_by_itself_is_a_fault_but_not_with_its_number(row):
    def move(r):
        r["sketches"][0]["curves"][0]["shape"]["end"] = [61.0, 0]

    def move_with_its_number(r):
        move(r)
        _number(r, "Ro").update(formula="61", value=61.0)

    before, after = _both(row, move)
    assert failures(before, after, [], Policy()) == \
        ["the curves of PROFILE moved without an edit"]
    before, after = _both(row, move_with_its_number)
    assert failures(before, after, _asked("Ro"), Policy()) == []


def test_numbers_that_the_system_keeps_for_itself_are_not_known_when_made_anew(row):
    row["expressions"].append({"key": "E90", "name": "p90", "formula": "3", "value": 3.0,
                               "kind": "Number", "unit": "", "owner": "", "hidden": True,
                               "used_by": [], "inputs": []})  # fmt: skip

    def renew(r):
        r["expressions"][-1].update(key="E91", name="p91")

    before, after = _both(row, renew)
    hidden = next(k for k in count_kept(before, after) if k.kind == "hidden number")
    assert (hidden.of, hidden.kept, hidden.unknown) == (1, 0, 1)
    assert hidden.share == (0.0, 1.0)
    assert failures(before, after, [], Policy()) == []


def test_an_empty_kind_has_no_share(row):
    row["sketches"] = []
    before, after = _both(row)
    kept = {k.kind: k for k in count_kept(before, after)}
    assert kept["sketch relation"].share is None


def test_features_beside_those_of_the_edits_are_a_fault(row):
    def add(r):
        for k in (4, 5):
            r["features"].append({"key": f"F{k}", "id": f"X({k})", "kind": "X", "at": k,
                                  "parents": [], "children": []})  # fmt: skip

    before, after = _both(row, add)
    patch = [[{"kind": "patch", "name": "COLD_FACE_3", "file": "a.step"}]]
    assert failures(before, after, patch, Policy()) == []
    assert "2 features were added, 0 belong to the edits" in failures(before, after, [],
                                                                      Policy())[0]  # fmt: skip


def test_what_is_protected_must_not_be_touched(row):
    def grow(r):
        _number(r, "Ro").update(formula="61", value=61.0)
        _number(r, "Rb").update(value=47.0)

    before, after = _both(row, grow)
    said = failures(before, after, _asked("Ro"), Policy(protected=("Rb",)))
    assert "the protected number Rb is 47.0, it was 46.0" in said
    drawn = [[{"kind": "sketch", "key": "S0", "curves": []}]]
    said = failures(*_both(row), drawn, Policy(protected=("PROFILE",)))
    assert any("was edited" in s for s in said)

"""The search on a small parametric flange that needs no CAD system (report 43, section 28)."""

from __future__ import annotations

import numpy as np
import pytest
from toycad import Flange, on_faces

from reshape.native.bench import Bench, OutOfBudget, places_of
from reshape.native.blocks import Model
from reshape.native.controls import Policy, free_numbers, protected_values, reaching
from reshape.native.fit import certified
from reshape.native.probing import colours, slopes
from reshape.native.records import NativeHistory
from reshape.native.search import Search, least_possible
from reshape.native.targets import Anchors


class Case:
    """The hot flange, the places of a cold one, and a search between them."""

    def __init__(self, cold, *, move=None, compress=True, hot=None, **policy):
        self.hot = Flange(hot)
        points, normals, face = on_faces(Flange(cold))
        if move is not None:
            points = move(points, face)
        self.policy = Policy(**policy)
        history = NativeHistory.from_dict(self.hot.history())
        held = protected_values(history, self.policy)
        controls, _ = free_numbers(history, self.policy, 130.0)
        self.model = Model(history, reaching(controls, history, held))
        faces = self.hot.face_list()
        n = len(points)
        anchors = Anchors(points, normals, face, np.full(n, 0.1), np.zeros(n, bool))
        self.bench = Bench(self.hot, anchors, [[f["key"]] for f in faces],
                           places_of(history, faces), self.policy, held)  # fmt: skip
        self.search = Search(self.bench, self.model.controls, self.model.edits, self.model.at,
                             self.policy, compress=compress)  # fmt: skip

    def run(self):
        self.found = self.search.run()
        self.end, self.changed, self.note = self.search.settle(self.found)
        return {k: v for k, v in self.hot.formulas.items() if v != Flange().formulas[k]}


GROWN = {"Ro": "60.18", "Dh": "9.06"}


def _wave(points, face):
    """The hole centres 0.12 mm outwards and inwards in turn."""
    out = points.copy()
    for k in range(6):
        a = 2.0 * np.pi * k / 6
        out[face == 6 + k] += (0.12 if k % 2 == 0 else -0.12) * np.array([np.cos(a), np.sin(a), 0])
    return out


@pytest.mark.parametrize("compress", [True, False])
def test_an_edit_that_the_part_can_make_is_found_exactly(compress):
    case = Case(GROWN, protected=("e",), compress=compress)
    assert case.run() == GROWN
    assert case.end.reading.worst <= 1e-6
    assert case.hot.formulas["Rb"] == "Ro-e"  # the formula stays


def test_controls_without_a_face_in_common_are_probed_together():
    together, alone = (Case(GROWN, protected=("e",), compress=c) for c in (True, False))
    assert together.run() == alone.run()
    assert together.bench.tally.probes <= alone.bench.tally.probes


def _slopes(case, **more):
    return slopes(case.bench, case.model.controls, case.model.edits, case.model.at,
                  case.bench.now, **more)  # fmt: skip


def _foretold(monkeypatch, swap=()):
    """A structure of the part that says exactly what each number moves, but takes the two in
    ``swap`` for each other. Gives the slopes from single trials and how many those were."""
    case = Case(GROWN)
    jac, bad = _slopes(case, compress=False)
    moves = {c.label: np.abs(jac[:, j]) > 1e-9 for j, c in enumerate(case.model.controls)}
    if swap:
        moves[swap[0]], moves[swap[1]] = moves[swap[1]], moves[swap[0]]
    monkeypatch.setattr(Bench, "rows_of", lambda _, c: moves[c.label])
    return jac, bad, case.bench.tally.probes


def test_mixed_trials_give_the_slopes_of_single_ones(monkeypatch):
    alone, unusable, probes = _foretold(monkeypatch)
    case = Case(GROWN)
    jac, bad = _slopes(case)
    assert np.abs(jac - alone).max() <= 1e-9
    assert bad == unusable
    assert (case.bench.tally.audits, case.bench.tally.split) == (3, 0)  # one group of five
    assert (first := case.bench.tally.probes) < probes
    case.bench.answers = {}
    jac, bad = _slopes(case, known=(jac, bad))  # now it is known what each of them moves
    assert np.abs(jac - alone).max() <= 1e-9
    assert bad == unusable
    assert case.bench.tally.probes - first == 4


def test_an_answer_given_to_the_wrong_control_is_found(monkeypatch):
    alone, unusable, _ = _foretold(monkeypatch, swap=("T", "H"))
    case = Case(GROWN)
    jac, bad = _slopes(case)
    assert np.abs(jac - alone).max() <= 1e-9
    assert bad == unusable
    assert case.bench.tally.split == 1


def test_a_refused_mixed_trial_is_made_again_by_halves(monkeypatch):
    """A part that can become lower but not higher."""
    alone, unusable, _ = _foretold(monkeypatch)
    case = Case(GROWN)
    trial = Flange.trial

    def refuse(self, edits, keep=False):
        values = {e["name"]: float(e["text"]) for e in edits if e["kind"] == "value"}
        if values.get("H", 0.0) > 25.0:
            return {"ok": False, "errors": ["no higher"], "kept": False}
        return trial(self, edits, keep)

    monkeypatch.setattr(Flange, "trial", refuse)
    jac, bad = _slopes(case)
    assert np.abs(jac - alone).max() <= 1e-9
    assert bad == unusable
    key = next(c.key for c in case.model.controls if c.label == "H")
    assert case.bench.sides == {key: -1}
    assert case.bench.shares == {key: -1.0}
    split = case.bench.tally.split
    case.bench.answers = {}
    _slopes(case, known=(jac, bad))
    assert case.bench.tally.split == split  # it is known that it only goes backwards


def test_nothing_is_tried_twice_on_the_same_part():
    case = Case(GROWN)
    first, trials = _slopes(case), case.bench.tally.trials
    again = _slopes(case)
    assert case.bench.tally.trials == trials
    assert np.array_equal(first[0], again[0])
    assert first[1] == again[1]
    case.run()  # the part is another one now
    _slopes(case)
    assert case.bench.tally.trials > trials


def test_all_free_numbers_at_once():
    cold = {**GROWN, "T": "12.05", "H": "25.11", "Dhub": "59.93", "Dbore": "40.07"}
    assert Case(cold).run() == cold


def test_a_conflict_is_refused_although_its_mean_error_is_small():
    case = Case(GROWN, move=_wave, protected=("e",))
    case.run()
    assert case.end.reading.rms < 0.08
    assert case.end.reading.worst == pytest.approx(0.12, abs=2e-3)
    model, weights, level = least_possible(case.search, case.found)
    assert level == pytest.approx(1.2, abs=5e-3)
    assert certified(model, weights) == pytest.approx(level, abs=1e-6)


def test_a_protected_number_is_not_changed_and_the_others_do_what_they_can():
    case = Case(GROWN, protected=("Ro", "e"))
    assert case.run() == {"Dh": "9.06"}
    assert case.end.reading.worst == pytest.approx(0.18, abs=1e-3)


def test_a_protected_formula_keeps_its_value():
    case = Case({"Ro": "60.18", "e": "14.18"}, protected=("Rb",))
    assert case.run() == {"Ro": "60.18", "e": "14.18"}
    assert case.hot.values(case.hot.formulas)["Rb"] == pytest.approx(46.0, abs=1e-9)


def test_as_few_edits_as_the_limits_allow():
    case = Case({**GROWN, "T": "12.05"}, protected=("e",), edits="fewest")
    assert list(case.run()) == ["Ro"]
    assert case.end.reading.worst <= 0.08 + 1e-6
    assert case.note["fewest_in_the_linear_model"]


def test_every_trial_starts_from_the_same_part():
    case = Case(GROWN, protected=("e",))
    case.run()
    assert len(case.hot.kept) == 1  # only the last one was kept
    assert case.bench.tally.trials == case.hot.asked


def test_the_declared_number_of_trials_is_kept():
    case = Case(GROWN, protected=("e",), most_trials=5)
    with pytest.raises(OutOfBudget):
        case.run()
    assert case.hot.formulas == Flange().formulas


def test_what_the_part_refuses_ends_with_a_smaller_step():
    """The holes cannot come nearer to the hub: the search stops before and leaves a sound part."""
    case = Case({"e": "21"}, hot={"Dhub": "70"}, protected=("Ro", "Dhub", "Dh"))
    case.run()
    values = case.hot.values(case.hot.formulas)
    case.hot.faces(values)  # it can still be built
    assert case.bench.tally.refused > 0
    assert 39.5 < values["Rb"] < 40.0  # nearer than that the holes would cut the hub


def test_groups_share_no_place():
    moves = np.array([[1, 0, 1, 0, 1], [0, 1, 1, 0, 0], [0, 0, 0, 1, 1]], bool)
    groups = colours(moves, [0, 1, 2, 3, 4])
    assert sorted(j for g in groups for j in g) == [0, 1, 2, 3, 4]
    assert len(groups) == 3
    for g in groups:
        assert moves[:, g].sum(axis=1).max() == 1

"""The whole way from a finished Mode 3 job to an edited part, on a stand-in CAD system."""

import hashlib
import json

import pytest
from occad import NEW, Plate, cold_job, part_file

from reshape.api import edit_native_history

SWELL = {"H": "20.15", "Dh": "10.06", "W": "40.1"}


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    root = tmp_path_factory.mktemp("jobs")
    return {"swell": cold_job(root / "swell", SWELL),
            "lean": cold_job(root / "lean", lean=[0.012, 0.0, 1.0]),
            "warp": cold_job(root / "warp", {"Dh": "10.06"}, warp=0.3)}  # fmt: skip


class Shop:
    """Opens sessions on one original part; ``faults`` for the first, ``later`` for the others."""

    def __init__(self, tmp_path, faults=None, later=None, **part):
        self.folder, self.faults, self.later = tmp_path, faults, later
        self.original = part_file(tmp_path / "hot.plate", **part)
        self.was = hashlib.sha256(self.original.read_bytes()).hexdigest()
        self.sessions = []

    def __call__(self, path):
        k = len(self.sessions)
        s = Plate(path or self.original, self.folder / f"session{k}",
                  self.later if path else self.faults)  # fmt: skip
        self.sessions.append(s)
        return s

    def run(self, job, **how):
        got = edit_native_history(*job, self, self.folder / "out", **how)
        assert hashlib.sha256(self.original.read_bytes()).hexdigest() == self.was
        assert (got["part"] is not None) == got["ok"]
        return got, json.loads((self.folder / "out" / "report.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def done(jobs, tmp_path_factory):
    """The runs without a fault: (answer, report, the folder of the files), made when asked for."""
    kept = {}

    def run(name):
        if name not in kept:
            shop = Shop(folder := tmp_path_factory.mktemp(name))
            kept[name] = (*shop.run(jobs[name]), folder / "out")
        return kept[name]

    return run


def _kept(rep):
    return {k["kind"]: (k["of"], k["kept"]) for k in rep["verification"]["kept"]}


def test_numbers_alone_bring_the_part_to_the_cold_shape(done):
    got, rep, out = done("swell")
    assert got["ok"], got["message"]
    assert (got["level"], got["label"]) == (1, "verified feasible")
    new = json.loads((out / "candidate.plate").read_text())
    assert {k: float(new["formulas"][k]) for k in SWELL} == {"H": 20.15, "Dh": 10.06, "W": 40.1}
    assert new["formulas"]["X"] == "L/3"
    assert new["formulas"]["L"] == "60"  # nothing asked for it
    assert _kept(rep) == {"feature": (3, 3), "internal feature": (0, 0), "dependency": (9, 9),
                          "selection rule": (0, 0), "number": (7, 7), "hidden number": (0, 0),
                          "formula": (1, 1), "sketch relation": (0, 0), "sketch dimension": (0, 0),
                          "sketch freedom": (0, 0)}  # fmt: skip
    drivers = rep["verification"]["drivers"]
    assert drivers["passed"] == drivers["with_a_response_before"] == 5
    assert rep["verification"]["distance"]["largest_mm"] < 0.01


def test_the_fewest_edits_are_made_when_they_are_asked_for(tmp_path, jobs):
    got, rep = Shop(tmp_path).run(jobs["swell"], edits="fewest")
    assert got["ok"], got["message"]
    new = json.loads((tmp_path / "out" / "candidate.plate").read_text())["formulas"]
    # the hole is 0.03 mm off without an edit; the search aims at 0.08 mm for W, 0.10 mm off
    assert {k for k in new if new[k] != NEW["formulas"][k]} == {"H", "W"}
    assert 0.03 <= rep["verification"]["distance"]["largest_mm"] <= 0.1


def test_a_part_that_is_the_cold_shape_already_is_left_as_it_is(tmp_path):
    job = cold_job(tmp_path / "job", {"Dh": "10.02"})
    got, rep = Shop(tmp_path).run(job, edits="fewest")
    assert (got["ok"], got["level"]) == (True, 0)
    assert rep["edits"] == []


def test_files_that_do_not_belong_together_are_refused(tmp_path, jobs):
    folder, step, _ = jobs["swell"]
    got = edit_native_history(folder, step, jobs["lean"][2], Shop(tmp_path), tmp_path / "out")
    assert (got["ok"], got["code"], got["part"]) == (False, "INPUT.OTHER_FILE", None)
    got = edit_native_history(tmp_path, step, jobs["lean"][2], Shop(tmp_path), tmp_path / "out")
    assert got["code"] == "INPUT.NOT_A_MODE3_RESULT"


def test_a_definition_is_edited_where_numbers_are_not_enough(done):
    got, rep, out = done("lean")
    assert got["ok"], got["message"]
    assert got["level"] == 2
    new = json.loads((out / "candidate.plate").read_text())
    assert new["lean"][0] / new["lean"][2] == pytest.approx(0.012, abs=2e-3)
    assert new["formulas"] == NEW["formulas"]
    assert [row["level"] for row in rep["levels"] if row["kept"]][-1] == 2


def test_only_the_face_that_no_plane_can_follow_is_replaced(done):
    got, rep, out = done("warp")
    assert got["ok"], got["message"]
    assert got["level"] == 3
    assert [p["made_by"] for p in rep["replaced_faces"]] == ["BODY"]
    new = json.loads((out / "candidate.plate").read_text())
    assert float(new["formulas"]["Dh"]) == pytest.approx(10.06)
    assert new["formulas"]["H"] == "20"  # not bent towards what a plane cannot do
    lost = {d["name"] for d in rep["verification"]["drivers"]["drivers"] if d["result"] == "masked"}
    assert lost == {"H"}
    assert rep["verification"]["added_features"]


def test_without_leave_to_replace_a_face_the_proof_ends_it(tmp_path, jobs):
    shop = Shop(tmp_path)
    got, rep = shop.run(jobs["warp"], levels=(1, 2))
    assert (got["ok"], got["code"], got["label"]) == (False, "not_reached", "excluded in domain")
    assert "no plane" in got["message"]
    assert rep["cost"]["trials"] <= 1  # how exactly the part comes back
    assert [f["verdict"] for f in rep["open_faces"]][:1] == ["excluded in domain"]


def test_numbers_that_cannot_do_it_are_told_from_faces_that_cannot(tmp_path, jobs):
    got, rep = Shop(tmp_path).run(jobs["swell"], levels=(1,), protected=["H"])
    assert (got["code"], got["label"]) == ("not_reached", "locally inadequate")
    assert [f["verdict"] for f in rep["open_faces"]] == ["locally inadequate"]


def test_a_protected_number_must_do_what_it_did(tmp_path, jobs):
    got, rep = Shop(tmp_path).run(jobs["warp"], protected=["H"])
    assert (got["ok"], got["code"]) == (False, "not_reached")
    assert "what is protected would lose its effect: H" in got["message"]
    assert rep["replaced_faces"] == []


def test_the_effect_of_a_protected_number_is_judged_on_the_saved_part_too(tmp_path, jobs):
    def blunt(session):  # the number of the hole is one that nothing uses any more
        session.part["formulas"]["Y"] = "20"
        session.deaf = "Y"

    got, rep = Shop(tmp_path, later=_at("open", 1, blunt)).run(jobs["swell"], protected=["Y"])
    assert got["code"] == "not_verified"
    assert "the protected number Y does not do what it did" in got["message"]


def test_locked_numbers_are_neither_edited_nor_forgotten(tmp_path, jobs):
    got, rep = Shop(tmp_path, locked=["H", "Dh"]).run(jobs["warp"])
    assert got["ok"], got["message"]
    new = json.loads((tmp_path / "out" / "candidate.plate").read_text())
    assert (new["formulas"]["H"], new["formulas"]["Dh"]) == ("20", "10")
    assert "locked, so neither edited nor tried; a replaced face no longer follows them: Dh, H" in \
        rep["verification"]["remarks"]  # fmt: skip


@pytest.mark.parametrize(("part", "code"), [
    ({"units": "inch"}, "units"), ({"components": ["a.prt"]}, "assembly"),
    ({"no_history": True}, "no_history"), ({"drift": "volume"}, "drift"),
    ({"errors": ["HOLE cannot be built"]}, "broken_part"), ({"at": [0.5, 0.0, 0.0]}, "other_part"),
    ({"formulas": {**NEW["formulas"], "H": "20.05"}}, "other_part")])  # fmt: skip
def test_what_is_not_the_hot_part_is_refused(tmp_path, jobs, part, code):
    shop = Shop(tmp_path, **part)
    got, _ = shop.run(jobs["swell"])
    assert (got["ok"], got["code"]) == (False, code)
    assert "trial" not in shop.sessions[0].asked


def test_an_unknown_protected_name_is_refused(tmp_path, jobs):
    got, _ = Shop(tmp_path).run(jobs["swell"], protected=["Hight"])
    assert got["code"] == "unknown_name"


def test_locked_numbers_leave_nothing_to_edit(tmp_path, jobs):
    got, rep = Shop(tmp_path, locked=list(NEW["formulas"])).run(jobs["swell"], levels=(1,))
    assert not got["ok"]
    assert got["code"] in ("no_history", "not_reached")


def _at(question, k, what):
    seen = []

    def fault(asked, session):
        if asked == question:
            seen.append(asked)
            if len(seen) == k:
                what(session)

    return fault


def test_a_session_that_ends_is_started_again(tmp_path, jobs):
    def die(session):
        session.alive = False

    got, rep = Shop(tmp_path, faults=_at("trial", 25, die)).run(jobs["swell"])
    assert got["ok"], got["message"]
    assert len(rep["recovered"]) == 1


def test_a_trial_that_cannot_be_taken_back_starts_from_the_file_again(tmp_path, jobs):
    def stick(session):
        session.fail_undo = True

    def heal(session):
        session.fail_undo = False

    stuck, healed = _at("trial", 25, stick), _at("open", 2, heal)

    def both(asked, session):
        stuck(asked, session)
        healed(asked, session)

    got, rep = Shop(tmp_path, faults=both).run(jobs["swell"])
    assert got["ok"], got["message"]
    assert len(rep["recovered"]) == 1


def test_a_saved_part_that_opens_differently_is_not_handed_out(tmp_path, jobs):
    def drift(session):
        session.part["formulas"]["H"] = "20.3"

    got, rep = Shop(tmp_path, later=_at("open", 1, drift)).run(jobs["swell"])
    assert (got["ok"], got["code"]) == (False, "not_verified")
    assert any("from the cold shape" in w for w in rep["verification"]["wrong"])


def test_a_part_that_lost_a_formula_is_not_handed_out(tmp_path, jobs):
    def lose(session):
        session.part["formulas"]["X"] = "20"

    got, rep = Shop(tmp_path, later=_at("open", 1, lose)).run(jobs["swell"])
    assert got["code"] == "not_verified"
    assert "the formula of X is not what it was" in rep["verification"]["wrong"]
    assert _kept(rep)["formula"] == (1, 0)


def test_the_report_says_what_was_done(done):
    text = (done("warp")[2] / "report.md").read_text(encoding="utf-8")
    for words in ("verified feasible", "Faces replaced", "| Dh | 10 | 10.06 |", "selections",
                  "no response any more", "SHA-256"):  # fmt: skip
        assert words in text

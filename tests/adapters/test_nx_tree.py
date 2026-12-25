"""How features are built, judged and tried out inside Siemens NX, with an NX that is not there
(report 40)."""

from __future__ import annotations

import types
from unittest.mock import MagicMock

import pytest


class Session:
    """Undo marks that hold a state; ``now`` is what the features changed."""

    def __init__(self):
        self.now, self.marks = [], {}
        self.UpdateManager = MagicMock()
        self.UpdateManager.DoUpdate.return_value = 0
        self.DisplayManager = MagicMock()

    def SetUndoMark(self, visibility, name):  # noqa: N802
        self.marks[len(self.marks)] = list(self.now)
        return len(self.marks) - 1

    def UndoToMark(self, mark, name):  # noqa: N802
        self.now[:] = self.marks[mark]

    def DeleteUndoMark(self, mark, name):  # noqa: N802
        assert mark in self.marks


@pytest.fixture
def session(journal):
    s = Session()
    journal["the_session"] = lambda: s
    return s


def _feature(*messages, name="EXTRUDE"):
    return types.SimpleNamespace(GetFeatureErrorMessages=lambda: list(messages), FeatureType=name,
                                 GetFeatureName=lambda: f"{name}(1)")  # fmt: skip


# -- one feature -------------------------------------------------------------------------------
def test_a_way_that_fails_leaves_nothing_behind(journal, session):
    def bad():
        session.now.append("half a hole")
        raise journal["Fail"]("the point is outside")

    def good():
        session.now.append("hole")
        return _feature(), {}

    way, made, why = journal["attempt"]("Hole_1", [("Hole", bad), ("Circles", good)], lambda: "")
    assert (way, made[1], session.now) == ("Circles", {}, ["hole"])
    assert why == ["Hole: the point is outside"]


def test_a_feature_that_does_the_wrong_thing_is_no_feature(journal, session):
    def cuts_nothing():
        session.now.append("cut")
        return _feature(), {}

    ways = [("Extrude", cuts_nothing), ("Extrude (on a fixed plane)", cuts_nothing)]
    way, made, why = journal["attempt"]("Cut_1", ways, lambda: "the volume is then 10")
    assert (way, made, session.now) == ("", None, [])
    assert why == ["Extrude: the volume is then 10",
                   "Extrude (on a fixed plane): the volume is then 10"]  # fmt: skip


def test_the_message_of_the_last_failure_does_not_condemn_the_next_feature(journal, session):
    def bad():
        raise ValueError("Non-manifold")

    attempt, repeats = journal["attempt"], lambda: (_feature("Non-manifold"), {})
    assert attempt("Blend_1", [("Edge Blend", bad)], lambda: "")[1] is None
    assert attempt("Blend_2", [("Edge Blend", repeats)], lambda: "")[0] == "Edge Blend"
    new = attempt("Blend_3", [("Edge Blend", lambda: (_feature("Too large"), {}))], lambda: "")
    assert new == ("", None, ["Edge Blend: Too large"])


# -- the body after each step --------------------------------------------------------------------
def _check(journal, *volumes, mesh=None, solids=1, sheets=0):
    """The check of a part whose volume NX then gives as ``volumes``, and its triangles as
    ``mesh``."""
    volumes = iter(volumes)

    def triangles(*args):
        if mesh is None:
            raise RuntimeError("no licence")
        return {"volume": mesh, "volume_error": 0.0}

    journal |= {
        "solid_bodies": lambda part: [0] * solids, "sheet_bodies": lambda part: [0] * sheets,
        "mass": lambda bodies, budget_s: {"volume": next(volumes), "volume_error": 0.0},
        "mesh_mass": triangles,
    }  # fmt: skip
    return journal["Check"](None)


def test_the_volume_is_followed_step_by_step(journal):
    check = _check(journal, 1000.0, 990.0, 990.0)
    assert check.wrong(1000.0) == ""
    check.accept()
    assert check.wrong(990.0) == ""
    check.accept()
    assert check.wrong(989.9).startswith("the volume is then 990 mm3 instead of 989.9")


def test_a_small_cut_that_missed_is_noticed(journal):
    check = _check(journal, 1e6, 1e6)
    assert check.wrong(1e6) == ""
    check.accept()
    assert "instead of 999990" in check.wrong(999990.0)  # 1e-5 of the part, but the whole cut


def test_nx_s_triangles_decide_when_its_integral_is_wrong(journal):
    assert _check(journal, 950.0, mesh=1000.0).wrong(1000.0) == ""
    assert "950 mm3 instead of 1000" in _check(journal, 950.0, mesh=950.0).wrong(1000.0)


@pytest.mark.parametrize(("solids", "sheets"), [(0, 0), (2, 0), (1, 1)])
def test_the_part_must_stay_one_solid(journal, solids, sheets):
    check = _check(journal, 1000.0, solids=solids, sheets=sheets)
    assert check.wrong(1000.0) == f"{solids} solid and {sheets} open bodies instead of one solid"


def _build(journal, session, works, **request):
    """``build`` of three steps of which those in ``works`` can be built."""
    steps = [{"name": n, "kind": "extrude", "ids": [n], "volume_mm3": 1000.0} for n in "ABC"]

    def ways(part, step, account, tolerance):
        def make():
            if step["name"] not in works:
                raise journal["Fail"]("it is too thin")
            return _feature(), {"Height": types.SimpleNamespace(Name="p1", Value=5.0)}

        return [("Extrude", make), ("Extrude (on a fixed plane)", make)]

    _check(journal, *[1000.0] * 3)
    journal["ways_of"] = ways
    part = MagicMock()
    part.Expressions.Rename.side_effect = lambda e, name: setattr(e, "Name", name)
    job = types.SimpleNamespace(q={"steps": steps, "edge_tolerance_mm": 0.2, **request}, r={},
                                stage=lambda *a: None, working=lambda: 9.0)  # fmt: skip
    return journal["build"](job, part), job.r["features"]


def test_the_tree_is_complete_or_says_where_it_stopped(journal, session):
    why, rows = _build(journal, session, "ABC")
    assert (why, [r["built"] for r in rows]) == ("", [True] * 3)
    assert rows[0]["numbers"] == {"A_Height": 5.0}
    why, rows = _build(journal, session, "AC")
    assert why == "NX could not build B (it is too thin)"
    assert rows[1]["tried"] == ["Extrude: it is too thin", "Extrude (on a fixed plane): "
                                "it is too thin"]  # fmt: skip
    assert [r["built"] for r in rows] == [True, False]  # C would have stood on a wrong body
    why, rows = _build(journal, session, "ABC", feature_seconds=5.0)
    assert why == "NX needs too long: 0 of 3 features were built in 9 s"


# -- where things are ----------------------------------------------------------------------------
def _point(*p):
    return types.SimpleNamespace(X=p[0], Y=p[1], Z=p[2])


def _edges(journal, *spans):
    """A body with straight edges along x, (from, to) each."""
    edges = [types.SimpleNamespace(Tag=k, GetVertices=lambda s=s: [_point(s[0], 0, 0),
                                                                  _point(s[1], 0, 0)])
             for k, s in enumerate(spans)]  # fmt: skip
    ask = MagicMock()
    ask.ModlGeneral.AskBoundingBox.side_effect = lambda k: [spans[k][0], 0, 0, spans[k][1], 0, 0]
    ask.Modeling.AskMinimumDist3.side_effect = lambda n, tag, a, b, zero, one, p: [
        max(spans[tag][0] - p[0], p[0] - spans[tag][1], 0.0)]  # fmt: skip
    journal["uf"] = lambda: ask
    return types.SimpleNamespace(GetEdges=lambda: edges)


def test_an_edge_that_nx_divided_is_found_whole_and_its_neighbour_is_not(journal):
    body = _edges(journal, (-5, 0), (0, 4), (4, 10), (10, 20))
    want = {"start": [0, 0, 0], "mid": [5, 0, 0], "end": [10, 0, 0], "points": [[2, 0, 0]]}
    assert [e.Tag for e in journal["find_edges"](body, [want], 0.02)] == [1, 2]
    with pytest.raises(journal["Fail"], match=r"the edge near \[25, 0, 0\] is not on the body"):
        journal["find_edges"](body, [{**want, "mid": [25, 0, 0]}], 0.02)


def test_the_places_of_holes_are_coordinates_of_the_part(journal):
    step = {"direction": [0.0, 0.0, -1.0], "entries": [[3.0, 4.0, 10.0], [7.0, 4.0, 10.0]]}
    plane = journal["entry_plane"](step)
    assert plane == {"origin": [0, 0, 10], "normal": [0, 0, 1], "x_dir": [1, 0, 0]}
    assert [journal["in_plane"](plane, p) for p in step["entries"]] == [[3, 4], [7, 4]]


# -- a face that takes the shape of a surface ---------------------------------------------------
STEP = {"name": "Freeform_1", "kind": "replace_face", "file": "history/s.step",
        "point": [1.0, 2.0, 10.0], "normal": [0.0, 0.0, 1.0]}  # fmt: skip


def test_a_hole_through_a_round_wall_begins_before_it(journal):
    """It would leave a cap on a shaft that gets thicker. On a flat face it follows the face, and
    a blind hole keeps its depth."""
    hole = {"direction": [0.0, 0.0, -1.0], "entries": [[4.0, 5.0, 10.0], [8.0, 5.0, 10.0]],
            "depth": 20.0, "margin": 1.5, "through": True}  # fmt: skip
    journal["the_body"] = lambda part: None
    journal["face_in"] = lambda *args: None
    begin = journal["begun_outside"]
    begun = begin(None, hole)
    assert begun["entries"] == [[4.0, 5.0, 11.5], [8.0, 5.0, 11.5]]
    assert begun["depth"] == 21.5  # it ends where it ended
    assert begin(None, hole | {"through": False})["depth"] == 20.0
    journal["face_in"] = lambda *args: "the flat face"
    assert begin(None, hole) == hole


def _body(name="", solid=False):
    body = types.SimpleNamespace(Name=name, IsSolidBody=solid, GetFaces=lambda: ["wave"])
    body.SetName = lambda new: setattr(body, "Name", new)
    return body


def test_nx_is_told_the_surface_and_then_its_other_side(journal):
    sheet, part, asked = _body(), MagicMock(), []
    builder = part.Features.CreateReplaceFaceBuilder.return_value
    journal |= {
        "import_step": lambda part, file: ([], [sheet], []), "the_body": lambda part: "body",
        "face_in": lambda body, plane, points: ("flat", body, plane["normal"], points),
        "finish": lambda b, name: asked.append((name, b.ReverseDirection)) or "feature",
    }  # fmt: skip
    ways = journal["ways_of"](part, STEP, {}, 0.2)
    assert [way for way, _ in ways] == ["Replace Face", "Replace Face (from the other side)"]
    assert [make() for _, make in ways] == [("feature", {})] * 2
    assert asked == [("Freeform_1", False), ("Freeform_1", True)]
    assert builder.OffsetDistance.RightHandSide == "0"
    chosen = [c.args[0] for c in part.ScRuleFactory.CreateRuleFaceDumb.call_args_list[:2]]
    assert chosen == [[("flat", "body", [0.0, 0.0, 1.0], [[1.0, 2.0, 10.0]])], ["wave"]]
    assert sheet.Name == journal["SURFACE"]


def test_the_surface_of_a_feature_is_no_open_body_of_the_part(journal):
    solid, own, stray = _body(solid=True), _body(journal["SURFACE"]), _body("LOST")
    part = types.SimpleNamespace(Bodies=[solid, own, stray])
    assert journal["sheet_bodies"](part) == [stray]
    assert journal["surfaces"](part) == [own]


@pytest.mark.parametrize(
    ("sheets", "face", "why"),
    [(0, "flat", "0 solid and 0 open bodies in history/s.step"),
     (2, "flat", "0 solid and 2 open bodies"), (1, None, r"no flat face at \[1.0, 2.0, 10.0\]")],
)  # fmt: skip
def test_a_surface_that_cannot_be_used_says_why(journal, sheets, face, why):
    journal |= {"import_step": lambda part, file: ([], [_body() for _ in range(sheets)], []),
                "the_body": lambda part: "body", "face_in": lambda *a: face}  # fmt: skip
    with pytest.raises(journal["Fail"], match=why):
        journal["replaced"](MagicMock(), STEP, False)


# -- trying it out ---------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "value", "changes"),
    [("Base_Height", 10.0, [0.1, -0.1]), ("Hole_1_Depth", 0.5, [0.02, -0.02]),
     ("Base_R1", 0.01, [0.004, -0.004]), ("Pattern_1_Count", 6.0, [-1.0]),
     ("Pattern_1_Count", 2.0, [1.0]), ("Base_Angle", 360.0, [-3.6]),
     ("Base_Angle", 90.0, [0.9, -0.9])],
)  # fmt: skip
def test_the_changes_that_are_tried(journal, name, value, changes):
    assert journal["changes_for"](name, value) == pytest.approx(changes)


def _tried(journal, session, rows, answer, budget_s=10.0):
    """``try_out`` when a change of (name, by how much) has the effect ``answer`` gives: (why it
    does not work, whether the body took notice)."""
    asked, values = [], {n: v for r in rows for n, v in
                         {**r["numbers"], **r.get("sketch", {}).get("dimensions", {})}.items()}

    def one(part, name, value, change, before):
        asked.append(name)
        return answer(name, change)

    body = [600.0, 1000.0, 0, 5, 5, 5, 0, 0, 0, 1, 1, 1]
    journal |= {"try_one": one, "body_now": lambda part: (1, body)}
    part = MagicMock()
    part.Expressions.FindObject.side_effect = lambda n: types.SimpleNamespace(Value=values[n])
    job = types.SimpleNamespace(stage=lambda *a: None)
    return journal["try_out"](job, part, rows, budget_s), list(dict.fromkeys(asked))


ROWS = [{"numbers": {"Base_Height": 5.0}, "sketch": {"dimensions": {"Base_Width": 9.0,
                                                                   "Base_X1": 3.0}}},
        {"numbers": {"Blend_1_Radius": 1.0}},
        {"numbers": {}, "sketch": {"dimensions": {"Cut_1_Width": 2.0}}}]  # fmt: skip


def test_numbers_are_tried_feature_by_feature_and_reported(journal, session):
    def answer(name, change):
        if name == "Base_X1" and change > 0:
            return "two walls touch", True
        return "", name != "Cut_1_Width"

    out, asked = _tried(journal, session, ROWS, answer)
    assert asked == ["Base_Height", "Blend_1_Radius", "Base_Width", "Cut_1_Width", "Base_X1"]
    assert (out["tried"], out["numbers"], out["restored"]) == (5, 5, True)
    assert out["refused"] == {"Base_X1 +0.03": "two walls touch"}
    assert out["idle"] == ["Cut_1_Width"]


def test_what_was_not_tried_is_not_counted(journal, session):
    out, asked = _tried(journal, session, ROWS, lambda *a: ("", True), budget_s=-1.0)
    assert (out["tried"], out["numbers"], asked) == (0, 5, [])


UNDONE = (670024, "Update undo happened.", "Hole_1(5)")


@pytest.mark.parametrize(
    ("listed", "why"),
    [([UNDONE], "Hole_1 can then not be built"), ([UNDONE[:2] + ("",)], "Update undo happened."),
     ([(7, "The section is open", "Cut_1(3)")] * 2, "Cut_1: The section is open"),
     ([(7, "The section is open", None), UNDONE],
      "The section is open; Hole_1 can then not be built"), ([], "Update undo happened.")],
)  # fmt: skip
def test_the_reason_of_a_refused_change_is_what_the_update_stumbled_over(
    journal, session, listed, why
):
    def update(mark):
        raise journal["NXOpen"].NXException("Update undo happened.")

    session.UpdateManager.DoUpdate.side_effect = update
    names = ("ErrorCode", "Description", "ErrorObjectDescription")
    infos = [types.SimpleNamespace(**dict(zip(names, row, strict=True))) for row in listed]
    session.UpdateManager.ErrorList = types.SimpleNamespace(
        Length=len(infos), GetErrorInfo=lambda k: infos[k])  # fmt: skip
    got = journal["try_one"](MagicMock(), "Base_Width", 20.0, -0.2, (1, []))
    assert got == (why, True)


@pytest.mark.parametrize(
    ("name", "file", "by", "felt"),
    [("Base_Height", "RESHAPE_SURFACE", 5e-4, False), ("Base_Height", "", 5e-4, True),
     ("Base_Height", "RESHAPE_SURFACE", 5e-3, True), ("Hole_1_X", "RESHAPE_SURFACE", 5e-4, True)],
)  # fmt: skip
def test_a_height_that_a_surface_ends_has_no_effect(journal, session, name, file, by, felt):
    before = [600.0, 1000.0, 0, 5, 5, 5, 0, 0, 0, 1, 1, 1]
    journal["body_now"] = lambda part: (1, [600.0, 1000.0 + by, *before[2:]])
    part = MagicMock(Features=[], Bodies=[_body(solid=True), *([_body(file)] if file else [])])
    part.Expressions.FindObject.return_value = types.SimpleNamespace(Value=10.0)
    assert journal["try_one"](part, name, 10.0, 0.1, (1, before)) == ("", felt)


@pytest.mark.parametrize(
    ("place", "by", "notice"), [(0, 0.0, False), (1, 1e-3, True), (3, 1e-4, True), (9, 1e-6, True)])
def test_a_body_that_changed_is_noticed(journal, place, by, notice):
    before = [600.0, 1000.0, 0, 5, 5, 5, 0, 0, 0, 1, 1, 1]
    after = [c + by * (k == place) for k, c in enumerate(before)]
    assert journal["differ"](before, after) is notice


# -- the whole job ---------------------------------------------------------------------------------
def _job(journal, *, why="", verdict="same", trial=None):
    """The job of a tree whose building ends with ``why`` and whose body is ``verdict``."""
    def deliver(job, part, name, account, reference):
        job.r["part"] = name
        return part

    def solid(job):
        job.r.update(verdict="same", part="solid.prt")

    def try_out(job, part, rows, budget_s):
        if trial is not None:
            raise trial
        return {"tried": 3, "numbers": 3}

    job = types.SimpleNamespace(q={"history": {"points": "p", "edge_points": "e"}},
                                r={"features": []}, stage=lambda *a: None)  # fmt: skip
    closed = []
    journal |= {
        "new_part": lambda name: MagicMock(), "build": lambda job, part: why,
        "read_points": lambda name: [], "deliver": deliver, "solid_job": solid,
        "measure": lambda *a: {"verdict": verdict, "reasons": ["the volume is 7 mm3"]},
        "try_out": try_out, "close": closed.append,
    }  # fmt: skip
    journal["features_job"](job)
    assert len(closed) == 1
    return job.r


def test_a_finished_tree_is_the_part(journal, session):
    r = _job(journal)
    assert (r["native"], r["ready"], r["part"], r["verdict"]) == (True, True, "tree.prt", "same")
    assert r["edits"] == {"tried": 3, "numbers": 3}


@pytest.mark.parametrize(
    ("how", "why"),
    [({"why": "NX could not build Blend_1"}, "NX could not build Blend_1"),
     ({"verdict": "wrong"}, "the body of the features is not the solid: the volume is 7 mm3")],
)  # fmt: skip
def test_a_tree_that_is_not_right_is_replaced_by_the_solid(journal, session, how, why):
    r = _job(journal, **how)
    assert (r["native"], r["fallback"], r["part"]) == (False, why, "solid.prt")
    assert "ready" not in r


def test_trouble_while_trying_out_does_not_cost_the_part(journal, session):
    r = _job(journal, trial=ValueError("lost"))
    assert (r["native"], r["part"], r["edits"]) == (True, "tree.prt", {"error": "ValueError: lost"})

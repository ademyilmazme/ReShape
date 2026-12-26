"""How the journal decides inside Siemens NX, with an NX that says what the test tells it to
(report 40)."""

from __future__ import annotations

import struct
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

CUBE = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
SIDES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
FACETS = [t for a, b, c, d in SIDES for t in ((a, b, c), (a, c, d))]


def _writes(facets, size=10.0, at=(500.0, 0.0, 0.0)):
    """NX's STL writer for a cube of ``size``: the coarser, the smaller."""
    class Std:
        def OpenBinaryStlFile(self, name, append, header):
            self.name = name
            return 7

        def PutSolidInStlFile(self, handle, csys, body, least, most, tolerance):
            corners = CUBE * (size - tolerance) + at
            rows = [struct.pack("<12f2x", 0, 0, 0, *corners[list(t)].ravel()) for t in facets]
            with open(self.name, "wb") as fh:
                fh.write(b" " * 80 + struct.pack("<I", len(rows)) + b"".join(rows))
            return 1, []

        def CloseStlFile(self, handle):
            assert handle == 7

    return types.SimpleNamespace(Std=Std())


def test_the_volume_of_nx_s_triangles(journal, tmp_path):
    journal["uf"] = lambda: _writes(FACETS)
    volume, area = journal["triangulated"](types.SimpleNamespace(Tag=1), 0.0)
    assert volume == pytest.approx(1000.0, rel=1e-6)
    assert area == pytest.approx(600.0, rel=1e-6)
    assert list(tmp_path.iterdir()) == []


def test_two_tolerances_say_where_the_triangles_go(journal):
    journal["uf"] = lambda: _writes(FACETS)
    got = journal["mesh_mass"]([types.SimpleNamespace(Tag=1)], 0.01)
    assert got["volume"] == pytest.approx(1000.0, rel=2e-5)
    assert abs(got["volume"] - 1000.0) < got["volume_error"] < 5.0


def test_triangles_that_do_not_close_say_nothing(journal):
    journal["uf"] = lambda: _writes(FACETS[1:])
    with pytest.raises(ValueError, match="not closed"):
        journal["triangulated"](types.SimpleNamespace(Tag=1), 0.01)


def _measured(journal, *, volume, mesh, unsure=1e-3, vague=0.1, far=0.0, reference=()):
    """``measure`` of a body whose volume NX gives as ``volume`` and its triangles as ``mesh``,
    each with its own estimate of the error."""
    def by_mesh(bodies, tolerance):
        if mesh is None:
            raise RuntimeError("no licence")
        return {"volume": mesh, "area": 600.0, "volume_error": vague, "area_error": 0.1}

    body = types.SimpleNamespace(GetFaces=lambda: [0] * 6)
    journal |= {
        "solid_bodies": lambda part: [body], "sheet_bodies": lambda part: [],
        "face_areas": lambda faces: [(100.0, 40.0)] * 6, "edge_tolerance": lambda bodies: 0.0,
        "mass": lambda bodies, accuracy: {"volume": volume, "area": 600.0, "volume_error": unsure,
                                          "area_error": 1e-3, "accuracy": 0.99},
        "mesh_mass": by_mesh, "examine": lambda part, bodies: {},
        "points_to_body": lambda bodies, points, limit, budget: {
            "n": 2000, "measured": 2000, "max_mm": far, "over_limit": 0, "at": None},
    }  # fmt: skip
    ref = {"solids": 1, "volume": 1000.0, "area": 600.0, "volume_error": 0.0, "area_error": 0.0,
           "edge_length": 120.0, "tolerance_mm": 1e-7, **dict(reference)}  # fmt: skip
    return journal["measure"](None, ref, [], [])


def test_an_integral_that_nx_s_own_triangles_refute_does_not_condemn_the_body(journal):
    got = _measured(journal, volume=950.0, mesh=1000.2)
    assert got["verdict"] == "near"
    assert "NX computes the volume of this body wrongly, 950 mm3" in got["near"][0]


@pytest.mark.parametrize("mesh", [950.1, None])
def test_another_volume_is_wrong_when_the_triangles_have_it_too_or_say_nothing(journal, mesh):
    got = _measured(journal, volume=950.0, mesh=mesh)
    assert got["verdict"] == "wrong"
    assert got["reasons"] == ["the volume is 950 mm3 instead of 1000"]


def test_an_uncertain_integral_is_decided_by_nx_s_own_triangles(journal):
    got = _measured(journal, volume=1000.0, unsure=10.0, mesh=1000.2)
    assert got["verdict"] == "same"
    assert got["remarks"] == ["NX's integral gives the volume only to 1 %; its own triangles have "
                              "1000.2 mm3, the solid 1000"]  # fmt: skip


@pytest.mark.parametrize(("mesh", "vague"), [(None, 0.1), (1000.2, 6.0), (985.0, 0.1)])
def test_an_uncertain_integral_stays_open_when_the_triangles_do_not_decide(journal, mesh, vague):
    # no licence for them; as uncertain as the integral; another volume than the solid's, within
    # what the integral leaves open
    got = _measured(journal, volume=1000.0, unsure=20.0, mesh=mesh, vague=vague)
    assert got["verdict"] == "open"
    assert got["undecided"] == ["NX's integral gives the volume only to 2 %"]


def _tried(journal, verdicts, *, takes, until):
    """The forms that ``import_solid`` tries and the one it takes: each has its verdict and takes
    ``takes`` seconds, and the session is stopped ``until`` seconds after it began."""
    now, tried = [1000.0], []

    def attempt(job, k, form, points, edge_points):
        now[0] += takes
        tried.append(form)
        return form, {"form": form, "measure": {"verdict": verdicts[k]}}

    journal |= {
        "time": types.SimpleNamespace(time=lambda: now[0]), "read_points": lambda name: [],
        "attempt_form": attempt, "show": lambda part: None, "close": lambda part: None,
    }  # fmt: skip
    job = types.SimpleNamespace(
        q={"forms": list("abcd"), "reference": {"points": "", "edge_points": ""}}, r={},
        working=lambda: now[0] - 1000.0, left=lambda: 1000.0 + until - now[0],
    )  # fmt: skip
    part, _ = journal["import_solid"](job)
    return tried, part


def test_a_good_part_is_not_lost_over_a_better_one(journal):
    # the solid of a blade with 806 faces took 97 s a form: of the 420 s none were left to save it
    assert _tried(journal, ["open"] * 4, takes=97.0, until=420.0) == (["a", "b"], "a")
    assert _tried(journal, ["open"] * 4, takes=10.0, until=420.0) == (["a", "b", "c", "d"], "a")
    assert _tried(journal, ["open", "same"], takes=97.0, until=420.0) == (["a", "b"], "b")


def test_as_long_as_every_form_is_wrong_the_next_is_tried(journal):
    tried, part = _tried(journal, ["wrong", "wrong", "wrong", "near"], takes=97.0, until=420.0)
    assert (tried, part) == (["a", "b", "c", "d"], "d")


def test_a_part_opened_again_is_held_against_nx_s_own_number(journal):
    got = _measured(journal, volume=950.0, mesh=1000.0, reference={"accuracy": 0.99})
    assert got["verdict"] == "wrong"


def test_the_right_body_is_the_same_and_a_far_point_is_not(journal):
    assert _measured(journal, volume=1000.0, mesh=None)["verdict"] == "same"
    assert _measured(journal, volume=1000.0, mesh=None, far=0.3)["verdict"] == "wrong"


def test_a_face_without_a_point_inside_is_checked_along_its_edges(journal):
    ask = MagicMock()
    ask.Modeling.AskFaceUvMinmax.return_value = (0.0, 1.0, 0.0, 1.0)
    ask.Modeling.AskFaceProps.side_effect = lambda tag, uv: [(uv[0], uv[1], 0.0)]
    ask.Modeling.AskPointContainment.side_effect = lambda q, tag: 1 if tag == 1 else 3
    ask.ModlGeneral.AskCurveProps.side_effect = lambda tag, t: [(t, 5.0, 0.0)]
    edge = types.SimpleNamespace(Tag=9)
    faces = [types.SimpleNamespace(Tag=k, GetEdges=lambda: [edge]) for k in (1, 2)]
    journal |= {"uf": lambda: ask, "face_areas": lambda faces: [(1.0, 4.0)] * 2}
    rows, bare = journal["sample_faces"]([types.SimpleNamespace(GetFaces=lambda: faces)], 20)
    assert bare == [1]
    assert [r for r in rows if r[0] == 1] == [[1, 0.25, 5.0, 0.0], [1, 0.5, 5.0, 0.0],
                                              [1, 0.75, 5.0, 0.0]]  # fmt: skip

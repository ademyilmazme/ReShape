"""The feature history always comes: a candidate that raises is one that failed, and a spent time
budget returns the best verified history so far."""

from __future__ import annotations

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.Exception import ClassNotWrappedError
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.ShapeBuild import ShapeBuild_Edge

import reshape.recon.parametric as P
import reshape.recon.parametric_base as base
import reshape.recon.parametric_check as check
import reshape.recon.parametric_rounds as rounds
from reshape.core.errors import Cancelled
from reshape.core.issues import Issue, Severity
from reshape.kernel import ShapeHandle, inject_fault
from reshape.kernel.feature_geom import describe_solid
from reshape.kernel.guard import LOST, tried, watched
from reshape.kernel.queries import volume
from reshape.recon.workclock import Deadline

TOL = 0.05


@pytest.fixture(scope="module")
def drilled():
    """A 40 x 30 x 8 plate with a through hole d 6 and a blind hole d 5, 4 deep."""
    s = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 40.0, 30.0, 8.0).Shape()
    for x, z, r in ((12.0, -1.0, 3.0), (28.0, 4.0, 2.5)):
        tool = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, 15.0, z), gp_Dir(0, 0, 1)), r, 10.0)
        s = BRepAlgoAPI_Cut(s, tool.Shape()).Shape()
    return ShapeHandle.from_shape(s, "drilled")


def without_prisms(monkeypatch):
    """No plans of several prisms: these find the holes in the sections of the body."""
    monkeypatch.setattr(base.PS, "layered", lambda *args: ([], "switched off"))
    monkeypatch.setattr(base.PD, "in_directions", lambda *args: ())


def kinds(history):
    return [f.kind for f in history.features]


def test_with_nothing_wrong_it_is_an_extrusion_with_two_holes(drilled):
    h = P.build_history(drilled, tolerance_mm=TOL).history
    assert kinds(h) == ["extrude", "hole", "hole"]
    assert "out_of_time" not in h.verification


def test_the_replay_is_compared_with_the_solid_as_it_was(drilled, monkeypatch):
    """After the search a chamfer of an exact part was 0.027 mm beside itself, by the measure of
    points on it."""
    compared, inner = [], P.judge

    def judge(R, S, tol):
        compared.append(S)
        return inner(R, S, tol)

    monkeypatch.setattr(P, "judge", judge)
    P.build_history(drilled, tolerance_mm=TOL)
    assert compared
    assert not any(S.shape.IsPartner(drilled.shape) for S in compared)


def test_an_edge_without_its_curve_on_a_face_is_described():
    """A boolean had left such an edge in a file. Asking for that curve ended the process."""
    pin = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5.0, 20.0).Shape(), "pin")
    F, E = describe_solid(pin)
    (wall,) = [f for f in F if f.kind == "cylinder"]
    rim = next(e for e in E if len(e.faces) == 2 and not e.seam)
    index = pin.index
    edge, face = index.edge(index.edges[rim.index]), index.face(index.faces[wall.index])
    ShapeBuild_Edge().RemovePCurve(edge, face)
    _, E = describe_solid(pin)
    normals = dict(zip(E[rim.index].faces, E[rim.index].normals, strict=True))
    assert normals[wall.index] is None
    assert normals[next(f for f in rim.faces if f != wall.index)] is not None


def test_faces_that_the_kernel_does_not_come_back_from_stay(drilled):
    """ABC 8122: seven minutes in one call. A process begun anew leaves it out."""
    heard = []

    def tell(name):
        heard.append(name)
        return not name.startswith("without")

    with watched(tell):
        h = P.build_history(drilled, tolerance_mm=TOL).history
    assert h.verified
    assert any(name.startswith("without") for name in heard)
    assert any(LOST in r["reason"] for r in h.rejected)


@pytest.mark.parametrize("error", [TypeError("in method 'x'"), RuntimeError("Standard_Failure"),
                                   ClassNotWrappedError("Geom_Something")])  # fmt: skip
@pytest.mark.parametrize("call", ["defeature", "replay", "compare_solids"])
def test_an_error_in_a_kernel_call_costs_its_candidate_only(drilled, monkeypatch, call, error):
    def fails(*args, **named):
        raise error

    without_prisms(monkeypatch)
    for module in (P, check, rounds):
        monkeypatch.setattr(module, call, fails, raising=False)
    res = P.build_history(drilled, tolerance_mm=TOL)
    h = res.history
    assert h.verified
    assert kinds(h) == ["imported_body"]
    assert volume(res.solid) == pytest.approx(volume(drilled), rel=1e-12)
    why = " ".join(str(r["reason"]) for r in h.rejected)
    assert type(error).__name__ in why or str(error) in why


def test_a_base_recogniser_that_raises_leaves_the_features(drilled, monkeypatch):
    def fails(*args):
        raise StopIteration

    monkeypatch.setattr(base.PP, "extrusion", fails)
    monkeypatch.setattr(base.PP, "revolution", fails)
    monkeypatch.setattr(base.PS, "layered", fails)
    monkeypatch.setattr(base.PD, "in_directions", fails)
    h = P.build_history(drilled, tolerance_mm=TOL).history
    assert kinds(h) == ["imported_body", "hole", "hole"]
    assert h.verified
    assert any("StopIteration" in n for n in h.verification["attempts"][0]["base_notes"])


def test_a_failure_outside_every_candidate_gives_the_input_body(drilled, monkeypatch):
    monkeypatch.setattr(P, "take_rounds", lambda *a: 1 / 0)
    res = P.build_history(drilled, tolerance_mm=TOL)
    assert kinds(res.history) == ["imported_body"]
    assert res.solid is drilled
    assert "ZeroDivisionError" in res.history.source["not_parametrised"]


def test_a_request_to_stop_is_not_a_failure(drilled, monkeypatch):
    def stop(*args, **named):
        raise Cancelled(Issue("CANCELLED.REQUESTED", Severity.FATAL, "s", "stop"))

    monkeypatch.setattr(rounds, "defeature", stop)
    with pytest.raises(Cancelled):
        P.build_history(drilled, tolerance_mm=TOL)


def test_without_time_the_result_is_the_input_body(drilled):
    res = P.build_history(drilled, tolerance_mm=TOL, budget_s=0.0)
    assert res.history.verified
    assert res.history.verification["imported_input"]
    assert res.history.verification["out_of_time"]
    assert volume(res.solid) == pytest.approx(volume(drilled), rel=1e-12)


def test_when_time_runs_out_what_was_found_is_verified_and_kept(drilled, monkeypatch):
    """The time is up after the features were found, before the base is looked for."""
    over = iter([False])
    monkeypatch.setattr(Deadline, "over", lambda self: next(over, True))
    h = P.build_history(drilled, tolerance_mm=TOL).history
    assert h.verified
    assert kinds(h) == ["imported_body", "hole", "hole"]
    assert h.verification["out_of_time"] == ["the features", "the base"]


@pytest.mark.parametrize("switched_off", [True, False])
def test_a_feature_that_cannot_be_removed_costs_no_other(drilled, monkeypatch, switched_off):
    """The blind hole cannot be removed here: it stays in the body, the other one is a feature.
    The sections of the body show it all the same, unless that way is switched off."""
    if switched_off:
        without_prisms(monkeypatch)
    real = rounds.defeature

    def defeature(body, faces, sign=0):
        blind = [f for f in describe_solid(body)[0] if f.kind == "cylinder" and f.area < 100.0]
        if any(f.index in faces for f in blind):
            return None, "this one stays"
        return real(body, faces, sign)

    monkeypatch.setattr(rounds, "defeature", defeature)
    h = P.build_history(drilled, tolerance_mm=TOL).history
    assert h.verified
    assert kinds(h) == (["imported_body", "hole"] if switched_off else ["extrude", "hole", "hole"])
    assert h.features[-1].params["diameter"] == pytest.approx(6.0)
    (left,) = h.rejected
    assert left["kind"] == "hole"
    assert "this one stays" in left["reason"]


def test_tried_gives_the_value_or_the_reason():
    assert tried("a sum", sum, [1, 2]) == (3, "")
    got, why = tried("a division", lambda: 1 / 0)
    assert got is None
    assert why.startswith("ZeroDivisionError")
    with inject_fault("a named step", RuntimeError("OpenCASCADE Error [Standard_Failure] no")):
        got, why = tried("a named step", sum, [1, 2])
    assert got is None
    assert "Standard_Failure" in why

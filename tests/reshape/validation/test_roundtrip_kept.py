"""After the STEP round trip: which faces came back unchanged, what was shown of them before, and
the tolerances S4 reads there (report 39)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_NurbsConvert,
    BRepBuilderAPI_Transform,
)
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec, gp_Vec2d

from reshape.kernel import ShapeHandle, write_step
from reshape.kernel.certify import boundary_spans, span_summary
from reshape.kernel.facegeom import surface_deviation, surface_distance
from reshape.validation import check_step_roundtrip, roundtrip, selfint_rel
from reshape.validation.roundtrip import END_CARRY_MM, TRIM_CARRY_MM, _unchanged
from reshape.validation.selfint_rel import RelativeS4, _already_shown, relative_check


@pytest.mark.parametrize(
    ("move", "same"),
    [(0.0, True), (0.3 * TRIM_CARRY_MM, True), (4.0 * TRIM_CARRY_MM, False),
     (3.0 * END_CARRY_MM, False)],
)  # fmt: skip
def test_a_face_has_changed_when_one_of_its_trimming_curves_has(move, same):
    """By more than 2.5e-6 mm sideways."""
    a = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), "a")
    b = ShapeHandle.from_shape(BRepBuilderAPI_Copy(a.shape).Shape(), "b")
    idx, found = b.index, set()
    for e in (0, 1, 2, 3):  # two along u and two along v of the first face
        f = sorted(set(idx.edge_faces[e]))[0]
        edge, face = idx.edge(idx.edges[e]), idx.face(idx.faces[f])
        curve = BRep_Tool.CurveOnSurface(edge, face)[0]
        curve.Translate(gp_Vec2d(move, move))
        BRep_Builder().UpdateEdge(edge, curve, face, 0.01)
        kept = _unchanged(a, b, surface_deviation(a, b), None)
        assert kept >= set(range(6)) - {f}
        found.add(f in kept)
        curve.Translate(gp_Vec2d(-move, -move))
        BRep_Builder().UpdateEdge(edge, curve, face, 0.01)
    assert found == {same}


def test_only_unchanged_faces_keep_what_was_shown_of_them():
    """A face or a pair needs no second look when the check of the shape that was written left it
    clear; one that it left open, or that opens from a corner by less than the change allowed,
    does."""
    rel = RelativeS4("morph", None, None, kept=frozenset({0, 1, 2}))
    pairs, faces = [(0, 1), (0, 2), (1, 3)], [0, 1, 3]
    assert _already_shown(rel, pairs, faces) == set()  # the written shape was not examined
    rel.cache["s4_left"] = {("pair", 0, 2), ("face", 1)}
    assert _already_shown(rel, pairs, faces) == {("pair", 0, 1), ("face", 0)}


def test_what_was_shown_of_the_written_shape_is_not_examined_again(monkeypatch):
    """Only the face that changed and the pairs with it are."""
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5, 5, -5), gp_Dir(0, 0, 1)), 2.0, 30.0)
    cut = BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(10.0, 20.0, 5.0).Shape(), hole.Shape())
    h = ShapeHandle.from_shape(cut.Shape(), "part")
    n = len(h.index.faces)
    rel = RelativeS4("morph", h, h)
    first = relative_check(h, rel)
    assert first["verdict"] == "clear"
    assert first["basis_counts"]["shown_before"] == 0
    left = {c[1:] for c in rel.cache["s4_left"] if c[0] == "pair"}
    asked, check = [], selfint_rel.exact_check

    def counted(shape, rel, faces, pairs, *args, **kwargs):
        asked.append((faces, pairs))
        return check(shape, rel, faces, pairs, *args, **kwargs)

    monkeypatch.setattr(selfint_rel, "exact_check", counted)
    second = relative_check(h, rel.read_again(kept=frozenset(range(1, n))))
    assert second["verdict"] == "clear"
    ((faces, pairs),) = asked
    assert faces == [0]
    assert {ij for ij in pairs if 0 not in ij} <= left
    beside = [ij for shared in rel.cache["adj"] for ij in shared if 0 in ij]
    assert set(pairs) >= set(beside)
    assert len(beside) >= 5
    total = first["adjacent_pairs"]["total"]
    assert second["adjacent_pairs"]["shown_before"] >= total - len(pairs) > 0
    assert second["basis_counts"]["shown_before"] >= n - 1 + total - len(pairs)


def test_volume_and_area_are_compared_as_precisely_as_their_limits_ask():
    """A box that states 1e-7 mm allows no more than the least limit: integrals to 1e-9. One that
    states 0.01 mm allows 100 times what the integrals of the reports may be off."""
    box = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), "box")
    same = ShapeHandle.from_shape(BRepBuilderAPI_Copy(box.shape).Shape(), "same")
    change, limits, eps = roundtrip._mass_change(box, same)
    assert (change, limits, eps) == ((0.0, 0.0), (1e-6, 1e-6), roundtrip.MASS_FINE_EPS)
    for e in same.index.edges:
        BRep_Builder().UpdateEdge(same.index.edge(e), 0.01)
    loose = ShapeHandle.from_shape(same.shape, "loose")
    big = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.3).Shape(), "big")
    change, limits, eps = roundtrip._mass_change(loose, big)
    assert eps == roundtrip.MASS_EPS
    assert change == pytest.approx((0.01, 0.6 * 30.0 / 2200.0))
    assert limits == pytest.approx((2200.0 * 0.01 / 6000.0, 240.0 * 0.01 / 2200.0), rel=1e-3)


def test_s4_reads_the_file_with_the_proven_tolerances(tmp_path, monkeypatch):
    """A bar with a skew hole: the curve where the two cylinders meet is an approximation, and the
    reader states what it finds at a few of its points."""
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-10, 0, 14), gp_Dir(1, 0.1, 0.2)), 2.0, 30.0)
    bar = BRepPrimAPI_MakeCylinder(5.0, 30.0).Shape()
    h = ShapeHandle.from_shape(BRepAlgoAPI_Cut(bar, hole.Shape()).Shape(), "bar")
    judged, evaluate = {}, roundtrip.evaluate_strict

    def seen(back, *args, **kwargs):
        judged.update(back=back, s4=kwargs["s4_shape"])
        return evaluate(back, *args, **kwargs)

    monkeypatch.setattr(roundtrip, "evaluate_strict", seen)
    rt = check_step_roundtrip(h, tmp_path / "bar.step")
    assert rt.passed
    assert rt.strict.passed
    back, s4 = judged["back"], judged["s4"]
    assert rt.s4_tolerances["raised"] + rt.s4_tolerances["lowered"] > 0
    assert span_summary(*boundary_spans(s4))["tolerance_too_small"] == 0
    assert max(d for d, _ in surface_deviation(back, s4)) == 0.0
    assert rt.to_dict()["s4_tolerances"] == rt.s4_tolerances


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize(("moved", "passes"), [(0.0, True), (2e-5, False)])
def test_a_face_that_comes_back_elsewhere_fails(moved, passes, ordered, tmp_path, monkeypatch):
    """A wave of a face between edges that stay: vertices, volume and area do not tell. Also when
    the reader numbers the faces otherwise, as it does for every shape it has not read before."""
    box = BRepPrimAPI_MakeBox(30.0, 20.0, 10.0).Shape()
    h = ShapeHandle.from_shape(BRepBuilderAPI_NurbsConvert(box, True).Shape(), "box")
    for f in h.index.faces:
        Geom_BSplineSurface.DownCast(BRep_Tool.Surface(h.index.face(f))).IncreaseDegree(3, 3)
    read = roundtrip.read_step
    if ordered:
        write_step(h, tmp_path / "first.step")
        h = read(tmp_path / "first.step").handle

    def elsewhere(path, **kwargs):
        got = read(path, **kwargs).handle
        s = Geom_BSplineSurface.DownCast(BRep_Tool.Surface(got.index.face(got.index.faces[2])))
        n = gp_Vec(s.Pole(1, 1), s.Pole(4, 1)).Crossed(gp_Vec(s.Pole(1, 1), s.Pole(1, 4)))
        for (i, j), sign in (((2, 2), 1.0), ((3, 3), -1.0)):
            s.SetPole(i, j, s.Pole(i, j).Translated(n.Normalized().Multiplied(sign * moved)))
        return SimpleNamespace(handle=got)

    monkeypatch.setattr(roundtrip, "read_step", elsewhere)
    rt = check_step_roundtrip(h, tmp_path / "box.step")
    assert (rt.vertex_match == "mapshapes_order") is ordered
    assert rt.surfaces["exact"] == rt.surfaces["compared"] == 6
    assert rt.passed is passes, rt.reasons
    if not passes:
        assert 1e-6 < rt.surfaces["max_mm"] <= moved * (1 + 1e-9)
        assert any("face 3" in r or not ordered for r in rt.reasons)


SOLIDS = {
    "box": BRepPrimAPI_MakeBox(10.0, 20.0, 30.0),
    "cylinder": BRepPrimAPI_MakeCylinder(5.0, 30.0),
    "cone": BRepPrimAPI_MakeCone(5.0, 2.0, 10.0),
    "sphere": BRepPrimAPI_MakeSphere(5.0),
    "torus": BRepPrimAPI_MakeTorus(9.0, 2.0),
}


@pytest.mark.parametrize("kind", SOLIDS)
def test_a_surface_is_the_same_whatever_its_frame(kind, tmp_path):
    """The mirror image of a solid has frames of the other hand, which a STEP file cannot say:
    the surfaces come back in other parameters, a plane by 40 mm from point to point."""
    mirror = gp_Trsf()
    mirror.SetMirror(gp_Ax2(gp_Pnt(1, 2, 3), gp_Dir(0.3, 0.5, 0.8)))
    other = BRepBuilderAPI_Transform(SOLIDS[kind].Shape(), mirror, True).Shape()
    h = ShapeHandle.from_shape(other, kind)
    rt = check_step_roundtrip(h, tmp_path / "other.step")
    assert rt.passed, rt.reasons
    assert rt.surfaces["exact"] == rt.surfaces["compared"] == len(h.index.faces)
    # parameters aside, a surface that was moved or has another size is as far off as before
    for off, trsf in ((0.0, gp_Trsf()), (1e-4, gp_Trsf())):
        trsf.SetTranslation(gp_Vec(gp_Dir(0.2, 0.7, 0.4)).Multiplied(off))
        moved = BRepBuilderAPI_Transform(other, trsf, True).Shape()
        m = ShapeHandle.from_shape(moved, "moved")
        got = [surface_distance(h, k, m, k, 0.1) for k in range(len(h.index.faces))]
        assert {basis for _, basis in got} == {"exact"}
        assert (0.5 * off if off else 0.0) <= max(d for d, _ in got) <= off + 1e-12


def test_another_size_is_another_surface():
    for make, a, b in ((BRepPrimAPI_MakeCylinder, (5.0, 30.0), (5.001, 30.0)),
                       (BRepPrimAPI_MakeSphere, (5.0,), (5.001,)),
                       (BRepPrimAPI_MakeTorus, (9.0, 2.0), (9.0, 2.001)),
                       (BRepPrimAPI_MakeCone, (5.0, 2.0, 10.0), (5.001, 2.001, 10.0))):  # fmt: skip
        x, y = (ShapeHandle.from_shape(make(*p).Shape(), "solid") for p in (a, b))
        assert 9e-4 < surface_distance(x, 0, y, 0, 0.1)[0] < 5e-3


def test_faces_that_the_edges_do_not_tell_apart_are_not_compared():
    a = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), "a")
    b = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), "b")
    assert roundtrip._same_faces(a, b) == list(range(6))
    longer = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 20.0, 30.1).Shape(), "c")
    assert roundtrip._same_faces(a, longer) is None
    assert roundtrip._surfaces(a, longer, None)[0]["compared"] == 0

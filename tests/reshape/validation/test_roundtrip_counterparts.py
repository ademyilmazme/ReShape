"""Every face and edge of the solid that is read from the STEP file is compared with the one that
was written, in whatever order they come (report 39)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_NurbsConvert,
)
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.Geom import (
    Geom_BSplineCurve,
    Geom_BSplineSurface,
    Geom_Curve,
    Geom_TrimmedCurve,
)
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_HArray1OfPnt
from OCC.Core.TColStd import (
    TColStd_Array1OfInteger,
    TColStd_Array1OfReal,
    TColStd_HArray1OfReal,
)
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Shell, TopoDS_Solid, topods

from reshape.kernel import ShapeHandle
from reshape.validation import check_step_roundtrip, roundtrip


def _handle(shape, name="part") -> ShapeHandle:
    return ShapeHandle.from_shape(shape, name)


def _rounded():
    """A drilled box with rounded edges: faces whose edges are circles closed in themselves."""
    box = BRepPrimAPI_MakeBox(30.0, 20.0, 10.0).Shape()
    make, idx = BRepFilletAPI_MakeFillet(box), _handle(box).index
    for e in idx.edges:
        make.Add(2.0, topods.Edge(idx.edge(e)))
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(9, 10, -5), gp_Dir(0.1, 0, 1)), 3.0, 30.0)
    return BRepAlgoAPI_Cut(make.Shape(), hole.Shape()).Shape()


def _lens():
    """Two caps of spheres of other radii on one circle."""
    ball = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 5.0).Shape()
    other = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 4), 3.5).Shape()
    return BRepAlgoAPI_Fuse(ball, other).Shape()


def _split_ball():
    """A sphere in two faces: one surface, one circle between them."""
    ball = BRepPrimAPI_MakeSphere(5.0).Shape()
    top = BRepPrimAPI_MakeBox(gp_Pnt(-9, -9, 2), gp_Pnt(9, 9, 9)).Shape()
    halves = BRepAlgoAPI_Cut(ball, top).Shape(), BRepAlgoAPI_Common(ball, top).Shape()
    return BRepAlgoAPI_Fuse(*halves).Shape()


def _renumbered(h: ShapeHandle, seed: int) -> tuple[ShapeHandle, list[int]]:
    """The same solid with its faces in another order, and which face of it each one is."""
    order = np.random.default_rng(seed).permutation(len(h.index.faces)).tolist()
    build, shell, solid = BRep_Builder(), TopoDS_Shell(), TopoDS_Solid()
    build.MakeShell(shell)
    for k in order:
        build.Add(shell, h.index.face(h.index.faces[k]))
    shell.Closed(True)
    build.MakeSolid(solid)
    build.Add(solid, shell)
    return _handle(solid), [order.index(k) for k in range(len(order))]


PARTS = {"rounded": _rounded, "lens": _lens, "ball": _split_ball,
         "nurbs": lambda: BRepBuilderAPI_NurbsConvert(_rounded(), True).Shape()}  # fmt: skip


@pytest.mark.parametrize("part", PARTS)
def test_every_entity_finds_itself_in_another_order(part):
    from reshape.validation.counterparts import counterparts

    h = _handle(PARTS[part]())
    assert len(h.index.faces) == {"lens": 2, "ball": 2}.get(part, 27)
    for seed in range(3):
        other, faces = _renumbered(h, seed)
        of = counterparts(h, other)
        assert list(of.faces) == faces
        assert of.alike == ()
        for mine, partner, ids, get in ((h.index.edges, of.edges, other.index.edges, "edge"),
                                        (h.index.vertices, of.vertices, other.index.vertices,
                                         "vertex")):  # fmt: skip
            assert sorted(partner) == list(range(len(mine)))
            assert all(getattr(h.index, get)(x).IsSame(getattr(other.index, get)(ids[k]))
                       for x, k in zip(mine, partner, strict=True))  # fmt: skip


def _wedge():
    """A torus whose tube is larger than its ring, without the part that runs through itself."""
    axes = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeTorus(axes, 2.0, 5.0, -1.0, 1.0, 1.5).Shape()


def test_another_kind_of_surface_is_excused_in_any_order(tmp_path, monkeypatch):
    """Such a torus is written as a surface of revolution (S5 compares the kinds of the faces)."""
    h = _handle(_wedge())
    for seed in range(3):
        _read_as(monkeypatch, lambda got, seed=seed: _renumbered(got, seed)[0])
        rt = check_step_roundtrip(h, tmp_path / "wedge.step", criteria=("S1", "S2", "S3", "S5"))
        monkeypatch.undo()
        assert rt.passed, rt.reasons
        (changed,) = rt.representation
        assert h.index.surface_types[changed["face"] - 1] == "torus"
        assert (changed["in_memory"], changed["reimported"]) == ("torus", "revolution")
        assert rt.surfaces["compared"] == rt.surfaces["exact"] == len(h.index.faces)


def _read_as(monkeypatch, change) -> None:
    """The reader gives back what ``change`` makes of it."""
    read = roundtrip.read_step
    monkeypatch.setattr(roundtrip, "read_step", lambda path, **kwargs: SimpleNamespace(
        handle=change(read(path, **kwargs).handle)))  # fmt: skip


def _bend_edge(h: ShapeHandle, e: int, by: float) -> None:
    edge = h.index.edge(h.index.edges[e])
    curve = Geom_BSplineCurve.DownCast(BRep_Tool.Curve(edge)[0].Copy())
    curve.IncreaseDegree(3)
    curve.SetPole(2, curve.Pole(2).Translated(gp_Vec(by, by, by)))
    BRep_Builder().UpdateEdge(edge, Geom_Curve.DownCast(curve), 1e-4)


@pytest.mark.parametrize(("face", "edge", "said"), [
    (0.0, 0.0, []), (0.01, 0.0, ["lie off"]), (0.0, 2e-5, ["run beside"]),
    (0.01, 2e-5, ["lie off", "run beside"]),
])  # fmt: skip
def test_a_change_is_seen_beside_another_one(face, edge, said, tmp_path, monkeypatch):
    """A wave of a face between edges that stay, and an edge that no longer lies where it was: the
    vertices, the volume and the area do not tell. The second change must not hide the first."""
    box = BRepPrimAPI_MakeBox(30.0, 20.0, 10.0).Shape()
    h = _handle(BRepBuilderAPI_NurbsConvert(box, True).Shape())
    for f in h.index.faces:
        Geom_BSplineSurface.DownCast(BRep_Tool.Surface(h.index.face(f))).IncreaseDegree(3, 3)

    def changed(got):
        s = Geom_BSplineSurface.DownCast(BRep_Tool.Surface(got.index.face(got.index.faces[2])))
        n = gp_Vec(s.Pole(1, 1), s.Pole(4, 1)).Crossed(gp_Vec(s.Pole(1, 1), s.Pole(1, 4)))
        for (i, j), sign in (((2, 2), 1.0), ((3, 3), -1.0)):
            s.SetPole(i, j, s.Pole(i, j).Translated(n.Normalized().Multiplied(sign * face)))
        if edge:
            _bend_edge(got, 5, edge)
        return got

    _read_as(monkeypatch, changed)
    rt = check_step_roundtrip(h, tmp_path / "box.step", criteria=("S2", "S3", "S5"))
    assert rt.vertex_match == "nearest_neighbour"
    assert rt.surfaces["compared"] == rt.surfaces["exact"] == 6
    assert rt.curves["compared"] == 12
    assert rt.passed is not said, rt.reasons
    assert [s for s in ("lie off", "run beside") if any(s in r for r in rt.reasons)] == said
    assert len(rt.reasons) == len(said)


def test_a_face_that_moved_with_its_edges_is_named(tmp_path, monkeypatch):
    """The lid of a box 0.1 mm higher in the file: no edge of the other faces is where it was."""
    h = _handle(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape())
    _read_as(monkeypatch, lambda _: _handle(BRepPrimAPI_MakeBox(10.0, 20.0, 30.1).Shape()))
    rt = check_step_roundtrip(h, tmp_path / "box.step", criteria=("S1", "S2", "S3", "S5"))
    assert not rt.passed
    assert rt.surfaces["compared"] == 6
    lid = rt.surfaces["face"] - 1
    assert BRep_Tool.Surface(h.index.face(h.index.faces[lid])).Value(1.0, 2.0).Z() == 30.0
    assert rt.surfaces["max_mm"] == pytest.approx(0.1, abs=1e-9)
    assert any("1 face(s)" in r and f"face {lid + 1} by up to 0.1 mm" in r for r in rt.reasons)


def test_a_face_without_a_counterpart_is_a_mismatch(tmp_path, monkeypatch):
    drilled = _handle(BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(),
                                      BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5, 9, -1), gp_Dir(
                                          0, 0, 1)), 2.0, 40.0).Shape()).Shape())  # fmt: skip
    plain = _handle(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape())
    for h, back, text in ((drilled, plain, "of the written shape has no counterpart in the file"),
                          (plain, drilled, "of the re-imported shape has none")):  # fmt: skip
        with monkeypatch.context() as m:
            _read_as(m, lambda _, back=back: back)
            rt = check_step_roundtrip(h, tmp_path / "x.step", criteria=("S2", "S3"))
        assert not rt.passed
        assert rt.surfaces["compared"] == 6
        assert any("1 face(s)" in r and text in r for r in rt.reasons)


def _periodic_wall(first: float, last: float):
    """A prism on a sector of a periodic spline, whose edge runs from one period to another."""
    t = np.arange(12) * np.pi / 6
    r = 10.0 + 1.5 * np.cos(3 * t)
    poles = TColgp_Array1OfPnt(1, 12)
    for i, (x, y) in enumerate(zip(r * np.cos(t), r * np.sin(t), strict=True)):
        poles.SetValue(i + 1, gp_Pnt(x, y, 0.0))
    knots, mults = TColStd_Array1OfReal(1, 13), TColStd_Array1OfInteger(1, 13)
    for i in range(13):
        knots.SetValue(i + 1, float(i))
        mults.SetValue(i + 1, 1)
    curve = Geom_BSplineCurve(poles, knots, mults, 3, True)
    a, b = first * curve.Period(), last * curve.Period()
    p, q, o = curve.Value(a), curve.Value(b), gp_Pnt(0, 0, 0)
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(curve, a, b).Edge(),
                                   BRepBuilderAPI_MakeEdge(q, o).Edge(),
                                   BRepBuilderAPI_MakeEdge(o, p).Edge())  # fmt: skip
    face = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 5)).Shape()


@pytest.mark.parametrize(("first", "last"), [(0.1, 0.6), (0.6, 1.3), (0.75, 1.55)])
def test_an_edge_is_compared_past_the_end_of_its_period(first, last, tmp_path, monkeypatch):
    """The part of an edge that lies in the next period of its curve was compared with the end of
    the period: ten changed files passed with an edge up to 0.033 mm beside the written one."""
    h = _handle(_periodic_wall(first, last)).copy_for_update()
    clean = check_step_roundtrip(h, tmp_path / "wall.step", criteria=("S2", "S3", "S5"))
    assert clean.passed, clean.reasons
    middle = 0.5 * (first + last) * 12.0

    def moved(at):
        def change(got):
            """The curve of the edge pushed up by 0.05 mm at one of its poles."""
            edge = next(x for x in map(got.index.edge, got.index.edges) if "BSpline"
                        in BRep_Tool.Curve(x)[0].DynamicType().Name())  # fmt: skip
            curve, a, b = BRep_Tool.Curve(edge)
            curve = Geom_BSplineCurve.DownCast(curve.Copy())
            k = round(at) % curve.NbPoles() + 1
            curve.SetPole(k, curve.Pole(k).Translated(gp_Vec(0.0, 0.0, 0.05)))
            BRep_Builder().UpdateEdge(edge, Geom_Curve.DownCast(curve), 0.05)
            BRep_Builder().Range(edge, a, b)
            return got

        return change

    for at in (first * 12.0 + 1.5, middle, last * 12.0 - 1.5):  # poles whose hats lie inside
        with monkeypatch.context() as patch:
            _read_as(patch, moved(at))
            rt = check_step_roundtrip(h, tmp_path / "wall.step", criteria=("S2", "S3", "S5"))
        assert not rt.passed, at
        assert any("run beside" in r for r in rt.reasons), rt.reasons


@pytest.mark.parametrize("stem", [False, True])
def test_a_ball_with_an_opening_beside_its_seam_comes_back(stem, tmp_path):
    """Its seam and poles are written as a point; the reader draws the seam within 1e-5 mm of the
    surface, and the file was refused for that."""
    ball = BRepPrimAPI_MakeSphere(6.0).Shape()
    axis = gp_Ax2(gp_Pnt(0, 0, 0) if stem else gp_Pnt(-3, 0, 0), gp_Dir(-1, 0.2, 0.1))
    rod = BRepPrimAPI_MakeCylinder(axis, 1.5, 20.0).Shape()
    h = _handle((BRepAlgoAPI_Fuse if stem else BRepAlgoAPI_Cut)(ball, rod).Shape())
    rt = check_step_roundtrip(h, tmp_path / "ball.step", criteria=("S1", "S2", "S3", "S5"))
    assert rt.passed, rt.reasons
    assert not rt.inconclusive


def test_a_seam_that_is_drawn_elsewhere_on_the_same_ball(tmp_path):
    """The seam of a morphed ball runs beside the meridian where the sphere begins (0.12 mm in a
    bent cavity). The reader draws it there: the ball is the same, and it was refused."""
    h = _handle(BRepPrimAPI_MakeSphere(8.0).Shape()).copy_for_update()
    e = next(e for e, x in enumerate(h.index.edges)
             if not BRep_Tool.Degenerated(h.index.edge(x)))  # fmt: skip
    edge, ball = h.index.edge(h.index.edges[e]), BRep_Tool.Surface(h.index.face(h.index.faces[0]))
    _, a, b = BRep_Tool.Curve(edge)
    points, at = TColgp_HArray1OfPnt(1, 41), TColStd_HArray1OfReal(1, 41)
    for i, t in enumerate(np.linspace(a, b, 41).tolist()):
        at.SetValue(i + 1, t)
        side = 0.015 * np.sin(np.pi * (t - a) / (b - a))
        points.SetValue(i + 1, ball.Value(side, -np.pi / 2 + np.pi * (t - a) / (b - a)))
    make = GeomAPI_Interpolate(points, at, False, 1e-9)
    make.Perform()
    BRep_Builder().UpdateEdge(edge, Geom_Curve.DownCast(make.Curve()), 0.13)
    rt = check_step_roundtrip(h, tmp_path / "ball.step", criteria=("S2", "S3", "S5"))
    assert rt.passed, rt.reasons
    assert rt.curves["redrawn"]["edges"] == [e + 1]
    assert 0.11 < rt.curves["redrawn"]["max_mm"] < 0.13


@pytest.mark.parametrize("bent", [0.0, 2e-5])
def test_a_seam_that_the_file_does_not_hold(bent, tmp_path, monkeypatch):
    """A whole ball is written without its edges: the reader draws the seam on the surface, however
    far the written one lay beside it (a morphed ball: 0.0074 mm), and there it has to be."""
    ball = BRepBuilderAPI_NurbsConvert(BRepPrimAPI_MakeSphere(5.0).Shape(), True).Shape()
    h = _handle(ball).copy_for_update()

    def seam(shape):
        return next(e for e, x in enumerate(shape.index.edges)
                    if not BRep_Tool.Degenerated(shape.index.edge(x)))  # fmt: skip

    def bend(shape, by):
        edge = shape.index.edge(shape.index.edges[seam(shape)])
        curve = geomconvert.CurveToBSplineCurve(Geom_TrimmedCurve(*BRep_Tool.Curve(edge)))
        curve.SetPole(3, curve.Pole(3).Translated(gp_Vec(0.0, by, 0.0)))
        BRep_Builder().UpdateEdge(edge, Geom_Curve.DownCast(curve), 0.01)
        return shape

    bend(h, 0.01)
    _read_as(monkeypatch, lambda got: bend(got, bent) if bent else got)
    rt = check_step_roundtrip(h, tmp_path / "ball.step", criteria=("S2", "S3", "S5"))
    assert "EDGE_CURVE" not in (tmp_path / "ball.step").read_text()
    assert rt.passed is not bool(bent), rt.reasons
    if bent:
        assert any("run beside" in r and f"edge {seam(h) + 1} by" in r for r in rt.reasons)
    else:
        assert rt.curves["redrawn"]["edges"] == [seam(h) + 1]
        assert 1e-3 < rt.curves["redrawn"]["max_mm"] < 0.01


@pytest.mark.parametrize(("beside", "passes"), [(1e-5, True), (3e-5, False)])
def test_a_line_drawn_through_its_vertices_is_the_same_edge(beside, passes, tmp_path, monkeypatch):
    """The reader draws some lines anew that end beside their vertices (Fusion 142316: 1.1e-5 mm).
    Such a line may lie there, and nowhere else."""
    h = _handle(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape()).copy_for_update()
    edge = h.index.edge(h.index.edges[0])
    away = gp_Vec(1e-5, 0.0, 0.0)
    line = Geom_Curve.DownCast(BRep_Tool.Curve(edge)[0].Translated(away))
    BRep_Builder().UpdateEdge(edge, line, 2e-5)
    for vertex in (topexp.FirstVertex(edge), topexp.LastVertex(edge)):
        BRep_Builder().UpdateVertex(vertex, 2e-5)

    def redrawn(got):
        there = got.index.edge(got.index.edges[0])
        curve = BRep_Tool.Curve(there)[0].Translated(away.Multiplied(-beside / 1e-5))
        BRep_Builder().UpdateEdge(there, Geom_Curve.DownCast(curve), 2e-5)
        return got

    _read_as(monkeypatch, redrawn)
    rt = check_step_roundtrip(h, tmp_path / "line.step", criteria=("S2", "S3", "S5"))
    assert rt.passed is passes, rt.reasons
    if passes:
        assert rt.curves["redrawn"]["edges"] == [1]
        assert rt.curves["redrawn"]["max_mm"] == pytest.approx(beside, rel=1e-3)
        assert rt.curves["max_mm"] < 1e-9
    else:
        assert rt.curves["max_mm"] == pytest.approx(beside, rel=1e-3)
        assert any("run beside" in r and "edge 1 by up to 3e-05 mm" in r for r in rt.reasons)


def test_points_alone_are_no_proof(tmp_path, monkeypatch):
    """A surface no bound covers: the comparison says so, and the round trip is not a pass."""
    from reshape.validation import sameshape

    h = _handle(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape())
    exact = sameshape.surface_deviation

    def sampled(*args, **kwargs):
        got = exact(*args, **kwargs)
        return [*got[:4], (1e-12, "sampled"), got[5]]

    monkeypatch.setattr(sameshape, "surface_deviation", sampled)
    rt = check_step_roundtrip(h, tmp_path / "a.step", criteria=("S1", "S2", "S3", "S5"))
    assert rt.passed  # the distance of the surfaces themselves is one
    assert rt.surfaces["unproven"] == []
    assert rt.inconclusive == ()
    monkeypatch.setattr(sameshape, "surface_distance", lambda *_: (1e-12, "points"))
    rt = check_step_roundtrip(h, tmp_path / "b.step", criteria=("S1", "S2", "S3", "S5"))
    assert rt.surfaces["unproven"] == [5]
    assert rt.inconclusive == ("surfaces",)
    assert [i.code for i in rt.issues] == ["IO.STEP_ROUNDTRIP_UNPROVEN"]
    assert rt.issues[0].entities == (h.index.faces[4],)

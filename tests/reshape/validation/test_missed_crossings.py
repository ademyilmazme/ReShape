"""Shapes whose faces cross, or do not, that S4 judged wrongly before the review of report 39: whole
checks, each with its sound counterpart."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_NurbsConvert,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus
from OCC.Core.Geom import (
    Geom_BezierSurface,
    Geom_BSplineSurface,
    Geom_CylindricalSurface,
    Geom_Line,
    Geom_Plane,
)
from OCC.Core.Geom2d import Geom2d_BSplineCurve, Geom2d_Line
from OCC.Core.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d
from OCC.Core.TColgp import TColgp_Array1OfPnt2d, TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Edge, TopoDS_Shell, TopoDS_Vertex, TopoDS_Wire

from reshape.kernel import ShapeHandle, analyzer_report
from reshape.validation import facesep
from reshape.validation.facesep import face_injective
from reshape.validation.planar_si import absolute_s4
from reshape.validation.selfint_rel import RelativeS4, relative_check

CM = 1e-3
TURN = 2.0 * math.pi


def _shape(*parts) -> ShapeHandle:
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for p in parts:
        b.Add(c, p)
    return ShapeHandle.from_shape(c, "shape")


def _poles(P: np.ndarray) -> TColgp_Array2OfPnt:
    out = TColgp_Array2OfPnt(1, P.shape[0], 1, P.shape[1])
    for i, row in enumerate(P):
        for j, x in enumerate(row):
            out.SetValue(i + 1, j + 1, gp_Pnt(*map(float, x)))
    return out


def _bezier(P: np.ndarray):
    return Geom_BezierSurface(_poles(P))


def _vertex(p) -> TopoDS_Vertex:
    v = TopoDS_Vertex()
    BRep_Builder().MakeVertex(v, gp_Pnt(*map(float, p)), 1e-7)
    return v


def _within(surface, corners, made=()):
    """The face of ``surface`` inside a polygon of (u, v) points; ``made``: vertices it has in
    common with others, by the number of the corner."""
    bld, wire, own = BRep_Builder(), TopoDS_Wire(), dict(made)
    bld.MakeWire(wire)
    V = [own.get(n) or _vertex(surface.Value(*c).Coord()) for n, c in enumerate(corners)]
    for n, a in enumerate(corners):
        m = (n + 1) % len(corners)
        d = np.subtract(corners[m], a)
        line = Geom2d_Line(gp_Pnt2d(*map(float, a)), gp_Dir2d(*map(float, d)))
        ends = 0.0, float(np.linalg.norm(d))
        e = BRepBuilderAPI_MakeEdge(line, surface, V[n], V[m], *ends).Edge()
        breplib.BuildCurves3d(e)
        bld.Add(wire, e)
    face = BRepBuilderAPI_MakeFace(surface, 1e-7).Face().EmptyCopied()
    bld.Add(face, wire)
    return face


def _run(got: dict) -> str:
    return "clear" if got["verdict"] == "clear" else "never clear"


# -- at an edge -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("bulge", "verdict"), [(0.0, "clear"), (0.015, "never clear")])
def test_a_contact_within_the_tolerance_of_an_edge_is_not_passed(bulge, verdict):
    """The floor ends 0.01 mm before the wall, but its trimming curve bulges by 0.015 mm, as far
    as the edge's tolerance allows. Such a common point is no witness; it counted as nothing."""

    def part(bulge):
        floor = Geom_Plane(gp_Ax3(gp_Pnt(0, 0, 10), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)))
        face = _within(floor, [(0, 0), (14, 0), (14, 20), (0, 20)])
        ix = ShapeHandle.from_shape(face, "floor").index
        (e,) = [ix.edge(k) for k in ix.edges
                if all(abs(x - 14.0) < 1e-9 for x in _ends(ix.edge(k)))]  # fmt: skip
        poles = TColgp_Array1OfPnt2d(1, 3)
        for i, p in enumerate(((14, 0), (14 + 2.0 * bulge, 10), (14, 20))):
            poles.SetValue(i + 1, gp_Pnt2d(*map(float, p)))
        K, M = TColStd_Array1OfReal(1, 2), TColStd_Array1OfInteger(1, 2)
        for i, t in enumerate((0.0, 20.0)):
            K.SetValue(i + 1, t)
            M.SetValue(i + 1, 3)
        curve = Geom2d_BSplineCurve(poles, K, M, 2)
        BRep_Builder().UpdateEdge(e, curve, ix.face(ix.faces[0]), 1.02 * bulge + 1e-7)
        wall = Geom_Plane(gp_Ax3(gp_Pnt(14.01, 0, 0), gp_Dir(1, 0, 0), gp_Dir(0, 1, 0)))
        return _shape(face, _within(wall, [(0, 0), (20, 0), (20, 15), (0, 15)]))

    h, base = part(bulge), part(0.0)
    assert _run(absolute_s4(h)) == verdict
    out = relative_check(h, RelativeS4("morph", base, base))
    assert _run(out) == verdict, out["reasons"]
    assert not out["witnesses"]


def _ends(edge) -> tuple[float, float]:
    curve, a, b = BRep_Tool.Curve(edge)
    return curve.Value(a).X(), curve.Value(b).X()


# -- boxes ----------------------------------------------------------------------------------------


def test_a_ball_that_dips_into_the_side_of_a_ring_is_found():
    """The kernel's box of a torus ended up to 0.1 mm before it: the ball beside that box was
    never compared with the ring."""
    rng = np.random.default_rng(11)
    for _ in range(4):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        out = np.array([1.0, 0.0, 0.0])  # the ring's farthest point in x ...
        core = out - axis[0] * axis
        touch = 5.0 * core / np.linalg.norm(core) + 1.5 * out
        ring = BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*axis)), 5.0, 1.5).Shape()
        for deep, verdict in ((0.01, "intersecting"), (-0.01, "clear")):
            ball = gp_Pnt(*map(float, touch + (4.0 - deep) * out))  # ... and a ball beside it
            got = absolute_s4(_shape(ring, BRepPrimAPI_MakeSphere(ball, 4.0).Shape()))
            assert got["verdict"] == verdict, (axis, got["reasons"])


# -- one face -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("beyond_mm", "verdict"),
    [(-0.2, "clear"), (0.0, "clear"), (0.05, "never clear"), (0.3, "never clear")],
)
def test_a_band_that_runs_over_its_own_beginning_is_found(beyond_mm, verdict):
    """A cylinder is one-to-one by its type only as long as it goes round once."""
    surface = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 10.0)
    end = TURN + beyond_mm / 10.0
    if beyond_mm == 0.0:  # with a seam
        band = BRepBuilderAPI_MakeFace(surface, 0.0, end, 0.0, 4.0, 1e-7).Face()
    else:
        band = _within(surface, [(0.0, 0.0), (end, 0.0), (end, 4.0), (0.0, 4.0)])
    got = absolute_s4(_shape(band))["verdict"]
    assert (got != "clear") if verdict == "never clear" else (got == verdict)


ROUND = [(0, 0), (8, 0), (12, 8), (0, 14), (-12, 8), (-8, 0), (0, 0)]
EIGHT = [(0, 0), (24, 4), (-18, 24), (18, 24), (-24, 4), (0, 0), (0, 0)]


@pytest.mark.parametrize(("loop", "clear"), [(ROUND, True), (EIGHT, False)])
def test_a_patch_that_goes_all_the_way_round_meets_itself_only_at_its_seam(loop, clear):
    xy = np.array(loop, float)
    P = [[(*(s * p), z) for s, z in ((1.0, 0.0), (1.1, 4.0), (1.0, 8.0))] for p in xy]
    h = _shape(BRepBuilderAPI_MakeFace(_bezier(np.array(P)), 1e-7).Face())
    got, info = face_injective(h, 0, CM, work_cap=20_000)
    assert info["patches"] == 1
    assert info["wrap_u"]
    assert (got == "clear") is clear, info


def test_every_open_face_counts_not_only_those_listed(monkeypatch):
    monkeypatch.setattr(facesep, "FACE_STAGE_WORK", 0)  # nothing can be shown of any face
    n = 45
    faces = []
    for k in range(n):
        x, y = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], indexing="ij")
        P = np.stack([x + 3.0 * k, y, x * x + 0.3 * y * y], -1)
        faces.append(BRepBuilderAPI_MakeFace(_bezier(P), 1e-7).Face())
    got = absolute_s4(_shape(*faces))
    assert got["verdict"] == "inconclusive"
    assert got["exact_stages"]["faces"]["n_open"] == n


# -- two faces that share a vertex or an edge -----------------------------------------------------


@pytest.mark.parametrize(("deep", "verdict"), [(0.0, "clear"), (0.013, "intersecting")])
def test_a_small_face_bent_through_the_one_it_meets_at_a_corner(deep, verdict):
    """The end of a rib, 0.3 mm wide, over a floor of slope 0.02, 100 mm long. It was judged
    by samples 2 mm apart."""

    def shape(z):
        corner = _vertex((0, 0, 0))
        t = 0.3 * np.array([0.0, 0.5, 1.0])
        x, y = np.meshgrid(t, t, indexing="ij")
        P = np.stack([x, y, np.zeros((3, 3))], -1)
        P[1, 1, 2] = -4.0 * z  # the middle is z lower
        square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        n = np.array([0.02, 0.02, 1.0]) / math.sqrt(1.0008)
        floor = Geom_Plane(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(*n), gp_Dir(1.0, 0.0, -0.02)))
        wide = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
        return _shape(_within(_bezier(P), square, ((0, corner),)),
                      _within(floor, wide, ((0, corner),)))  # fmt: skip

    base = shape(0.0)
    assert len(base.index.vertices) == 7
    got = relative_check(shape(deep), RelativeS4("morph", base, base))
    assert got["verdict"] == verdict, got["reasons"]


def _sewn(tol: float, *surfaces) -> ShapeHandle:
    sew = BRepBuilderAPI_Sewing(tol)
    for s in surfaces:
        sew.Add(BRepBuilderAPI_MakeFace(s, 1e-7).Face())
    sew.Perform()
    h = ShapeHandle.from_shape(sew.SewedShape(), "sewn")
    assert sum(len(set(f)) == 2 for f in h.index.edge_faces) == 1
    return h


@pytest.mark.parametrize("gap", [0.004, 0.0])
@pytest.mark.parametrize("wedge", [60.0, 5.0, 0.5])
def test_a_thin_wedge_at_one_end_hides_no_crossing_at_the_other(wedge, gap):
    """Two strips sewn along 20 mm; at one end they meet at 60 degrees and cross again 0.3 mm
    from the edge. The band of the thinnest place of the edge used to count all along it."""

    def strip(z0, z1):
        t = np.linspace(0.0, 1.0, 5)
        B = np.array([[math.comb(4, i) * x**i * (1 - x) ** (4 - i) for i in range(5)] for x in t])
        Z = np.linalg.solve(B, np.array([[z0(x), z1(x)] for x in t]))
        return _bezier(np.array([[(t[i], 20.0 * j, Z[i, j]) for j in (0, 1)] for i in range(5)]))

    def up(x):
        return gap + x * math.tan(math.radians(60.0)) / 0.18 * (x - 0.3) * (x - 0.6)

    lean = math.tan(math.radians(wedge))
    h = _sewn(max(4 * gap, 1e-6), strip(lambda x: 0.0, lambda x: 0.0),
              strip(lambda x: gap + x * (lean + 0.5 * x), up))  # fmt: skip
    assert absolute_s4(h)["verdict"] == "intersecting"


def _knots(t):
    k, m = np.unique(t, return_counts=True)
    K, M = TColStd_Array1OfReal(1, len(k)), TColStd_Array1OfInteger(1, len(k))
    for i in range(len(k)):
        K.SetValue(i + 1, float(k[i]))
        M.SetValue(i + 1, int(m[i]))
    return K, M


@pytest.mark.parametrize(("dips", "verdict"), [(False, "clear"), (True, "intersecting")])
def test_a_wave_between_the_samples_is_found(dips, verdict):
    """A top of 100 x 60 mm with knots 0.1 mm apart at one spot beside its edge, where it dips
    through the wall below. Samples of the faces are millimetres apart."""

    def shape(moved):
        tu = np.r_[[0.0] * 4, np.arange(0.1, 1.0, 0.1), 30.0, 60.0, [100.0] * 4]
        tv = np.r_[[0.0] * 4, 15.0, np.arange(30.6, 32.0, 0.1), 45.0, [60.0] * 4]
        x, y = (np.array([t[i + 1 : i + 4].mean() for i in range(len(t) - 4)]) for t in (tu, tv))
        P = np.stack([*np.meshgrid(x, y, indexing="ij"), np.zeros((len(x), len(y)))], -1)
        if moved:
            P[(np.abs(P[..., 0] - 0.25) < 0.16) & (np.abs(P[..., 1] - 31.3) < 0.26)] += (
                -0.6,
                0,
                -0.5,
            )
        (ku, mu), (kv, mv) = _knots(tu), _knots(tv)
        top = Geom_BSplineSurface(_poles(P), ku, kv, mu, mv, 3, 3)
        wall = _bezier(np.array([[(0.0, y, z) for z in (0.0, -40.0)] for y in (0.0, 60.0)]))
        return _sewn(1e-6, top, wall)

    base = shape(False)
    got = relative_check(shape(dips), RelativeS4("morph", base, base))
    assert got["verdict"] == verdict, got["reasons"]


def _roof(ridge: float):
    """A pyramid of 10 x 8 x 6 mm whose tip is an edge of the length ``ridge``."""
    P = np.array([[0, 0, 0], [10, 0, 0], [10, 8, 0], [0, 8, 0],
                  [5 - ridge / 2, 4, 6], [5 + ridge / 2, 4, 6]], float)  # fmt: skip
    bld, V, E, shell = BRep_Builder(), [_vertex(p) for p in P], {}, TopoDS_Shell()

    def edge(i, j):
        if (j, i) in E:
            return E[j, i].Reversed()
        d = P[j] - P[i]
        n = float(np.linalg.norm(d))
        e = TopoDS_Edge()
        bld.MakeEdge(e, Geom_Line(gp_Pnt(*map(float, P[i])), gp_Dir(*map(float, d / n))), 1e-7)
        bld.Add(e, V[i].Oriented(TopAbs_FORWARD))
        bld.Add(e, V[j].Oriented(TopAbs_REVERSED))
        bld.Range(e, 0.0, n)
        E[i, j] = e
        return e

    bld.MakeShell(shell)
    for loop in ((0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 5), (2, 3, 4, 5), (3, 0, 4)):
        wire = TopoDS_Wire()
        bld.MakeWire(wire)
        for a, b in zip(loop, loop[1:] + loop[:1], strict=True):
            bld.Add(wire, edge(a, b))
        n = np.cross(P[loop[1]] - P[loop[0]], P[loop[2]] - P[loop[0]])
        n /= np.linalg.norm(n)
        at = Geom_Plane(gp_Pnt(*map(float, P[loop[0]])), gp_Dir(*map(float, n)))
        bld.Add(shell, BRepBuilderAPI_MakeFace(at, wire, True).Face())
    shell.Closed(True)
    solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    breplib.OrientClosedSolid(solid)
    return solid


@pytest.mark.parametrize("spline", [False, True])
@pytest.mark.parametrize(("ridge", "clear"), [
    (1.2e-7, True),  # shorter than the contact distance: a point
    (9e-6, True),
    (1e-4, False),  # neither a point nor long enough to tell the faces at its ends apart
    (1.1e-3, True),
    (1.0, True),
])  # fmt: skip
def test_the_faces_at_the_ends_of_a_very_short_edge_do_not_cross(ridge, clear, spline):
    s = _roof(ridge)
    h = _shape(BRepBuilderAPI_NurbsConvert(s, True).Shape() if spline else s)
    assert analyzer_report(h).valid
    assert absolute_s4(h)["verdict"] == ("clear" if clear else "inconclusive")

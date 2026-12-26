"""Closed freeform regions by sections (R5): a tube sliced across its span, each section a
closed planar curve anchored at its sharpest end (a corner where there is one), lofted and
refitted on the vertices as one surface closed in u."""

from __future__ import annotations

import numpy as np
import pytest
from rsbench import occ_utils as ou
from rsbench.synth.naca import section_points

from reshape.recon.anchors import chord_turning
from reshape.recon.bsurface import C0, PERIODIC
from reshape.recon.sections import fit_sections
from reshape.recon.slicing import RULED, cut_sections, edge_table, slice_loop, tube_body
from reshape.recon.spanaxis import ruled_axis, span_axis
from reshape.recon.tube import tube_topology


def _wire(points3d: np.ndarray):
    """One closed edge: a B-spline interpolating ``points3d`` (its first and last points are
    the same point: a corner there)."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCC.Core.GeomAPI import GeomAPI_Interpolate
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.TColgp import TColgp_HArray1OfPnt

    arr = TColgp_HArray1OfPnt(1, len(points3d))
    for i, p in enumerate(points3d, start=1):
        arr.SetValue(i, gp_Pnt(*map(float, p)))
    interp = GeomAPI_Interpolate(arr, False, 1e-9)
    interp.Perform()
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(interp.Curve()).Edge()).Wire()


def _loft(wires):
    from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections

    thru = BRepOffsetAPI_ThruSections(True, False, 1e-6)
    for w in wires:
        thru.AddWire(w)
    thru.Build()
    return thru.Shape()


def _airfoil(n_sec: int = 4, twist_deg: float = 25.0, span: float = 40.0, chord: float = 30.0):
    """A swept, twisted NACA 2412 blade between two planar ends: one lateral face, its seam a
    sharp trailing edge (each section one curve from the trailing edge round the leading edge
    back to it, a corner of about 160 degrees there)."""
    upper, lower = section_points(0.02, 0.4, 0.12, 31)
    loop = np.r_[lower[::-1], upper[1:]]  # TE, lower side, LE, upper side, TE
    wires = []
    for k, s in enumerate(np.linspace(0.0, 1.0, n_sec)):
        a = np.radians(twist_deg * s)
        c = chord * (1.0 - 0.25 * s)
        xy = (loop - [0.25, 0.0]) * c
        rot = xy @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        sweep = np.array([6.0 * s, 2.0 * s * s])
        wires.append(_wire(np.c_[rot + sweep, np.full(len(rot), span * s)]))
        del k
    return _loft(wires)


def _duct(n_sec: int = 5, height: float = 50.0):
    """A smooth duct: ellipses turning into circles along a bent centre line (one lateral face,
    no corner), closed by two planar ends."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Elips, gp_Pnt

    wires = []
    for s in np.linspace(0.0, 1.0, n_sec):
        ax = gp_Ax2(gp_Pnt(8.0 * s * s, 3.0 * s, height * s), gp_Dir(0, 0, 1),
                    gp_Dir(float(np.cos(0.6 * s)), float(np.sin(0.6 * s)), 0.0))  # fmt: skip
        e = BRepBuilderAPI_MakeEdge(gp_Elips(ax, 14.0 - 4.0 * s, 8.0 + 2.0 * s)).Edge()
        wires.append(BRepBuilderAPI_MakeWire(e).Wire())
    return _loft(wires)


def _lateral(shape, linear_mm: float, angular_rad: float = 0.3):
    """The lateral face's triangles of a tessellated solid between two planar ends z = const:
    ``(V, region triangles, topology)``."""
    m = ou.tessellate(shape, linear_mm, angular_rad)
    V, T = np.asarray(m.vertices, float), np.asarray(m.triangles)
    t = V[T]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    side = T[np.abs(n[:, 2]) < 0.999 * np.linalg.norm(n, axis=1)]
    vi, inv = np.unique(side, return_inverse=True)
    lt, P = inv.reshape(-1, 3), V[vi]
    topo = tube_topology(P, lt)
    assert topo is not None
    return P, lt, topo


def test_a_section_is_the_exact_intersection_of_the_mesh_edges():
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder

    P, lt, (a, b, holes) = _lateral(BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape(), 0.05)
    assert not holes
    axis = span_axis(P, a, b)
    assert axis is not None
    assert abs(abs(axis[2]) - 1.0) < 1e-9
    E, TE = edge_table(lt)
    got = slice_loop(P, E, TE, axis, 12.3 * float(np.sign(axis[2])))
    assert got is not None
    X, le = got
    assert np.allclose(X[:, 2], 12.3)
    r = np.linalg.norm(X[:, :2], axis=1)
    assert r.max() <= 10.0 + 1e-9  # on the chords, inside the circle
    assert r.min() > 10.0 - 0.05
    # each point on its own mesh edge, consecutive points on one triangle
    a_, b_ = P[E[le, 0]], P[E[le, 1]]
    cr = np.linalg.norm(np.cross(X - a_, b_ - a_), axis=1) / np.linalg.norm(b_ - a_, axis=1)
    assert cr.max() < 1e-9
    assert slice_loop(P, E, TE, axis, 40.0 * float(np.sign(axis[2]))) is None  # past the end


def test_a_corner_turns_by_its_angle_and_a_circle_by_its_curvature():
    s = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    circle = np.c_[np.cos(s), np.sin(s)] * 5.0
    th, ex = chord_turning(circle, 0.5)
    assert np.allclose(th, 0.5 / 5.0, rtol=0.01)  # kappa * w
    assert np.abs(ex).max() < 1e-3  # no corner anywhere
    up, down = np.linspace(0, 1, 50, endpoint=False), np.linspace(1, 0, 50, endpoint=False)
    zero, one = np.zeros(50), np.ones(50)
    square = np.concatenate([np.c_[up, zero], np.c_[one, up], np.c_[down, one], np.c_[zero, down]])
    th, ex = chord_turning(square, 0.1)
    corners = np.argsort(-ex)[:4]  # beside a corner the chords cut it, and turn less
    assert sorted(corners.tolist()) == [0, 50, 100, 150]
    assert np.allclose(ex[corners], 0.5 * np.pi)
    assert np.allclose(th[corners], 0.5 * np.pi)


def test_the_sections_of_a_blade_are_anchored_at_its_sharp_trailing_edge():
    P, lt, topo = _lateral(_airfoil(), 0.01, 0.2)
    tb = tube_body(P, lt, *topo)
    heights = np.linspace(tb.lo + 1e-3, tb.hi - 1e-3, 9)
    secs, outward = cut_sections(tb, heights, 0.01)
    assert outward  # the facets of a solid face away from the axis
    for sc in secs:
        # the anchor is the section's farthest point from its leading edge (the chord's end)
        far = np.linalg.norm(sc.xyz - sc.xyz[0], axis=1).max()
        chord = max(np.linalg.norm(sc.xyz - p, axis=1).max() for p in sc.xyz[::7])
        assert far == pytest.approx(chord, rel=0.02)
        assert sc.corner
        assert sc.u[0] == 0.0
        assert np.all(np.diff(sc.u) > 0.0)


@pytest.mark.slow
def test_a_blade_with_a_sharp_trailing_edge_is_one_c0_surface_seamed_there():
    blade = _airfoil()
    P, lt, topo = _lateral(blade, 0.01, 0.2)
    tol = 0.02
    res = fit_sections(P, lt, *topo, tol)
    assert res is not None
    assert res.surface.closure == C0
    assert res.surface.method == "sections"
    assert res.max_resid <= tol
    # the seam (u = 0) runs along the trailing edge, the seam edge of the blade's lofted face,
    # and the surface has the crease there
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods
    from scipy.spatial import cKDTree

    line = []
    faces = TopExp_Explorer(blade, TopAbs_FACE)
    while faces.More():
        face = topods.Face(faces.Current())
        edges = TopExp_Explorer(face, TopAbs_EDGE)
        while edges.More():
            edge = topods.Edge(edges.Current())
            if BRep_Tool.IsClosed(edge, face):  # the trailing edge
                c = BRepAdaptor_Curve(edge)
                for x in np.linspace(c.FirstParameter(), c.LastParameter(), 8000):
                    line.append(c.Value(float(x)).Coord())
            edges.Next()
        faces.Next()
    assert line
    v = np.linspace(0.15, 0.85, 8)
    surf = res.surface
    seam = surf.evaluate(np.zeros_like(v), v)
    assert cKDTree(np.asarray(line)).query(seam)[0].max() < tol
    _s, su0, sv0 = surf.derivatives(np.full_like(v, 1e-6), v, 1)
    _s, su1, sv1 = surf.derivatives(np.full_like(v, 1.0 - 1e-6), v, 1)
    n0, n1 = np.cross(su0, sv0), np.cross(su1, sv1)
    cos = (n0 * n1).sum(axis=1) / np.linalg.norm(n0, axis=1) / np.linalg.norm(n1, axis=1)
    assert np.all(cos < 0.0)  # the two sheets meet at the trailing edge's wedge


@pytest.mark.slow
def test_a_smooth_duct_is_one_periodic_surface():
    P, lt, topo = _lateral(_duct(), 0.01, 0.2)
    tol = 0.02
    res = fit_sections(P, lt, *topo, tol)
    assert res is not None
    assert res.surface.closure == PERIODIC
    assert res.max_resid <= tol


def _band(outline: np.ndarray, rows: int, at):
    """The wall of the closed ``outline`` (n, 2) in ``rows`` rows, its points by ``at(x, y, s)``:
    ``(P, triangles, topology)``."""
    n, k = len(outline), np.arange(len(outline))
    P = np.concatenate([at(*outline.T, s) for s in np.linspace(0.0, 1.0, rows + 1)])
    tri = [np.c_[j * n + k, j * n + (k + 1) % n, (j + 1) * n + (k + 1) % n] for j in range(rows)]
    tri += [np.c_[j * n + k, (j + 1) * n + (k + 1) % n, (j + 1) * n + k] for j in range(rows)]
    tri = np.concatenate(tri)
    return P, tri, tube_topology(P, tri)


def test_a_wall_too_low_for_more_sections_gets_more_spans_round_it():
    """A drafted wall half a millimetre high round a box with rounded corners."""
    a = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    r = (np.abs(c / 10.0) ** 8 + np.abs(s / 6.0) ** 8) ** -0.125
    P, tri, topo = _band(np.c_[r * c, r * s], 3, lambda x, y, h: np.c_[
        x * (1.0 - 0.01 * h), y * (1.0 - 0.017 * h), np.full(len(x), 0.5 * h)])  # fmt: skip
    res = fit_sections(P, tri, *topo, 0.05)
    assert res is not None
    assert res.max_resid <= 0.025


def test_a_short_duct_between_slanted_ends_is_cut_along_its_span_axis():
    """The ends are far enough apart along their own normal, and overlap along the duct."""
    a = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
    up = np.tan(np.radians([45.0, 30.0]))
    P, tri, topo = _band(np.c_[5.0 * np.cos(a), 4.0 * np.sin(a)], 12, lambda x, y, h: np.c_[
        x, y * (1.0 + 0.1 * h), (1.0 - h) * up[0] * x + h * (6.0 + up[1] * x)])  # fmt: skip
    assert (P[topo[0]][:, 2]).max() > (P[topo[1]][:, 2]).min()
    assert ruled_axis(P, tri, *topo[:2]) is None
    assert tube_body(P, tri, *topo) is not None
    assert tube_body(P, tri, *topo, RULED) is None
    res = fit_sections(P, tri, *topo, 0.05)
    assert res is not None
    assert res.max_resid <= 0.05


@pytest.mark.parametrize(("wide", "draft"), [(0.5, 0.0), (0.2, 0.02)])
def test_a_wall_with_a_deep_window_at_one_end_is_cut_along_its_rulings(wide, draft):
    """No plane across its span axis lies between the two ends, or those that do are all far from
    the rim that is left."""
    n, rows, k = 120, 16, np.arange(120)
    c, s = np.cos(2.0 * np.pi * k / n), np.sin(2.0 * np.pi * k / n)
    r = ((c / 10.0) ** 6 + (s / 6.0) ** 6) ** (-1.0 / 6.0)
    P = np.concatenate([np.c_[(r + draft * h) * c, (r + draft * h) * s, np.full(n, h)]
                        for h in np.linspace(0.0, 12.0, rows + 1)])  # fmt: skip
    top = np.where(np.abs(k - n // 2) < 0.5 * wide * n, 3, rows)
    j, i = np.nonzero(np.arange(rows)[:, None] < top)
    a, b = j * n + i, j * n + (i + 1) % n
    vi, inv = np.unique(np.r_[np.c_[a, b, b + n], np.c_[a, b + n, a + n]], return_inverse=True)
    P, tri = P[vi], inv.reshape(-1, 3)
    topo = tube_topology(P, tri)
    assert abs(ruled_axis(P, tri, *topo[:2])[2]) > 0.999
    assert (tube_body(P, tri, *topo) is None) == (wide > 0.4)
    assert tube_body(P, tri, *topo, RULED) is not None
    res = fit_sections(P, tri, *topo, 0.05)
    assert res is not None
    assert res.max_resid <= 0.025


def test_ends_that_no_plane_across_separates_have_no_span_axis():
    # an annulus: its two loops lie in one plane, so no station plane lies between them
    t = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    ring = np.c_[np.cos(t), np.sin(t), np.zeros_like(t)]
    P = np.concatenate([ring, 2.0 * ring])
    assert span_axis(P, np.arange(24), np.arange(24, 48)) is None
    # a tilted tube: the axis is the common normal of its parallel ends, not the line between
    # their centres
    Q = np.concatenate([ring, ring + [3.0, 0.0, 5.0]])
    axis = span_axis(Q, np.arange(24), np.arange(24, 48))
    assert np.allclose(axis, [0.0, 0.0, 1.0])


@pytest.mark.parametrize("closure", [PERIODIC, C0])
def test_a_closed_surface_is_solved_in_band_order_as_by_the_pivoting_lu(closure, monkeypatch):
    import scipy.sparse.linalg as spla

    import reshape.recon.freeform as ff
    from reshape.recon.tube import _full

    rng = np.random.default_rng(0)
    uv = rng.uniform(0.0, 1.0, (6000, 2))
    X = np.c_[np.cos(2 * np.pi * uv[:, 0]), np.sin(2 * np.pi * uv[:, 0]), 3.0 * uv[:, 1]]
    ku = _full(np.sort(rng.uniform(0.02, 0.98, 40)), closure)
    kv = _full(np.linspace(0.0, 1.0, 13)[1:-1], "")
    ext = np.array([6.3, 3.0])
    band = ff._solve(uv, X, ku, kv, ext, 1e-4, None, closure)
    monkeypatch.setattr(ff, "_factor", lambda M, ns, nv, c: spla.splu(M).solve)
    lu = ff._solve(uv, X, ku, kv, ext, 1e-4, None, closure)
    assert np.abs(band.poles - lu.poles).max() < 1e-9
    assert band.edf == pytest.approx(lu.edf, rel=1e-9)


def test_a_c0_surface_is_the_same_periodic_surface_in_opencascade():
    from reshape.kernel.build import bspline_surface
    from reshape.recon.bsurface import FreeformSurface
    from reshape.recon.tube import _full

    rng = np.random.default_rng(3)
    ku = _full(np.sort(rng.uniform(0.05, 0.95, 7)), C0)
    kv = np.r_[np.zeros(4), [0.4], np.ones(4)]
    poles = rng.normal(size=(len(ku) - 4, len(kv) - 4, 3))
    poles[-1] = poles[0]  # c0: the seam's pole columns are one
    fs = FreeformSurface(poles, ku, kv, np.zeros((1, 3)), np.zeros((1, 2)), "sections",
                         closure=C0)  # fmt: skip
    occ = bspline_surface(fs)
    assert occ.IsUPeriodic()  # a face round it is built as round a periodic one
    u, v = rng.uniform(0.0, 1.0, 40), rng.uniform(0.0, 1.0, 40)
    got = np.array([occ.Value(float(a), float(b)).Coord() for a, b in zip(u, v, strict=True)])
    assert np.abs(got - fs.evaluate(u, v)).max() < 1e-9

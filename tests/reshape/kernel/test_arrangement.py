"""B-Rep assembly from a surface arrangement (R4, ``kernel.arrangement``) on small parts: the
input is the tessellation of a known solid, its faces as regions and their exact surfaces as
fits (``recon.fits`` conventions)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
)
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeRevol, BRepPrimAPI_MakeSphere
from OCC.Core.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle, analyzer_report, arrangement, solid_report, tessellate
from reshape.kernel.arrangement import arrangement_solid, assemble, check_against_mesh
from reshape.kernel.arrangement_cells import _Flow
from reshape.kernel.arrangement_snap import _dist, regularize
from reshape.kernel.arrangement_surfaces import make_surfaces
from reshape.kernel.build import analytic_solid

TOL = 0.025


def _v(x) -> np.ndarray:
    return np.array(x.Coord(), float)


def _fit_of(face) -> tuple[str, dict]:
    """The exact surface of an OCC face in ``recon.fits`` conventions."""
    ad = BRepAdaptor_Surface(face)
    t = ad.GetType()
    if t == GeomAbs_Plane:
        pl = ad.Plane()
        n = _v(pl.Axis().Direction())
        return "plane", {"n": n, "d": float(n @ _v(pl.Location()))}
    if t == GeomAbs_Cylinder:
        c = ad.Cylinder()
        return "cylinder", {"p0": _v(c.Location()), "a": _v(c.Axis().Direction()),
                            "R": c.Radius()}  # fmt: skip
    if t == GeomAbs_Cone:
        c = ad.Cone()
        return "cone", {"apex": _v(c.Apex()), "a": _v(c.Axis().Direction()),
                        "beta": c.SemiAngle()}  # fmt: skip
    if t == GeomAbs_Torus:
        c = ad.Torus()
        return "torus", {"c": _v(c.Location()), "a": _v(c.Axis().Direction()),
                         "R": c.MajorRadius(), "r": c.MinorRadius()}  # fmt: skip
    if t == GeomAbs_Sphere:
        c = ad.Sphere()
        return "sphere", {"c": _v(c.Location()), "R": c.Radius()}
    raise AssertionError(f"no analytic surface: {t}")


def _case(shape, deflection: float = 0.05):
    """Mesh, face label per triangle and fits of ``shape``."""
    h = ShapeHandle.from_shape(shape, "truth")
    fm = tessellate(h, deflection, 0.3)
    V, T, labels = np.array(fm.vertices), np.array(fm.triangles), np.array(fm.face_index)
    fits = {int(r): _fit_of(h.index.face(h.index.faces[r])) for r in np.unique(labels)}
    return h, V, T, labels, fits


def _subdivided(V, T, labels, times: int):
    """Every triangle split into four, ``times`` times (shared edge midpoints welded)."""
    for _ in range(times):
        e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        uniq, inv = np.unique(e, axis=0, return_inverse=True)
        mid = len(V) + inv.reshape(3, -1).T  # midpoints of edges 01, 12, 20
        V = np.concatenate([V, 0.5 * (V[uniq[:, 0]] + V[uniq[:, 1]])])
        a, b, c = T.T
        m01, m12, m20 = mid.T
        T = np.concatenate([np.c_[a, m01, m20], np.c_[m01, b, m12], np.c_[m20, m12, c],
                            np.c_[m01, m12, m20]])  # fmt: skip
        labels = np.tile(labels, 4)
    return V, T, labels


def _deviation(a: ShapeHandle, b: ShapeHandle) -> float:
    from reshape.kernel import BRepDistance
    from reshape.kernel.sampling import area_samples

    pa, pb = area_samples(a, 1.0)[0], area_samples(b, 1.0)[0]
    return float(max(BRepDistance(b).distance(pa).distance.max(),
                     BRepDistance(a).distance(pb).distance.max()))  # fmt: skip


def _assert_closed_valid(h: ShapeHandle) -> None:
    assert analyzer_report(h).valid
    so = solid_report(h)
    assert so.n_solids == 1
    assert all(so.shells_closed)
    assert so.far_point_outside


def _edges(shape):
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = topods.Edge(ex.Current())
        c = BRepAdaptor_Curve(e)
        yield e, _v(c.Value(c.FirstParameter())), _v(c.Value(c.LastParameter()))
        ex.Next()


def _filleted_block():
    """A 40 x 30 x 20 block, its four vertical edges filleted with radius 5."""
    box = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
    mk = BRepFilletAPI_MakeFillet(box)
    for e, a, b in _edges(box):
        if np.allclose((b - a)[:2], 0.0):
            mk.Add(5.0, e)
    mk.Build()
    return mk.Shape()


def _revolved_part():
    """A turned part: bottom disk, cylinder R 20, cone to R 15, cylinder R 15, top disk; the
    bottom edge filleted (a torus)."""
    prof = [(0, 0), (20, 0), (20, 10), (15, 15), (15, 30), (0, 30)]
    poly = BRepBuilderAPI_MakePolygon()
    for x, z in prof:
        poly.Add(gp_Pnt(float(x), 0.0, float(z)))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    solid = BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()
    mk = BRepFilletAPI_MakeFillet(solid)
    for e, a, _ in _edges(solid):
        if abs(a[2]) < 1e-9 and abs(np.hypot(a[0], a[1]) - 20.0) < 1e-6:
            mk.Add(2.0, e)
    mk.Build()
    return mk.Shape()


def test_a_filleted_block_is_the_sharp_block_with_exact_fillets():
    truth, V, T, labels, fits = _case(_filleted_block())
    h, info = arrangement_solid(V, T, labels, fits, tol_mm=TOL, sew_tolerance_mm=1e-4)
    assert info["method"] == "arrangement", info
    _assert_closed_valid(h)
    # the topology of the part: 10 faces, 16 vertices; the fillets from the fillet builder
    assert len(h.index.faces) == 10
    assert len(h.index.vertices) == len(truth.index.vertices)
    att = info["arrangement"]["attempts"][-1]
    assert att["filleted_edges"] == 4
    assert not att["fillet_failed"]
    assert info["arrangement"]["blends"] == 4
    assert _deviation(h, truth) < 1e-3


def test_a_revolved_part_with_a_cone_and_a_torus():
    truth, V, T, labels, fits = _case(_revolved_part())
    kinds = sorted(k for k, _ in fits.values())
    assert kinds == ["cone", "cylinder", "cylinder", "plane", "plane", "torus"]
    h, info = arrangement_solid(V, T, labels, fits, tol_mm=TOL, sew_tolerance_mm=1e-4)
    assert info["method"] == "arrangement", info
    _assert_closed_valid(h)
    assert len(h.index.faces) == 6
    assert info["arrangement"]["blends"] == 1  # the torus is a fillet of the bottom edge
    assert _deviation(h, truth) < 1e-3


def test_mislabelled_boundary_triangles_do_not_change_the_topology():
    # the label assembly follows the region boundaries on the mesh; the arrangement takes its
    # edges from the surfaces, the triangles only vote for the cells
    truth, V, T, labels, fits = _case(BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape(), 0.5)
    V, T, labels = _subdivided(V, T, labels, 3)  # 128 triangles per face
    rng = np.random.default_rng(3)
    regions = sorted(fits)
    for r in regions[:3]:  # a few triangles of three faces carry a neighbour's label
        tris = np.flatnonzero(labels == r)
        labels[rng.choice(tris, 4, replace=False)] = regions[(regions.index(r) + 1) % 6]
    h, info = arrangement_solid(V, T, labels, fits, tol_mm=TOL, sew_tolerance_mm=1e-4)
    assert info["method"] == "arrangement", info
    assert len(h.index.faces) == 6
    assert len(h.index.vertices) == 8
    assert _deviation(h, truth) < 1e-6
    lab, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert lab is None or len(lab.index.faces) != 6 or len(lab.index.vertices) != 8


@pytest.mark.parametrize(("op", "centre", "labels_build"),
                         [(BRepAlgoAPI_Cut, (10.0, 0.0, 10.0), True),
                          (BRepAlgoAPI_Fuse, (0.0, 0.0, 10.0), False)])  # fmt: skip
def test_a_spherical_dimple_or_bump_on_an_edge(op, centre, labels_build):
    # the dimple's face crossed the pole of the sphere's fixed z axis; with the poles away from
    # the region and the side of its wires taken by the signed area it is the true face. Of the
    # bump (7/8 of a ball) every axis has a pole in or on the region: the label assembly gives
    # up. The arrangement's sphere face is a cell boundary in both
    box = BRepPrimAPI_MakeBox(20.0, 20.0, 10.0).Shape()
    shape = op(box, BRepPrimAPI_MakeSphere(gp_Pnt(*centre), 3.0).Shape()).Shape()
    truth, V, T, labels, fits = _case(shape)
    assert "sphere" in {k for k, _ in fits.values()}
    lab, linfo = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    if labels_build:
        assert lab is not None, linfo
        _assert_closed_valid(lab)
        assert len(lab.index.faces) == len(truth.index.faces)
        assert _deviation(lab, truth) < 1e-3
    else:
        assert lab is None
        assert "area is not the region's" in linfo["failed"]
    h, info = arrangement_solid(V, T, labels, fits, tol_mm=TOL, sew_tolerance_mm=1e-4)
    assert info["method"] == "arrangement", info
    _assert_closed_valid(h)
    assert len(h.index.faces) == len(truth.index.faces)
    assert _deviation(h, truth) < 1e-3


def test_a_freeform_region_goes_to_the_label_assembly():
    truth, V, T, labels, fits = _case(BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape(), 0.5)
    fits_without = {r: f for r, f in fits.items() if r != 0}  # region 0 left faceted
    h, info = arrangement_solid(V, T, labels, fits_without, tol_mm=TOL, sew_tolerance_mm=1e-4)
    assert info["method"] == "labels"
    assert info["arrangement_rejected"] == "a region without an analytic fit"
    assert h is not None
    assert info["labels"]["facet_faces"] > 0
    h2, info2 = arrangement_solid(V, T, labels, fits_without, tol_mm=TOL, sew_tolerance_mm=1e-4,
                                  fallback=False)  # fmt: skip
    assert h2 is None
    assert info2["method"] is None


def test_a_wrong_fit_is_rejected_by_the_mesh_check():
    truth, V, T, labels, fits = _case(_filleted_block())
    blend = next(r for r, (k, _) in fits.items() if k == "cylinder")
    k, g = fits[blend]
    wrong = {**fits, blend: (k, {**g, "R": g["R"] + 1.0})}  # a fillet radius 1 mm off
    shape, _ = assemble(V, T, labels, wrong, TOL)
    assert shape is not None  # a valid solid, but not the mesh
    h, info = arrangement_solid(V, T, labels, wrong, tol_mm=TOL, sew_tolerance_mm=1e-4,
                                fallback=False)  # fmt: skip
    assert h is None
    assert info["arrangement_rejected"] in ("mesh off the solid", "solid off the mesh")


def test_a_bite_out_of_a_thin_edge_is_found_between_the_vertices():
    """A wedge whose sharp edge lacks 10 mm between its ends: the solid is nowhere off the mesh and
    has all its vertices, but the middle of the mesh's long triangles is off the solid."""
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeWedge

    wedge = BRepPrimAPI_MakeWedge(2.0, 40.0, 20.0, 0.0).Shape()  # the edge at x = 0, y = 40
    _h, V, T, labels, fits = _case(wedge)
    assert check_against_mesh(wedge, V, T, labels, fits, 0.05)["ok"]
    bite = BRepPrimAPI_MakeBox(gp_Pnt(-1.0, 39.0, 5.0), gp_Pnt(3.0, 41.0, 15.0)).Shape()
    got = check_against_mesh(BRepAlgoAPI_Cut(wedge, bite).Shape(), V, T, labels, fits, 0.05)
    assert got["valid"]
    assert got["closed"]
    assert got["solid_to_mesh_mm"] < 0.05
    assert not got["ok"]
    assert got["reason"] == "mesh off the solid"
    assert 0.8 < got["mesh_to_solid_mm"] < 1.1


def test_nearly_coaxial_fits_get_one_axis():
    fits = {1: ("cylinder", {"p0": np.array([1e-6, 0.0, 0.0]), "a": np.array([3e-8, 0.0, 1.0]),
                             "R": 10.0}),
            2: ("cone", {"apex": np.array([0.0, 2e-6, -10.0]), "a": np.array([0.0, 0.0, 1.0]),
                         "beta": np.pi / 4}),
            3: ("plane", {"n": np.array([1e-7, 0.0, 1.0]), "d": 0.0})}  # fmt: skip
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = np.c_[np.cos(t), np.sin(t), np.zeros_like(t)]
    pts = {1: 10.0 * ring + [0, 0, 5.0], 2: 10.0 * ring, 3: 5.0 * ring}
    out, info = regularize(fits, pts, TOL)
    a1, a2 = out[1][1]["a"], out[2][1]["a"]
    assert abs(abs(a1 @ a2) - 1.0) < 1e-15
    off = out[2][1]["apex"] - out[1][1]["p0"]
    assert np.linalg.norm(off - (off @ a1) * a1) < 1e-12
    assert abs(abs(out[3][1]["n"] @ a1) - 1.0) < 1e-15
    assert info["snapped_axes"] >= 2


def _ring(r, z, n=48):
    """Points of circles of radii ``r`` at heights ``z`` about the global z axis."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.vstack([np.c_[q * np.cos(t), q * np.sin(t), np.full(n, h)]
                      for q, h in zip(r, z, strict=True)])  # fmt: skip


def _beside(kind, g, z=0.0):
    """How far the axis of a surface is from the global z axis at the height ``z``, in mm."""
    o, a = np.asarray(g[{"cylinder": "p0", "cone": "apex", "torus": "c"}[kind]]), g["a"]
    return float(np.hypot(*(o + (z - o[2]) / a[2] * a)[:2]))


def _turned_about(kind, g, centre, deg):
    """The surface turned about the line through ``centre`` along x."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    rot = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    key = {"cylinder": "p0", "cone": "apex", "torus": "c"}[kind]
    return kind, {**g, key: centre + rot @ (g[key] - centre), "a": rot @ g["a"]}


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_surface_that_hardly_knows_its_axis_does_not_move_the_axis_of_others(sign):
    """The chamfer of a flange, turned about the centre of the sphere through its two circles
    by an angle that its points, 0.004 mm off at random, do not notice."""
    z, noise = np.array([0.0, 0.0, 1.0]), np.random.default_rng(3)
    P = {1: _ring([15.0, 15.0], [0.0, 30.0]), 2: _ring([60.0, 60.0], [1.7, 13.0]),
         3: _ring([58.3, 60.0], [0.0, 1.7])}  # fmt: skip
    P = {r: p + noise.normal(0.0, 0.004, p.shape).clip(-0.01, 0.01) for r, p in P.items()}
    centre = np.array([0.0, 0.0, 60.0])  # of the sphere through the circles of 3 (59.15 + 0.85)
    fits = {1: ("cylinder", {"p0": np.zeros(3), "a": z, "R": 15.0}),
            2: ("cylinder", {"p0": np.zeros(3), "a": z, "R": 60.0}),
            3: _turned_about("cone", {"apex": np.array([0.0, 0.0, -58.3]), "a": z,
                                      "beta": np.pi / 4}, centre, 0.04)}  # fmt: skip
    assert _beside(*fits[3]) == pytest.approx(0.042, abs=0.001)
    fits[3][1]["a"] = sign * fits[3][1]["a"]  # (the direction of an axis has no sign)
    fits[3][1]["beta"] = sign * fits[3][1]["beta"]
    out, info = regularize(fits, P, TOL)
    assert info["snapped_axes"] == 3
    assert max(_beside(*out[r], h) for r in out for h in (0.0, 30.0)) < 0.002
    for r, (kind, g) in out.items():
        assert np.abs(_dist(kind, g, P[r])).max() < 0.013


def test_a_partial_surface_is_fitted_again_on_the_common_axis():
    """A quarter of a cylinder: its axis can go outward with its radius."""
    z, t = np.array([0.0, 0.0, 1.0]), np.radians(np.linspace(0.0, 90.0, 13))
    arc = np.vstack([np.c_[20.0 * np.cos(t), 20.0 * np.sin(t), 0.0 * t + h] for h in (0.0, 9.0)])
    off = 0.03 * np.array([1.0, 1.0, 0.0])
    P = {1: _ring([10.0, 10.0], [0.0, 30.0]), 2: arc}
    own = float(np.hypot(*(arc - off).T[:2]).mean())
    fits = {1: ("cylinder", {"p0": np.zeros(3), "a": z, "R": 10.0}),
            2: ("cylinder", {"p0": off, "a": z, "R": own})}  # fmt: skip
    assert np.abs(_dist("cylinder", fits[2][1], arc)).max() < 0.008
    out, info = regularize(fits, P, TOL)
    assert info["snapped_axes"] == 2
    assert out[2][1]["R"] == pytest.approx(20.0, abs=1e-6)
    assert max(_beside(*out[r]) for r in out) < 1e-6


def test_a_surface_beside_the_others_leaves_them_their_axis():
    """Exact surfaces stay exact when one that is not on their axis is near it."""
    z = np.array([0.0, 0.0, 1.0])
    P = {1: _ring([10.0, 10.0], [0.0, 30.0]), 2: _ring([14.0, 11.0], [30.0, 33.0]),
         3: _ring([20.0, 20.0], [0.0, 5.0]) + [0.12, 0.0, 0.0]}  # fmt: skip
    fits = {1: ("cylinder", {"p0": np.array([1e-6, 0.0, 0.0]), "a": z, "R": 10.0}),
            2: ("cone", {"apex": np.array([0.0, 1e-6, 44.0]), "a": -z, "beta": np.pi / 4}),
            3: ("cylinder", {"p0": np.array([0.12, 0.0, 0.0]), "a": z, "R": 20.0})}  # fmt: skip
    out, info = regularize(fits, P, TOL)
    assert info["snapped_axes"] == 2
    assert _beside(*out[1]) < 1e-6
    assert _beside(*out[2]) < 1e-6
    assert _beside(*out[3]) == pytest.approx(0.12, abs=1e-6)


def test_minimum_cut():
    # s=0 -> 1 (3), s -> 2 (1), 1 -> 2 (1), 1 -> t=3 (1), 2 -> t (3): max flow 3, {s, 1}
    f = _Flow(4)
    f.add(0, 1, 3.0)
    f.add(0, 2, 1.0)
    f.add(1, 2, 1.0, 1.0)
    f.add(1, 3, 1.0)
    f.add(2, 3, 3.0)
    assert f.source_side(0, 3, 1e-12) == [True, True, False, False]


@pytest.mark.parametrize("which", ["block", "revolved"])
def test_the_label_assembly_builds_the_same_parts(which):
    # both assemblies on the same input: the arrangement is never worse here
    shape = _filleted_block() if which == "block" else _revolved_part()
    truth, V, T, labels, fits = _case(shape)
    lab, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    arr, _ = arrangement_solid(V, T, labels, fits, tol_mm=TOL, sew_tolerance_mm=1e-4)
    assert arr is not None
    if lab is not None:
        assert _deviation(arr, truth) <= _deviation(lab, truth) + 1e-6


@pytest.mark.parametrize(("gaps", "method"), [
    ([0.2 * TOL, 1e-6], "labels"),  # merged intersections: each edge on its own two surfaces
    ([0.2 * TOL, 0.3 * TOL], "arrangement"),  # no better
    ([1e-6], "arrangement"),  # nothing to improve: the second assembly is not built
])  # fmt: skip
def test_of_two_accepted_solids_the_one_with_the_smaller_proven_gap_is_kept(
    gaps, method, monkeypatch
):
    _h, V, T, labels, fits = _case(_filleted_block())
    left = iter(gaps)
    monkeypatch.setattr(arrangement, "edge_gap", lambda _h: next(left))
    solid, info = arrangement_solid(V, T, labels, fits, tol_mm=TOL, sew_tolerance_mm=0.01)
    assert solid is not None
    assert info["method"] == method
    assert info["edge_gap_mm"] == min(gaps)
    assert next(left, None) is None


def test_the_seam_of_a_patch_is_kept_away_from_the_edges_of_the_part():
    """ABC 2062: the seam of a full cylinder ran 0.07 mm beside an edge and left a sliver."""
    g = {"p0": np.zeros(3), "a": np.array([0.0, 0.0, 1.0]), "R": 5.0}
    t = np.radians(np.arange(-20.0, 221.0, 10.0))
    P = np.column_stack([5.0 * np.cos(t), 5.0 * np.sin(t), np.zeros(len(t))])
    x = make_surfaces("cylinder", g, P, seam_of=P).prm["x"]
    assert np.allclose(x, [np.cos(np.radians(280.0)), np.sin(np.radians(280.0)), 0.0])

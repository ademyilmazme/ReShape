"""Exact hull separation of S4 (1.1): thin gaps, shared edges, trimmed periodic faces and
crossing faces (never ``clear``)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound, topods

from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import edge_wedge_deg, face_patches, native
from reshape.kernel.selfint import SIGeometry
from reshape.validation.hullsep import CLEAR, UNDECIDED, HullSeparation
from reshape.validation.hullstage import hull_stage
from reshape.validation.selfint import SIParams
from reshape.validation.sharedband import (
    OPENS_MM,
    TIGHT_MM,
    TOUCH_MM,
    Boundary,
    band_sag,
    opening,
)


def _handle(shape) -> ShapeHandle:
    return ShapeHandle.from_shape(shape, "test", prefix="res")


def _faces(shape):
    out, exp = [], TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        out.append(topods.Face(exp.Current()))
        exp.Next()
    return out


def _compound(*faces):
    comp, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(comp)
    for f in faces:
        b.Add(comp, f)
    return comp


def _face_near(h: ShapeHandle, z: float) -> int:
    """Index of the planar face whose centre has the given z."""
    for k in range(len(h.index.faces)):
        fp = face_patches(h, k)
        X = fp.ctrl[..., :3] / fp.ctrl[..., 3:4]
        if abs(X[..., 2].mean() - z) < 1e-9 and abs(X[..., 2].max() - X[..., 2].min()) < 1e-9:
            return k
    raise AssertionError(z)


def test_thin_gap_far_below_the_sample_spacing_is_clear():
    # two 100 x 100 plates 0.01 mm apart: the frozen rule samples at about 2 % of the diagonal
    top = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0.01), 100, 100, 1).Shape())
    bot = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, -1), 100, 100, 1).Shape())
    h = _handle(_compound(*top, *bot))
    i, j = _face_near(h, 0.01), _face_near(h, 0.0)
    status, info = HullSeparation(h).pair(min(i, j), max(i, j), 1e-3)
    assert status == CLEAR, info


def test_gap_below_the_clear_margin_is_not_clear():
    top = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0.0005), 10, 10, 1).Shape())
    bot = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, -1), 10, 10, 1).Shape())
    h = _handle(_compound(*top, *bot))
    i, j = _face_near(h, 0.0005), _face_near(h, 0.0)
    status, _ = HullSeparation(h).pair(min(i, j), max(i, j), 1e-3, time_cap_s=5)
    assert status == UNDECIDED


def test_crossing_faces_are_never_clear():
    a = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10, 10, 10).Shape())
    b = _faces(BRepPrimAPI_MakeBox(gp_Pnt(5, 5, 5), 10, 10, 10).Shape())
    h = _handle(_compound(*a, *b))
    hs = HullSeparation(h)
    # the top face of a (z = 10) crosses the side faces of b
    top = _face_near(h, 10.0)
    statuses = {
        hs.pair(min(top, k), max(top, k), 1e-3, time_cap_s=5)[0] for k in range(6, 12) if k != top
    }
    assert UNDECIDED in statuses


def test_adjacent_faces_of_a_solid_with_a_trimmed_cylinder():
    box = BRepPrimAPI_MakeBox(40, 30, 20).Shape()
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20, 15, -1), gp_Dir(0, 0, 1)), 5, 22).Shape()
    h = _handle(BRepAlgoAPI_Cut(box, cyl).Shape())
    pe, pv = SIGeometry(h).adjacency()
    hs = HullSeparation(h)
    for (i, j), edges in pe.items():
        wedge = min(edge_wedge_deg(h, e, i, j) for e in edges)
        assert 0.0 < wedge <= 180.0
        band = max(0.05, 1e-3 / math.sin(math.radians(wedge) / 2))
        status, info = hs.pair(i, j, 1e-3, edges=edges, vertices=pv.get((i, j), []), band=band)
        assert status == CLEAR, ((i, j), info)


def test_coplanar_neighbours_clear_with_a_margin_as_wide_as_the_band_minimum():
    # two boxes fused without unifying: coplanar faces meet at 180 deg. With the band equal to
    # eps + clear_margin, patches just beyond band - sag were neither in the band nor separable
    # (SimJEB 515 round trip, 1.2: 724207 open pairs at the pair cap)
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse

    from reshape.validation.sharedband import hull_band

    a = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10, 10, 5).Shape()
    b = BRepPrimAPI_MakeBox(gp_Pnt(10, 0, 0), 10, 10, 5).Shape()
    h = _handle(BRepAlgoAPI_Fuse(a, b).Shape())
    pe, pv = SIGeometry(h).adjacency()
    hs = HullSeparation(h)
    cm = 0.05
    flat = [(ij, e) for ij, e in pe.items() if min(edge_wedge_deg(h, k, *ij) for k in e) > 179.0]
    assert flat
    for (i, j), edges in flat:
        wedge = min(edge_wedge_deg(h, e, i, j) for e in edges)
        band = hull_band({"eps_mm": 0.0, "wedge_deg": wedge}, cm, 1.0)
        assert band >= cm / 0.75 - 1e-12
        status, info = hs.pair(i, j, cm, edges=edges, vertices=pv.get((i, j), []), band=band,
                               time_cap_s=10)  # fmt: skip
        assert status == CLEAR, ((i, j), info)


def test_periodic_conversion_covers_the_face_domain():
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5, 10).Shape()
    h = _handle(cyl)
    k = next(k for k, t in enumerate(h.index.surface_types) if t == "cylinder")
    fp = face_patches(h, k)
    u0, u1, _v0, _v1 = fp.bounds
    assert fp.rect[:, 0].min() == pytest.approx(u0)
    assert fp.rect[:, 1].max() == pytest.approx(u1)
    assert (fp.ctrl[..., 3] > 0).all()  # pieces of 1/16 turn keep positive weights
    assert len(fp.trim)
    assert fp.perr[:, 0].max() < 1e-3


def test_sewn_shell_pairs_are_clear():
    faces = _faces(BRepPrimAPI_MakeBox(10, 10, 10).Shape())
    sew = BRepBuilderAPI_Sewing(1e-6)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    h = _handle(sew.SewedShape())
    pe, pv = SIGeometry(h).adjacency()
    hs = HullSeparation(h)
    n = len(h.index.faces)
    for i in range(n):
        for j in range(i + 1, n):
            adj = (i, j) in pe or (i, j) in pv
            status, info = hs.pair(
                i,
                j,
                1e-3,
                edges=pe.get((i, j), []),
                vertices=pv.get((i, j), []),
                band=0.05 if adj else None,
            )
            assert status == CLEAR, ((i, j), info)


def test_non_adjacent_reference_contact_is_reported_not_raised():
    # a 1 mm sphere 0.8 um above a plate: a point near-contact (inside the 1 um clear margin)
    # that the reference already has; the result is the reference itself, so both are open in
    # the same small region (1.1 regression: the non-adjacent pair has no band, which the
    # reference-contact message formatted)
    def build(prefix):
        ball = _faces(BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 1.0008), 1).Shape())
        plate = _faces(BRepPrimAPI_MakeBox(gp_Pnt(-5, -5, -1), 10, 10, 1).Shape())
        return ShapeHandle.from_shape(_compound(*ball, *plate), "test", prefix=prefix)

    res, base = build("res"), build("ref")
    k = _face_near(res, 0.0)
    i, j = min(0, k), max(0, k)  # the sphere is face 0
    rel = SimpleNamespace(cache={"adj": ({}, {})}, base=base)
    out = hull_stage(res, rel, 1.0, [(i, j)], [], SIParams(), lambda: None, {})
    assert out["non_adjacent_cleared"] == []
    assert out["open"] == []
    (rc,) = out["reference_contacts"]
    assert rc["adjacent"] is False
    assert rc["faces"] == [i + 1, j + 1]
    assert "clear margin" in rc["how"]


def test_separate_shared_edges_have_no_boundary_between_them():
    # two shared edges 10 mm apart: a patch midway between them is not at the shared boundary
    # (joined end to end, the edges had a straight segment through it)
    from reshape.validation.hullcells import _Cells
    from reshape.validation.sharedband import Boundary

    edges = [np.array([[0.0, 0, 0], [0.0, 5, 0]]), np.array([[10.0, 5, 0], [10.0, 0, 0]])]
    b = Boundary(edges, 0.005, 0.05)

    def patch(x, y):
        g = np.array([[[x + a, y + c, 0.0, 1.0] for c in (0.0, 0.01)] for a in (0.0, 0.01)])
        return _Cells.of(g[None], np.array([[0.0, 1, 0, 1]]), np.zeros((1, 2)))

    assert b.beside(patch(0.0, 2.0), None, 0).in_band.all()  # on the first edge
    assert b.beside(patch(9.99, 2.0), None, 0).in_band.all()  # on the second
    assert not b.beside(patch(5.0, 5.0), None, 0).in_band.any()  # on the segment that is no edge


def _strips(gap):
    """Two flat strips leaving one corner along x: B's distance from A at ``x`` is ``gap(x)``
    (two bicubic-in-x Bezier patches, 1 mm wide)."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCC.Core.Geom import Geom_BezierSurface
    from OCC.Core.TColgp import TColgp_Array2OfPnt

    comp, bld = TopoDS_Compound(), BRep_Builder()
    bld.MakeCompound(comp)
    t = np.linspace(0.0, 1.0, 5)
    B = np.array([[math.comb(4, i) * x**i * (1 - x) ** (4 - i) for i in range(5)] for x in t])
    for side, z in ((-1.0, np.zeros(5)), (1.0, np.linalg.solve(B, [gap(x) for x in t]))):
        P = TColgp_Array2OfPnt(1, 5, 1, 2)
        for i in range(5):
            for j, y in enumerate((-0.5, 0.5)):
                P.SetValue(i + 1, j + 1, gp_Pnt(float(t[i]), y, float(z[i]) if side > 0 else 0.0))
        bld.Add(comp, BRepBuilderAPI_MakeFace(Geom_BezierSurface(P), 1e-7).Face())
    return ShapeHandle.from_shape(comp, "strips")


def test_faces_leaving_a_corner_in_one_direction_are_decided_by_not_touching():
    # the gap grows as the square of the distance from the shared corner line and is below the
    # clear margin until 0.1 mm: neither inside the band nor separable by the margin (SimJEB
    # 345, 459). They do not touch: clear
    corner = [np.array([0.0, y, 0.0]) for y in np.linspace(-0.5, 0.5, 21)]
    h = _strips(lambda x: 0.1 * x * x)
    st, info = HullSeparation(h).pair(0, 1, 1e-3, vertices=corner, band=0.1)
    assert st == CLEAR, info
    assert info["near_apart"] > 0


def _beside_corner(gap, **kw):
    """The strips judged with the whole corner line as what they share and the narrowest band."""
    hs, line = HullSeparation(_strips(gap)), np.array([[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]])

    def boundary(_edges, *, band, near, sag=None, **_kw):
        return Boundary([line], sag or band_sag(band), band, near)

    hs.boundary = boundary
    return hs.pair(0, 1, 1e-3, band=TIGHT_MM, near=1.0, **kw)


def test_tangent_edges_at_a_corner_are_decided_down_to_the_tolerance_band():
    # a fillet of 6 mm that ends on a flat face: closer than the touch distance (1e-5 mm) up to
    # 0.011 mm from their corner, far beyond the band of its tolerance (ABC 2238)
    st, info = _beside_corner(lambda x: x * x / 12.0)
    assert st == CLEAR, info
    assert info["work"] < 100_000
    assert info["opens"] > 0  # listed: the STEP round trip judges such a pair again


@pytest.mark.parametrize("gap", [
    lambda x: 5.0 * x**2 * (0.02 - x),  # through the other strip 0.02 mm from the corner
    lambda x: 5.0 * x**2 * (0.002 - x),
    lambda x: 100.0 * x**2 * (x - 0.02) ** 2,  # touches it there
    lambda x: 100.0 * x**2 * (x - 0.002) ** 2,
    lambda x: 1e-4 * x**2,  # opens, but by less than is asked
])  # fmt: skip
def test_strips_that_meet_again_close_to_their_corner_are_not_clear(gap):
    st, info = _beside_corner(gap, work_cap=100_000)
    assert st == UNDECIDED, info


def test_the_distance_asked_for_opens_from_the_shared_boundary():
    r = np.array([TIGHT_MM, 0.5 * OPENS_MM, OPENS_MM, 1.0])
    assert opening(r) == pytest.approx([1e-9, 0.25 * TOUCH_MM, TOUCH_MM, TOUCH_MM])


def test_faces_that_touch_again_beside_their_corner_stay_undecided():
    # the same corner, but the second strip dips back to the first one at x = 0.2 (inside the
    # zone where no clearance is asked) and through it
    corner = [np.array([0.0, y, 0.0]) for y in np.linspace(-0.5, 0.5, 21)]
    for low in (0.0, -2e-4):
        h = _strips(lambda x, low=low: 0.4 * x * (x - 0.2) ** 2 + low * x * (1 - x) * 6.0)
        st, info = HullSeparation(h).pair(0, 1, 1e-3, vertices=corner, band=0.1,
                                          work_cap=200_000)  # fmt: skip
        assert st == UNDECIDED, (low, info)


def test_the_angles_of_a_halved_rational_arc_are_exact():
    # a cylinder's patches are rational in u: their halves end at the closed form's angles
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder

    from reshape.validation.hullcells import _Cells, halve

    h = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(10.0, 4.0).Shape(), "c")
    k = h.index.surface_types.index("cylinder")
    fp = face_patches(h, k)
    c = _Cells.of(fp.ctrl, fp.rect, np.zeros((len(fp.ctrl), 2)), arc=fp.arc_of(fp.rect))
    for way in 3 * (0, 1):
        every = np.arange(len(c))
        c = halve(c, None, every, every >= 0, np.full(len(c), way))[0]
    assert len(c) == 64 * len(fp.ctrl)
    s = BRep_Tool.Surface(h.index.face(h.index.faces[k]))
    worst = 0.0
    for net, r in zip(c.P, native(c.rect, c.arc), strict=True):
        for i, u in ((0, r[0]), (-1, r[1])):
            for j, v in ((0, r[2]), (-1, r[3])):
                x = net[i, j, :3] / net[i, j, 3]
                worst = max(worst, float(np.linalg.norm(
                    x - np.array(s.Value(float(u), float(v)).Coord()))))  # fmt: skip
    assert worst < 1e-9


def test_a_contact_is_inherited_only_where_the_same_points_touched():
    # two crossing strips: the reference touches at one place; the result touches there and at a
    # second place. The faces are the same two, the second contact is new
    from reshape.validation.witness import reference_gap

    def lens(a, b):  # B's height over A: zero at x = a and at x = b
        return lambda x: 4.0 * (x - a) ** 2 * (x - b) ** 2

    before, after = _strips(lambda x: 4.0 * (x - 0.25) ** 2 * 0.3), _strips(lens(0.25, 0.75))
    geo, ref = SIGeometry(after), SIGeometry(before)
    for x, inherited in ((0.25, True), (0.75, False)):
        p = np.array([x, 0.1, 0.0])
        gap = reference_gap(geo, ref, 0, p, 1, p)
        assert gap is not None
        assert (gap < 1e-3) == inherited, (x, gap)

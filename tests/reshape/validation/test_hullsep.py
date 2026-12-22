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
from reshape.kernel.bezier import edge_wedge_deg, face_patches
from reshape.kernel.selfint import SIGeometry
from reshape.validation.hullsep import CLEAR, UNDECIDED, HullSeparation, hull_stage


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

    from reshape.validation.hullsep import _hull_band

    a = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10, 10, 5).Shape()
    b = BRepPrimAPI_MakeBox(gp_Pnt(10, 0, 0), 10, 10, 5).Shape()
    h = _handle(BRepAlgoAPI_Fuse(a, b).Shape())
    pe, pv = SIGeometry(h).adjacency()
    hs = HullSeparation(h)
    cm = 0.05
    flat = [(ij, e) for ij, e in pe.items() if min(edge_wedge_deg(h, k, *ij) for k in e) > 179.0]
    assert flat
    for (i, j), edges in flat:
        band, _info = _hull_band(h, {}, edges, i, j, cm, 1.0)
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
    p = SimpleNamespace(clear_margin=1e-3, rho_h=1.0)
    d = np.zeros(len(res.index.faces))
    out = hull_stage(res, rel, None, [(i, j)], [], p, lambda: None, None, d)
    assert out["non_adjacent_cleared"] == []
    assert out["open"] == []
    (rc,) = out["reference_contacts"]
    assert rc["adjacent"] is False
    assert rc["faces"] == [i + 1, j + 1]
    assert "clear margin" in rc["how"]


def test_separate_shared_edges_have_no_boundary_between_them():
    # two shared edges 10 mm apart: a patch midway between them is not at the shared boundary
    # (joined end to end, the edges had a straight segment through it)
    from reshape.validation.hullsep import _Boundary, _Cells

    edges = [np.array([[0.0, 0, 0], [0.0, 5, 0]]), np.array([[10.0, 5, 0], [10.0, 0, 0]])]
    b = _Boundary(edges, 0.005, 0.05)

    def patch(x, y):
        g = np.array([[[x + a, y + c, 0.0, 1.0] for c in (0.0, 0.01)] for a in (0.0, 0.01)])
        return _Cells.of(g[None], np.array([[0.0, 1, 0, 1]]), np.zeros((1, 2)))

    first = np.array([0])
    assert b.in_band(patch(0.0, 2.0), first).all()  # on the first edge
    assert b.in_band(patch(9.99, 2.0), first).all()  # on the second
    assert not b.in_band(patch(5.0, 5.0), first).any()  # on the segment that is no edge

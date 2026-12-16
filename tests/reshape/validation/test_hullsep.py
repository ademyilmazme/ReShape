"""Exact hull separation of S4 (1.1): thin gaps, shared edges, trimmed periodic faces and
crossing faces (never ``clear``)."""

from __future__ import annotations

import math

import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound, topods

from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import edge_wedge_deg, face_patches
from reshape.kernel.selfint import SIGeometry
from reshape.validation.hullsep import CLEAR, UNDECIDED, HullSeparation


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

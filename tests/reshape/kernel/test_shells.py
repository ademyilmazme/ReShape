"""A part with cavities closed on all sides is one solid with a shell round each of them."""

from __future__ import annotations

from itertools import cycle

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.TopoDS import TopoDS_Compound, topods
from rsbench import occ_utils as ou

import reshape.kernel.build as B
from reshape.kernel import ShapeHandle, analyzer_report, solid_report
from reshape.kernel.build import analytic_solid
from reshape.kernel.edit_heal import fill_loops
from reshape.kernel.edit_ops import sew_shape
from reshape.kernel.shells import mesh_shells
from reshape.recon import fits as F
from reshape.recon.accept import examine

TETRAHEDRON = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])


def _ball(x, y, z, r):
    return BRepPrimAPI_MakeSphere(gp_Pnt(x, y, z), r).Shape()


def _box(x, y, z, a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), a, b, c).Shape()


def _built(shape, without=()):
    """The solid on the surfaces of the faces of ``shape`` (those of ``without`` faceted)."""
    m = ou.tessellate(shape, 0.05, 0.3)
    V, T, face = np.asarray(m.vertices, float), np.asarray(m.triangles), np.asarray(m.face_ids)
    fits = {}
    for r in sorted(set(np.unique(face).tolist()) - set(without)):
        P = V[np.unique(T[face == r])]
        f = F.fit_plane(P)
        f = f if f.max_resid < 1e-6 else F.fit_sphere(P)
        fits[r] = (f.kind, f.params)
    return V, T, fits, *analytic_solid(V, T, face, fits, sew_tolerance_mm=1e-4)


def _is_one_solid(handle, shells):
    so = solid_report(handle)
    assert analyzer_report(handle).valid
    assert (so.n_solids, so.n_shells) == (1, shells)
    assert all(so.shells_closed)
    assert so.far_point_outside
    return so.volume_mm3


BLOCK = _box(0, 0, 0, 40, 30, 24)


@pytest.mark.parametrize(("tools", "outside"), [
    ([_box(10, 8, 6, 20, 14, 12)], BLOCK),
    ([_ball(20, 15, 12, 8)], BLOCK),
    ([_ball(10, 15, 12, 6), _box(22, 8, 6, 10, 12, 10)], BLOCK),
    ([_ball(2, 0, 0, 9)], _ball(0, 0, 0, 15)),
])  # fmt: skip
def test_a_closed_cavity_is_a_shell_of_the_solid(tools, outside):
    shape = outside
    for t in tools:
        shape = BRepAlgoAPI_Cut(shape, t).Shape()
    _V, _T, fits, handle, info = _built(shape)
    assert handle is not None, info
    assert len(handle.index.faces) == len(fits)
    volume = _is_one_solid(handle, 1 + len(tools))
    assert volume == pytest.approx(ou.volume_mm3(shape), rel=1e-6)


def test_a_cavity_with_facets_is_one_too():
    shape = BRepAlgoAPI_Cut(BLOCK, _ball(20, 15, 12, 8)).Shape()
    m = ou.tessellate(shape, 0.05, 0.3)
    size = np.bincount(np.asarray(m.face_ids))
    ball = int(np.argmax(size))
    *_mesh, handle, info = _built(shape, without=[ball])
    assert handle is not None, info
    assert size[ball] - 2 <= info["facet_faces"] <= size[ball]  # (two without area at the poles)
    _is_one_solid(handle, 2)


def test_two_bodies_are_no_part_with_a_cavity():
    m = [ou.tessellate(_box(x, 0, 0, 10, 10, 10), 1.0, 0.5) for x in (0, 20)]
    n, k = len(m[0].vertices), int(np.max(m[0].face_ids)) + 1
    V = np.vstack([np.asarray(q.vertices, float) for q in m])
    T = np.vstack([np.asarray(m[0].triangles), np.asarray(m[1].triangles) + n])
    face = np.r_[np.asarray(m[0].face_ids), np.asarray(m[1].face_ids) + k]
    fits = {int(r): (f.kind, f.params) for r in np.unique(face)
            for f in [F.fit_plane(V[np.unique(T[face == r])])]}  # fmt: skip
    handle, info = analytic_solid(V, T, face, fits, sew_tolerance_mm=1e-4)
    assert handle is not None, info
    assert examine(handle, V, T, 0.1).failed == (
        "the analytic solid is not one closed solid with its outside out")  # fmt: skip


@pytest.mark.parametrize("moved", range(4))
def test_a_face_that_does_not_meet_its_neighbours_is_named(moved, monkeypatch):
    """In one shell with the others it was no longer missing from the solid: no region was named,
    and the search for a network that holds had nothing to go on with."""
    real, order = B.pick_face, cycle(range(4))

    def one_moved(*a, **k):
        face = real(*a, **k)
        if next(order) != moved:
            return face
        t = gp_Trsf()
        t.SetTranslation(gp_Vec(0.7, 0.9, 0.8))
        return topods.Face(BRepBuilderAPI_Transform(face, t, True).Shape())

    monkeypatch.setattr(B, "pick_face", one_moved)
    V = np.array([[0.0, 0, 0], [40, 0, 0], [0, 25, 0], [0, 0, 15]])  # four faces of four sizes
    fits = {r: ("plane", F.fit_plane(V[t]).params) for r, t in enumerate(TETRAHEDRON)}
    handle, info = analytic_solid(V, TETRAHEDRON, np.arange(4), fits, sew_tolerance_mm=1e-4)
    assert handle is None
    assert "the mesh has 1" in info["failed"]
    assert list(info["failed_regions"]) == [moved]


def _together(*shapes):
    both, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(both)
    for s in shapes:
        builder.Add(both, s)
    return ShapeHandle.from_shape(both, "imported")


STRAY = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(60, 0, 0), gp_Dir(0, 0, 1)), 0, 5, 0, 5).Face()


@pytest.mark.parametrize("shapes", [(BLOCK, STRAY), (STRAY, BLOCK)])
@pytest.mark.parametrize("action", ["sew", "fill"])
def test_the_workspace_leaves_a_stray_face_out(action, shapes):
    """With it the part was no valid solid, or one turned inside out."""
    part = _together(*shapes)
    side = next(i for i, f in enumerate(part.index.faces)
                if ou.area_mm2(part.index.face(f)) > 100.0)  # fmt: skip
    out, why, _info = (sew_shape(part, 0.01) if action == "sew" else
                       fill_loops(part, remove=[side], tol_mm=0.1))  # fmt: skip
    assert out is not None, why
    assert len(out.index.faces) == 6
    assert _is_one_solid(out, 1) == pytest.approx(ou.volume_mm3(BLOCK), rel=1e-6)


def test_the_workspace_keeps_a_cavity():
    """Its shell was lost when the faces of the part were sewn: a full block came out."""
    hollow = BRepAlgoAPI_Cut(BLOCK, _box(10, 8, 6, 20, 14, 12)).Shape()
    out, why, _info = sew_shape(ShapeHandle.from_shape(hollow, "imported"), 0.01)
    assert out is not None, why
    assert _is_one_solid(out, 2) == pytest.approx(ou.volume_mm3(hollow), rel=1e-6)


def test_the_parts_of_a_mesh_are_those_that_no_edge_connects():
    tet = TETRAHEDRON
    at_a_corner = np.array([[0, 5, 4], [0, 4, 6], [4, 5, 6], [0, 6, 5]])
    assert mesh_shells(tet) == 1
    assert mesh_shells(np.vstack([tet, tet + 10, tet + 20])) == 3
    assert mesh_shells(np.vstack([tet, at_a_corner])) == 2
    n = 500  # a long band: every triangle beside the next
    a = np.arange(n)
    band = np.vstack([np.c_[a, a + 1, a + 1 + n + 1], np.c_[a, a + n + 2, a + n + 1]])
    assert mesh_shells(np.random.default_rng(1).permutation(band)) == 1

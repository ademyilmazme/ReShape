"""Which planar facets are planes of the part, and which may lie on a face that is hardly curved
(``MeshCtx.find_flats``; docs/architecture/42_large_exact_meshes.md)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import tessellate
from reshape.mesh.stl import mesh_sagitta
from reshape.recon.meshctx import MeshCtx, is_disc
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.regions import find_regions

CAP = 0.0034  # mm: the chord error of the mesh
BAND = 2.5e-5  # mm: within which a facet is planar on an exact mesh


def _meshed(body):
    """The mesh of a part in the numbers an STL file keeps."""
    mesh = tessellate(body, 0.01, float(np.radians(5.0)))
    return np.asarray(mesh.vertices, np.float32).astype(float), np.asarray(mesh.triangles)


def _plate(radius: float, holes, dome: bool = False):
    """The mesh of a plate 20 x 12 mm whose top has the ``radius`` about y, or all round
    (``dome``), with round ``holes`` ``(x, y, radius)`` through it; per triangle: on the top."""
    along = gp_Ax2(gp_Pnt(0, -1, 0), gp_Dir(0, 1, 0))
    top = (BRepPrimAPI_MakeSphere(gp_Pnt(0, 6, 0), radius) if dome
           else BRepPrimAPI_MakeCylinder(along, radius, 14.0))  # fmt: skip
    box = BRepPrimAPI_MakeBox(gp_Pnt(-10, 0, radius - 4), gp_Pnt(10, 12, radius + 5))
    body = BRepAlgoAPI_Common(box.Shape(), top.Shape()).Shape()
    for x, y, r in holes:
        at = gp_Ax2(gp_Pnt(x, y, radius - 5), gp_Dir(0, 0, 1))
        body = BRepAlgoAPI_Cut(body, BRepPrimAPI_MakeCylinder(at, r, 10.0).Shape()).Shape()
    V, T = _meshed(body)
    off = np.abs(np.linalg.norm(V - [0, 6, 0], axis=1) if dome else np.hypot(V[:, 0], V[:, 2]))
    return V, T, (np.abs(off[T] - radius) < 1e-3).all(axis=1)


def _marked(V: np.ndarray, T: np.ndarray, cap: float = CAP) -> MeshCtx:
    ctx = MeshCtx(build_edge_table(V, T), cap)
    ctx.find_flats(np.arange(len(T)), BAND)
    return ctx


def _planar(V: np.ndarray, T: np.ndarray, monkeypatch) -> np.ndarray:
    """Per triangle: on a planar facet with five corners or more, a plane of the part or not."""
    with monkeypatch.context() as m:
        m.setattr(MeshCtx, "may_be_bent", lambda *_a: False)
        return _marked(V, T).flat


HOLES = {
    "one hole": [(0.0, 6.0, 0.3)],
    "three holes": [(-5.0, 3.0, 0.3), (0.0, 6.0, 0.5), (6.0, 8.0, 0.3)],
}


@pytest.mark.parametrize("holes", HOLES.values(), ids=HOLES)
def test_a_facet_of_a_slightly_round_face_is_no_plane_of_the_part(holes, monkeypatch):
    V, T, top = _plate(250.0, holes)
    flat, planar = _marked(V, T).flat, _planar(V, T, monkeypatch)
    assert planar[top].sum() > 50  # as flat as a plane, with five corners and more
    assert not flat[top].any()
    assert np.array_equal(flat[~top], planar[~top])  # the plate's flat sides
    assert flat[~top].sum() > 100


@pytest.mark.parametrize("radius", [500.0, 1000.0])
def test_nor_is_one_of_a_slightly_domed_face(radius, monkeypatch):
    """No parabolic cylinder holds a piece of a sphere that has neighbours all round."""
    holes = [*HOLES["three holes"], (3.0, 3.0, 1.0), (-7.0, 9.0, 0.7), (-2.0, 10.0, 0.4)]
    V, T, top = _plate(radius, holes, dome=True)
    flat, planar = _marked(V, T).flat, _planar(V, T, monkeypatch)
    assert planar[top].sum() > 50
    assert not flat[top].any()
    assert np.array_equal(flat[~top], planar[~top])


@pytest.mark.parametrize("holes", HOLES.values(), ids=HOLES)
def test_a_slightly_round_face_with_holes_is_one_face(holes):
    V, T, top = _plate(250.0, holes)
    reg = find_regions(V, T, fit_tol_mm=0.05, facet_cap_mm=CAP)
    on = np.unique(reg.labels[top])
    assert len(on) == 1  # six with one hole when its facets were taken for planes
    kind, fit = reg.fits[int(on[0])]
    assert kind == "cylinder"
    assert abs(fit["R"] - 250.0) < 0.1
    assert len(reg.types) == 6 + len(holes)


def _kinds(V: np.ndarray, T: np.ndarray, cap: float) -> dict:
    reg = find_regions(V, T, fit_tol_mm=0.05, facet_cap_mm=cap)
    assert set(np.unique(reg.labels).tolist()) == set(reg.fits)  # none without a surface
    return dict(Counter(kind for kind, _fit in reg.fits.values()))


def _pin(radius: float, rounding: float, cut: float | None = None):
    """The mesh of a pin whose upper end has a rounding all round, without what is beyond ``cut``;
    per triangle: on that end; the chord error of the mesh."""
    high = 3.0 * radius
    body = BRepPrimAPI_MakeCylinder(radius, high).Shape()
    if cut is not None:
        off = BRepPrimAPI_MakeBox(gp_Pnt(cut, -9, -1), gp_Pnt(9, 9, high + 1)).Shape()
        body = BRepAlgoAPI_Cut(body, off).Shape()
    maker, ex = BRepFilletAPI_MakeFillet(body), TopExp_Explorer(body, TopAbs_EDGE)
    while ex.More():
        edge = topods.Edge(ex.Current())
        ex.Next()
        c = BRepAdaptor_Curve(edge)
        if min(c.Value(c.FirstParameter()).Z(), c.Value(c.LastParameter()).Z()) > high - 1e-6:
            maker.Add(rounding, edge)
    V, T = _meshed(maker.Shape())
    end = (np.abs(V[T][:, :, 2] - high) < 1e-6).all(axis=1)
    assert end.any()
    return V, T, end, 2.0 * mesh_sagitta(V, T) + 1e-4


@pytest.mark.parametrize(("radius", "rounding"), [(1.0, 0.1), (1.0, 0.05), (0.2, 0.15)])
def test_the_round_end_of_a_pin_stays_a_plane_however_small_its_rounding_is(radius, rounding):
    """The first row of the rounding is 0.05 to 0.15 um below the end, less than a curved face may
    be off, and all corners of the end are on the torus of the rounding, which had it whole."""
    V, T, end, cap = _pin(radius, rounding)
    assert _marked(V, T, cap).flat[end].all()
    assert _kinds(V, T, cap) == {"plane": 2, "cylinder": 1, "torus": 1}


@pytest.mark.parametrize(("radius", "rounding", "cut"),
                         [(5.0, 0.1, 0.0), (5.0, 0.1, 2.5), (2.0, 0.05, 0.0)])  # fmt: skip
def test_so_does_one_with_a_straight_side(radius, rounding, cut):
    """Its corners are on one circle, those beyond them on another, and both on a sphere that is
    0.02 mm off over the end, no more than over the one long triangle beside its straight side. But
    every fold round it turns too far for a face that goes on over so wide a facet."""
    V, T, end, cap = _pin(radius, rounding, cut)
    assert _marked(V, T, cap).flat[end].all()


@pytest.mark.parametrize(("radius", "deep", "tilt"), [(100.0, 0.05, 0.1), (30.0, 0.02, 0.1)])
def test_a_shallow_flat_on_a_large_shaft_is_a_plane(radius, deep, tilt):
    """Its corners and those of the strips beside it are all on the shaft's cylinder. But over the
    flat the cylinder bulges many times as far as over a strip: a cone took it."""
    long = 60.0
    shaft = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), radius, long)
    turn, low = gp_Trsf(), radius - deep
    turn.SetRotation(gp_Ax1(gp_Pnt(0.5 * long, 0, low), gp_Dir(0, 1, 0)), float(np.radians(tilt)))
    off = BRepPrimAPI_MakeBox(gp_Pnt(-20, -50, low), gp_Pnt(80, 50, low + 50)).Shape()
    off = BRepBuilderAPI_Transform(off, turn, True).Shape()
    V, T = _meshed(BRepAlgoAPI_Cut(shaft.Shape(), off).Shape())
    assert _kinds(V, T, 2.0 * mesh_sagitta(V, T) + 1e-4) == {"plane": 3, "cylinder": 1}


def test_a_round_disc_has_its_corners_all_the_way_round():
    a = np.radians(np.arange(0.0, 360.0, 30.0))
    rim = np.column_stack([3.0 * np.cos(a), 3.0 * np.sin(a), np.full(len(a), 7.0)])
    assert is_disc(rim, 1e-4)
    assert is_disc(rim[:10], 1e-4)  # a straight side cut off it
    assert not is_disc(rim[:8], 1e-4)  # the corners of a piece along the rim of a hole
    assert not is_disc(rim * [1.001, 1.0, 1.0], 1e-4)
    assert not is_disc(np.vstack([rim, [[0.0, 0.0, 7.0]]]), 1e-4)


def test_a_plane_with_roundings_along_it_stays_one_of_the_part():
    """A strip 4 mm wide between roundings of radius 0.5 mm; its corners are on their borders and
    round a hole in it."""
    a = np.radians(np.arange(0.0, 91.0, 5.0))
    x = np.r_[-2.0 - 0.5 * np.sin(a[::-1]), 2.0 + 0.5 * np.sin(a)]
    z = np.r_[0.5 * np.cos(a[::-1]), 0.5 * np.cos(a)] - 0.5
    n, y = len(x), np.linspace(0.0, 6.0, 5)
    V = np.array([[p, q, h] for q in y for p, h in zip(x, z, strict=True)])
    T = [t for j in range(4) for i in range(n - 1)
         for t in ([j * n + i, j * n + i + 1, (j + 1) * n + i],
                   [j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i])]  # fmt: skip
    at = len(a) - 1  # the wide strip, one cell of which has a corner in its middle
    T = [t for t in T if t not in ([n + at, n + at + 1, 2 * n + at],
                                   [n + at + 1, 2 * n + at + 1, 2 * n + at])]  # fmt: skip
    V = np.vstack([V, [0.3, 0.5 * (y[1] + y[2]), 0.0]])
    rim = [n + at, n + at + 1, 2 * n + at + 1, 2 * n + at]
    T += [[rim[k], rim[(k + 1) % 4], len(V) - 1] for k in range(4)]
    V, T = V.astype(np.float32).astype(float), np.array(T)
    wide = (np.abs(V[T][:, :, 2]) < 1e-6).all(axis=1)
    ctx = _marked(V, T)
    assert ctx.flat[wide].all()
    assert not ctx.flat[~wide].any()

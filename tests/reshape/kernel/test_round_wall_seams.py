"""Where the seam of a wall round an axis goes whose two ends have corners (``rims.seam_vertices``;
docs/architecture/42_large_exact_meshes.md): not where one of the ends goes back on its way. And
the edge that it meets at the other end is cut for both faces (``seamcut``)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
)
from OCC.Core.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf

from reshape.kernel import build
from reshape.kernel.build import analytic_solid
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.facearea import face_area, triangle_area
from reshape.kernel.queries import volume
from reshape.kernel.shapes import ShapeHandle
from reshape.kernel.tangency import Moved
from reshape.kernel.tessellate import tessellate

R, HIGH = 4.0, 12.0
BOTTOM = ((-9.0, -0.8, -3.0), (-1.0, 1.4, 3.0), 0.0)  # a slot in the lower end, box and height
SLOT = ((1.0, -1.0, 9.0), (9.0, 1.0, 15.0), HIGH)
HALF = ((-9.0, 0.0, 9.0), (9.0, 9.0, 15.0), 9.0)  # half of the upper end off, 3 mm deep


TAPER, TIP = np.radians(10.0), 2.0  # of a tapered end: its half angle and height


def _bar(cuts, slant_deg: float, tip: bool = False, off: float = 0.0
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:  # fmt: skip
    """The mesh of a round bar without the boxes ``cuts``, each turned by ``slant_deg`` about a
    line across the bar: with it one side of a slot goes back round the wall on its way up. With a
    tapered ``tip`` on it or without; its wall's cylinder is too large by ``off``."""
    shape = BRepPrimAPI_MakeCylinder(R, HIGH).Shape()
    if tip:
        cone = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, HIGH), gp_Dir(0, 0, 1)), R,
                                    R - TIP * np.tan(TAPER), TIP)  # fmt: skip
        shape = BRepAlgoAPI_Fuse(shape, cone.Shape()).Shape()
    for a, b, z in cuts:
        turn = gp_Trsf()
        turn.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, z), gp_Dir(1, 0, 0)), float(np.radians(slant_deg)))
        box = BRepPrimAPI_MakeBox(gp_Pnt(*a), gp_Pnt(*b)).Shape()
        shape = BRepAlgoAPI_Cut(shape, BRepBuilderAPI_Transform(box, turn).Shape()).Shape()
    handle = ShapeHandle.from_shape(shape, "bar")
    m = tessellate(handle, 0.002 if tip else 0.01, 0.05 if tip else 0.1)
    V, T, labels = np.asarray(m.vertices), np.asarray(m.triangles), np.asarray(m.face_index)
    t, fits = V[T], {}
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    for r in np.unique(labels).tolist():
        way = n[labels == r].sum(axis=0) / np.linalg.norm(n[labels == r].sum(axis=0))
        kind = BRepAdaptor_Surface(handle.index.face(handle.index.faces[r])).GetType()
        if kind == GeomAbs_Plane:
            fits[r] = "plane", {"n": way, "d": float(way @ t[labels == r][0, 0])}
        elif kind == GeomAbs_Cylinder:
            fits[r] = "cylinder", {"p0": np.zeros(3), "a": np.array([0.0, 0, 1]), "R": R + off}
        else:
            fits[r] = "cone", {"apex": np.array([0.0, 0.0, HIGH + R / np.tan(TAPER)]),
                               "a": np.array([0.0, 0, -1]), "beta": TAPER, "side": 1.0}  # fmt: skip
    return V, T, labels, fits


@pytest.mark.parametrize(("cuts", "slant", "moves"), [
    ((SLOT, BOTTOM), 0.0, False),
    ((SLOT, BOTTOM), 20.0, True),  # the wall had 287.2 of 288.5 mm^2
    ((SLOT, BOTTOM), -20.0, True),  # there was no solid
    ((HALF, BOTTOM), 5.0, True),  # 258.8 of 259.1 mm^2
    ((HALF, BOTTOM), 15.0, False),
])  # fmt: skip
def test_the_seam_of_a_round_wall_meets_each_end_once(cuts, slant, moves):
    V, T, labels, fits = _bar(cuts, slant)
    (wall,) = (r for r, (kind, _g) in fits.items() if kind == "cylinder")
    moved = Moved()
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01, moved=moved)
    assert solid is not None, info
    assert analyzer_report(solid).valid
    assert len(solid.index.faces) == len(fits)
    assert (wall in moved.seams) == moves
    (face,) = (f for f in solid.index.faces if solid.index.surface_type(f) == "cylinder")
    mesh = triangle_area(V, T[labels == wall])
    assert face_area(solid.index.face(face)) == pytest.approx(mesh, rel=5e-4)  # (chords: 1e-4)
    t = V[T]
    inside = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0
    assert volume(solid) == pytest.approx(inside, rel=1e-3)


@pytest.mark.parametrize("many", [False, True])
def test_the_edge_that_the_seam_meets_is_cut_for_both_faces(monkeypatch, many):
    """The wall's cylinder is 0.025 mm outside the mesh, and its edge with the tapered tip lies on
    the vertices: at so small an angle the two surfaces say less. The kernel cut that edge 0.025 mm
    beside it, sewing looks no farther than 0.01 mm, and the shell was open there."""
    if many:
        monkeypatch.setattr(build, "MANY", 0)
    V, T, labels, fits = _bar((((1.0, -1.0, 11.0), (9.0, 1.0, 18.0), HIGH), BOTTOM), 20.0,
                              tip=True, off=0.025)  # fmt: skip
    moved = Moved()
    moved.sagitta_mm = 1e-3
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01, moved=moved)
    assert solid is not None, info
    assert len(moved.seams) == 1
    assert closure_report(solid).free_edges == ()
    assert analyzer_report(solid).valid
    assert len(solid.index.faces) == len(fits) == 12

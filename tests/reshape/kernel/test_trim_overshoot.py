"""A trimming curve that leaves its spline surface's range (as a STEP reader projects it)."""

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepLib import breplib
from OCC.Core.Geom import Geom_BezierSurface
from OCC.Core.Geom2d import Geom2d_Line
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Dir2d, gp_Pnt, gp_Pnt2d
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array2OfReal

from reshape.core.errors import KernelError
from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import face_patches
from reshape.validation.facesep import face_injective
from reshape.validation.trimdomain import domain_state


def _face(corners, falls: float = 0.0):
    """The face of a curved cubic surface over [0, 1]^2 inside the polygon ``corners``. Its weights
    go down from 1 to ``1 - falls`` along v."""
    P, w = TColgp_Array2OfPnt(1, 4, 1, 4), TColStd_Array2OfReal(1, 4, 1, 4)
    for i in range(4):
        for j in range(4):
            P.SetValue(i + 1, j + 1, gp_Pnt(3.0 * i, 3.0 * j, float((i - 1.5) ** 2 - 0.3 * i * j)))
            w.SetValue(i + 1, j + 1, 1.0 - falls * j / 3)
    s = geomconvert.SurfaceToBSplineSurface(Geom_BezierSurface(P, w))
    mk = BRepBuilderAPI_MakeWire()
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        d = np.subtract(b, a)
        line = Geom2d_Line(gp_Pnt2d(*a), gp_Dir2d(*map(float, d)))
        e = BRepBuilderAPI_MakeEdge(line, s, 0.0, float(np.linalg.norm(d))).Edge()
        breplib.BuildCurves3d(e)
        mk.Add(e)
    face = BRepBuilderAPI_MakeFace(s, mk.Wire()).Face()
    return ShapeHandle.from_shape(face, "over"), BRep_Tool.Surface(face)


@pytest.mark.parametrize("over", [0.0, 0.006, 0.2, 0.8])
def test_the_patches_follow_the_surface_as_far_as_its_trimming_curves_go(over):
    # a triangle: half of the parameter square is not part of the face
    h, s = _face([(0.1, 0.1), (0.9, 0.1), (0.1, 1.0 + over)])
    fp = face_patches(h, 0)
    assert len(fp.trim), "the trimming must be used"
    assert fp.rect[:, 3].max() >= 1.0 + over - 1e-9
    (k,) = np.flatnonzero(fp.rect[:, 3] == fp.rect[:, 3].max())
    corner = fp.ctrl[k, 0, -1]
    p = s.Value(float(fp.rect[k, 0]), float(fp.rect[k, 3]))
    assert np.abs(corner[:3] / corner[3] - p.Coord()).max() < 1e-9
    beyond = np.array([[0.85, 0.86, 0.9, 0.91]])  # in the half that is cut away
    assert not domain_state(beyond, np.zeros((1, 2)), fp)[0][0]
    within = np.array([[0.2, 0.21, 0.3, 0.31]])
    assert domain_state(within, np.zeros((1, 2)), fp)[1][0]


def test_patches_that_cannot_go_as_far_as_the_face_are_none():
    """Beyond the range the weights of this surface fall to nothing: no patch may stand for a part
    of the face it does not hold, and a face without patches is never called clear."""
    assert face_patches(_face([(0.1, 0.1), (0.9, 0.1), (0.1, 1.2)], falls=0.7)[0], 0).ctrl.size
    h, _ = _face([(0.1, 0.1), (0.9, 0.1), (0.1, 1.8)], falls=0.7)
    with pytest.raises(KernelError):
        face_patches(h, 0)
    assert face_injective(h, 0, 1e-3)[0] == "undecided"

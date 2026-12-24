"""Nearest points on one surface (report 39): the closed forms against the kernel's own search."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Geom import (
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface, GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array2OfPnt

from reshape.kernel.foot import Foot, project_point


def _frame(rng, mirrored: bool) -> gp_Ax3:
    ax = gp_Ax3(gp_Pnt(*rng.uniform(-30, 30, 3)), gp_Dir(*rng.normal(size=3)),
                gp_Dir(*rng.normal(size=3)))  # fmt: skip
    if mirrored:
        ax.YReverse()
    return ax


def _kernel(surface, p):
    """Nearest point and normal ``S_u x S_v`` by the kernel."""
    pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*p.tolist()), surface)
    q, su, sv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(*pr.LowerDistanceParameters(), q, su, sv)
    n = np.array(su.Crossed(sv).Coord())
    return np.array(q.Coord()), n / np.linalg.norm(n)


MAKE = {
    "plane": lambda ax, R, a: Geom_Plane(ax),
    "cylinder": lambda ax, R, a: Geom_CylindricalSurface(ax, R),
    "cone": lambda ax, R, a: Geom_ConicalSurface(ax, a, R),
    "sphere": lambda ax, R, a: Geom_SphericalSurface(ax, R),
    "torus": lambda ax, R, a: Geom_ToroidalSurface(ax, R, R * abs(a) / 1.6),
}


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("kind", list(MAKE))
def test_the_closed_forms_are_the_kernels_feet(kind, mirrored):
    rng = np.random.default_rng(list(MAKE).index(kind))
    for _ in range(40):
        R, a = 10.0 ** rng.uniform(-1, 2), rng.uniform(0.05, 1.5) * rng.choice([-1, 1])
        s = MAKE[kind](_frame(rng, mirrored), R, a)
        o = np.array(s.Position().Location().Coord())
        if kind == "cone":  # both nappes, and the points beside the apex
            o = np.array(s.Apex().Coord())
        foot = Foot(s)
        assert foot.closed is not None
        for p in o + rng.normal(size=(8, 3)) * R * 10.0 ** rng.uniform(-2, 1, (8, 1)):
            (f, n), (g, m) = foot(p), _kernel(s, p)
            assert np.linalg.norm(f - g) < 1e-9 * (1.0 + np.abs(p).max() + R)
            assert np.linalg.norm(n - m) < 1e-7


def test_a_point_on_the_axis_or_at_the_apex_has_a_foot_as_well():
    ax = gp_Ax3(gp_Pnt(1, 2, 3), gp_Dir(0, 0, 1))
    f, n = project_point(Geom_CylindricalSurface(ax, 5.0), np.array([1.0, 2.0, 9.0]))
    assert np.hypot(f[0] - 1, f[1] - 2) == pytest.approx(5.0)
    assert np.linalg.norm(n) == pytest.approx(1.0)
    cone = Geom_ConicalSurface(ax, 0.5, 5.0)
    tip = np.array(cone.Apex().Coord())
    assert np.linalg.norm(project_point(cone, tip)[0] - tip) < 1e-6
    f, _ = project_point(Geom_SphericalSurface(ax, 5.0), np.array([1.0, 2.0, 3.0]))
    assert np.linalg.norm(f - [1, 2, 3]) == pytest.approx(5.0)


def test_the_surface_of_a_face_is_taken_as_it_comes():
    """The kernel hands out the surface of a face without the methods of its kind."""
    P = TColgp_Array2OfPnt(1, 6, 1, 5)
    for i in range(6):
        for j in range(5):
            P.SetValue(i + 1, j + 1, gp_Pnt(i, j, 0.1 * np.sin(i + 0.7 * j)))
    wavy = GeomAPI_PointsToBSplineSurface(P).Surface()
    of_face = BRep_Tool.Surface(BRepBuilderAPI_MakeFace(wavy, 1e-7).Face())
    on = np.array(wavy.Value(0.41, 0.63).Coord())
    f, n = project_point(of_face, on)
    assert np.linalg.norm(f - on) < 1e-9
    f2, _ = project_point(of_face, on + 0.02 * n)
    assert np.linalg.norm(f2 - on) < 1e-7

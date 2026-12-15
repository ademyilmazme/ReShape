"""Workload builders: a heavy meshing job and a heavy Boolean."""

from __future__ import annotations

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt


def sphere(r: float = 50.0):
    return BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), r).Shape()


def many_spheres(n: int = 12, r: float = 10.0):
    """Union of overlapping spheres on a line: a Boolean that takes noticeable time."""
    shp = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), r).Shape()
    for i in range(1, n):
        s = BRepPrimAPI_MakeSphere(gp_Pnt(i * r * 0.7, (i % 3) * 2.0, 0), r).Shape()
        f = BRepAlgoAPI_Fuse(shp, s)
        shp = f.Shape()
    return shp


def boolean_job(n: int = 12):
    """Return a callable doing n sphere fuses + a cut with a box."""

    def run():
        shp = many_spheres(n)
        box = BRepPrimAPI_MakeBox(gp_Ax2(gp_Pnt(0, -3, -3), gp_Dir(0, 0, 1)), 200, 6, 6).Shape()
        return BRepAlgoAPI_Cut(shp, box).Shape()

    return run

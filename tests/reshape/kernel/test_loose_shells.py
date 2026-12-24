"""A shell of a solid is the outside of the part or the wall of a cavity, never a body in one."""

from __future__ import annotations

import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_SHELL
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Solid

from reshape.kernel import ShapeHandle, analyzer_report, solid_report
from reshape.recon.checks import solid_checks


def _ball(x, y, z, r):
    return BRepPrimAPI_MakeSphere(gp_Pnt(x, y, z), r).Shape()


def _box(x, y, z, a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), a, b, c).Shape()


def _in_one_solid(*bodies):
    """A solid with the shells of the bodies: the outer one first, those of the others as they are
    (``True``) or turned to have the material outside."""
    solid, builder = TopoDS_Solid(), BRep_Builder()
    builder.MakeSolid(solid)
    for body, as_it_is in bodies:
        shell = TopExp_Explorer(body, TopAbs_SHELL).Current()
        builder.Add(solid, shell if as_it_is else shell.Reversed())
    return ShapeHandle.from_shape(solid, "shells")


@pytest.mark.parametrize(("inside", "loose", "seen"), [
    ([(_ball(2, 0, 0, 9), False)], 0, False),
    ([(_ball(-6, 0, 0, 4), False), (_ball(6, 0, 0, 4), False)], 0, False),
    ([(_ball(2, 0, 0, 9), False), (_ball(2, 0, 0, 4), True)], 1, True),
    ([(_ball(2, 0, 0, 9), False), (_ball(2, 0, 0, 4), False)], 1, True),
    ([(_ball(2, 0, 0, 4), False), (_ball(2, 0, 0, 9), False)], 1, False),
    ([(_ball(0, 0, 0, 4), False), (_box(-6, -6, -6, 12, 12, 12), False)], 1, False),
])  # fmt: skip
def test_a_body_in_a_cavity_is_no_part_of_the_solid(inside, loose, seen):
    """The kernel's own check compares a shell with those stored before it only: whether it sees a
    ball in a cavity depends on their order."""
    handle = _in_one_solid((_ball(0, 0, 0, 15), True), *inside)
    so = solid_report(handle)
    assert (so.n_solids, so.n_loose) == (1, loose)
    assert analyzer_report(handle).valid is not seen
    s3 = next(c for c in solid_checks(handle) if c["id"] == "S3")
    assert s3["status"] == ("fail" if loose else "pass")
    assert s3["details"]["bodies_in_cavities"] == loose

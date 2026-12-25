"""Which sizes of a part are one: radii that differ stay two in an exact part, the scatter of the
fits of a noisy one is none, and holes in a straight row are no circular pattern."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle
from reshape.recon.parametric import build_history
from reshape.recon.parametric_features import Hole, find_patterns
from reshape.recon.parametric_sizes import middle, one_size_mm

TOL = 0.1
ALONG = np.array([math.cos(math.radians(17.0)), math.sin(math.radians(17.0)), 0.0])
ASIDE = np.array([-ALONG[1], ALONG[0], 0.0])


def block(a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), float(a), float(b), float(c)).Shape()


def drilled(shape, x, y, d):
    axis = gp_Ax2(gp_Pnt(x, y, -1.0), gp_Dir(0, 0, 1))
    return BRepAlgoAPI_Cut(shape, BRepPrimAPI_MakeCylinder(axis, 0.5 * d, 60.0).Shape()).Shape()


def rounded(shape, radii):
    """``radii``: of the edge whose middle is there."""
    mk, seen, exp = BRepFilletAPI_MakeFillet(shape), [], TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        edge = topods.Edge(exp.Current())
        exp.Next()
        c = BRepAdaptor_Curve(edge)
        at = c.Value(0.5 * (c.FirstParameter() + c.LastParameter())).Coord()
        for where, r in radii.items():
            if math.dist(where, at) < 1e-6 and not any(edge.IsSame(e) for e in seen):
                seen.append(edge)
                mk.Add(r, edge)
    assert len(seen) == len(radii)
    return mk.Shape()


def features(shape):
    h = build_history(ShapeHandle.from_shape(shape, "test"), tolerance_mm=TOL).history
    assert h.verified
    return h.features


def cylinders(*radii):
    """Described faces of so many cylinders beside each other."""
    return [SimpleNamespace(index=k, kind="cylinder",
                            frame={"O": np.array([50.0 * k, 0, 0]), "z": (0, 0, 1.0), "R": r})
            for k, r in enumerate(radii)]  # fmt: skip


def hole(at, d=8.0, depth=10.0):
    return Hole((), (), d, np.asarray(at, float), np.array([0, 0, 1.0]), depth, True)


@pytest.mark.parametrize(
    ("radii", "one"),
    [
        ((1.9812, 1.9812, 1.9812, 2.0), 0.005),  # exact: a part drawn in inches and in mm
        ((5.0, 5.0, 5.00003), 0.005),  # ... as a file rounded it
        ((5.51858, 5.51995, 5.52439, 5.52501), 0.03),  # four rounded corners of a noisy mesh
        ((4.733395, 4.73384, 4.733845, 4.734125, 4.73425), 0.03),  # two of them are equal by chance
        ((0.4, 0.5), 0.03),  # nothing tells which, and these two are too far apart to be one
        ((), 0.03),
    ],
)
def test_the_radii_tell_an_exact_part_from_a_noisy_one(radii, one):
    assert one_size_mm(cylinders(*radii), TOL) == pytest.approx(one)


def test_the_halves_of_one_cylinder_are_no_two_equal_radii():
    halves = [f for f in cylinders(4.733, 4.735, 4.738) for _ in range(2)]
    faces = [SimpleNamespace(index=k, kind=f.kind, frame=f.frame) for k, f in enumerate(halves)]
    assert one_size_mm(faces, TOL) == pytest.approx(0.03)


def test_the_size_of_a_group_is_one_that_the_part_has():
    assert middle([2.54, 2.54012, 2.54]) == 2.54
    assert middle([5.0, 5.00006]) in (5.0, 5.00006)


@pytest.mark.parametrize("off", [0.0, 1e-7, 1e-2])
@pytest.mark.parametrize("n", [3, 4, 6])
def test_holes_in_a_straight_row_are_no_circular_pattern(n, off):
    row = [hole(22.0 * k * ALONG + off * (-1) ** k * ASIDE) for k in range(n)]
    assert find_patterns(row, TOL, 0.03) == []


def test_an_arc_of_holes_that_can_be_told_from_a_row_is_a_pattern():
    def arc(radius, step):
        turns = [math.radians(step * k) for k in range(4)]
        return [hole((radius * math.cos(t), radius * math.sin(t), 0)) for t in turns]

    (found,) = find_patterns(arc(300.0, 5.0), TOL, 0.03)
    assert found.step_deg == pytest.approx(5.0)
    assert np.allclose(found.center, 0.0, atol=1e-6)
    assert find_patterns(arc(300.0, 0.7), TOL, 0.03) == []  # 0.09 mm off a line 11 mm long
    assert find_patterns(arc(1e6, 0.02), TOL, 0.03) == []  # its axis is a kilometre away


def test_a_turned_plate_with_a_row_of_holes_has_single_holes():
    shape = block(110, 40, 10)
    for k in range(4):
        shape = drilled(shape, 20 + 22 * k, 20 + 1e-7 * (-1) ** k, 8.0)
    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), math.radians(17.0))
    got = features(BRepBuilderAPI_Transform(shape, turn, True).Shape())
    assert [f.kind for f in got] == ["extrude"] + 4 * ["hole"]


def test_two_sizes_on_one_circle_are_no_pattern_of_one():
    shape = block(60, 60, 10)
    for k, d in enumerate((4.2, 4.3, 4.2, 4.3)):
        t = 0.5 * math.pi * k + 0.2
        shape = drilled(shape, 30 + 20 * math.cos(t), 30 + 20 * math.sin(t), d)
    got = [f.params["diameter"] for f in features(shape) if f.kind == "hole"]
    assert sorted(got) == pytest.approx([4.2, 4.2, 4.3, 4.3], abs=1e-9)


@pytest.mark.parametrize(
    "radii",
    [
        {(20, 0, 10): 0.4, (20, 30, 10): 0.5},  # two edges of the top
        {(0, 0, 5): 1.0, (40, 0, 5): 1.0, (40, 30, 5): 1.08, (0, 30, 5): 1.08},  # corners
    ],
)
def test_fillets_of_two_radii_stay_two(radii):
    got = [f.params["radius"] for f in features(rounded(block(40, 30, 10), radii))
           if f.kind == "fillet"]  # fmt: skip
    assert sorted(got) == pytest.approx(sorted(set(radii.values())), abs=1e-9)

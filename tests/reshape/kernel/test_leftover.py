"""Solids cut up by each other's faces, also where two faces are the same but for a hair, and
points that say where they lie."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.kernel import ShapeHandle
from reshape.kernel import leftover as module
from reshape.kernel.booleans import boolean
from reshape.kernel.history_build import _merged
from reshape.kernel.leftover import leftover, parted, shared
from reshape.kernel.queries import volume
from reshape.kernel.soundings import Walls, free_along, inside, met_along, outside


def box(x, y, z, a, b, c):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), float(a), float(b), float(c)).Shape()


def cylinder(x, y, z, r, h, d=(0, 0, 1)):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*d)), r, h).Shape()


def solid(shape, *tools, kind=BRepAlgoAPI_Fuse):
    for t in tools:
        shape = _merged(boolean(kind, shape, t))
    return ShapeHandle.from_shape(shape, "test")


def sizes(parts, digits=3):
    return [round(volume(p), digits) for p in parts]


def test_what_each_has_alone_and_what_they_share():
    a, b = solid(box(0, 0, 0, 30, 10, 10)), solid(box(10, -5, 0, 5, 20, 12))
    more, less = parted(a, b, 0.05)
    assert sizes(more) == [1500.0, 1000.0]
    assert sizes(less) == [700.0]  # it goes around: beside, above and beside again
    assert sizes(shared(a, b, 0.05)) == [500.0]
    assert sizes(leftover(a, solid(box(50, 0, 0, 1, 1, 1)), 0.05)) == [3000.0]
    assert leftover(a, solid(box(-1, -1, -1, 40, 40, 40)), 0.05) == []


def test_a_solid_that_opencascade_gives_back_in_part():
    """A rod end whose shank is as thick as its eye. The shank, led on through the eye, touches the
    cheeks along a line, and then only what the two share comes back of the rod end, without an
    error. That is enough to tell what the shank has in common with it, but not what the rod end
    has besides."""
    rod = solid(cylinder(0, 0, 0, 8, 40), cylinder(0, -8, 55, 20, 16, (0, 1, 0))).shape
    rod = solid(rod, cylinder(0, -20, 55, 11, 50, (0, 1, 0)), kind=BRepAlgoAPI_Cut)
    start = 37.0  # above it the cheeks begin
    beam = solid(cylinder(0, 0, start, 8, 40))
    x = np.linspace(-8.0, 8.0, 20001)
    eye, bore = np.sqrt(400.0 - x**2), np.sqrt(121.0 - x**2)
    both = np.trapezoid(2.0 * np.sqrt(64.0 - x**2) * (55.0 - start + eye - 2.0 * bore), x)
    pieces = shared(beam, rod, 0.05)
    assert len(pieces) == 2
    assert sum(map(volume, pieces)) == pytest.approx(both, rel=1e-5)
    try:
        rest = leftover(rod, beam, 0.05)
    except RuntimeError:
        return
    assert sum(map(volume, rest)) == pytest.approx(volume(rod) - both, rel=1e-5)


@pytest.mark.parametrize("off", [1e-7, 1e-6, 1e-5, 1e-4, 9e-4])
def test_faces_that_are_the_same_but_for_a_hair(off):
    """A shaft with a flat, and the blank that it was turned from, as a mesh gives them."""
    shaft = solid(cylinder(0, 0, 0, 15, 40), box(11, -20, 20, 20, 40, 30), kind=BRepAlgoAPI_Cut)
    blank = solid(cylinder(0, 0, -off, 15.0 + off, 40.0 + 2.0 * off))
    flat = volume(solid(cylinder(0, 0, 0, 15, 40))) - volume(shaft)
    more, less = parted(shaft, blank, 0.05)
    assert more == []
    assert len(less) == 1
    assert volume(less[0]) == pytest.approx(flat, rel=1e-2)


@pytest.mark.parametrize("off", [2e-9, 1e-8, 2e-8])
def test_a_shoulder_in_the_plane_of_the_point_that_tells(off):
    """The point in the middle of a shaft lay in the plane of its shoulder but for a hair, and was
    neither inside nor outside for one of the two: that had been taken for a solid that was not
    cut up."""
    blank = solid(cylinder(0, 0, 0, 10, 30), cylinder(0, 0, 30, 15, 30))
    shaft = solid(cylinder(0, 0, off, 10, 30 - 2.0 * off), cylinder(0, 0, 30 - off, 15, 30 + off))
    shaft = solid(shaft.shape, box(13, -30, 34, 40, 60, 100), kind=BRepAlgoAPI_Cut)
    more, less = parted(shaft, blank, 0.05)
    assert more == []
    assert sizes(less, 2) == [round(volume(blank) - volume(shaft), 2)]


def test_the_thin_rim_of_a_cup():
    """Each piece is asked at a point well inside of it. That of the rim was so near to a wall that
    it was taken for one of the other solid."""
    blank = cylinder(0, 0, 0, 20, 80)
    top = gp_Ax2(gp_Pnt(0, 0, 77.8), gp_Dir(0, 0, 1))
    mouth = BRepPrimAPI_MakeCone(top, 17.0, 19.2, 2.2).Shape()
    cup = solid(blank, cylinder(0, 0, 55, 17, 25), mouth, kind=BRepAlgoAPI_Cut)
    keyed = solid(cup.shape, box(15, -4, 10, 20, 8, 25), kind=BRepAlgoAPI_Cut)
    more, less = parted(keyed, cup, 0.05)
    assert more == []
    assert sizes(less, 2) == [round(volume(cup) - volume(keyed), 2)]
    more, less = parted(keyed, solid(blank), 0.05)
    assert more == []
    missing = volume(solid(blank)) - volume(keyed)
    assert sum(sizes(less, 6)) == pytest.approx(missing, abs=1e-2)


def test_a_piece_on_both_sides_has_not_been_cut_up(monkeypatch):
    """The first attempt returns the solids as they were, as OpenCascade once did with a prism
    that went on beyond the round wall of a clevis: a point in its middle did not tell."""
    a, b = solid(box(0, 0, 0, 30, 10, 10)), solid(box(-1, -1, -1, 21, 12, 12))
    real, near = module._cut_up, []

    def cut_up(first, second, how_near):
        near.append(how_near)
        return (first, second) if len(near) == 1 else real(first, second, how_near)

    monkeypatch.setattr(module, "_cut_up", cut_up)
    assert sizes(leftover(a, b, 0.05)) == [1000.0]
    assert len(near) == 2


def test_two_solids_that_are_never_cut_up(monkeypatch):
    a, b = solid(box(0, 0, 0, 30, 10, 10)), solid(box(-1, -1, -1, 21, 12, 12))
    monkeypatch.setattr(module, "_cut_up", lambda first, second, near: None)
    with pytest.raises(RuntimeError, match="could not be cut up"):
        leftover(a, b, 0.05)


def test_rays_and_the_classifier_agree():
    ball = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 8.0).Shape()
    body = solid(box(0, 0, 0, 20, 20, 20), cylinder(10, 10, 5, 4, 30), ball, kind=BRepAlgoAPI_Cut)
    points = np.random.default_rng(3).uniform(-2.0, 22.0, (300, 3))
    walls = Walls(body.shape)
    said = inside(body, points)
    assert said.tolist() == [walls.classified(p) for p in points]
    assert 0 < said.sum() < len(points)
    assert not inside(body, [10.0, 10.0, 12.0])[0]  # one point, in the bore


def test_points_that_are_clearly_outside():
    body = solid(box(0, 0, 0, 20, 20, 20))
    points = [(10, 10, 10), (10, 10, 20.05), (10, 10, 20.15), (-5, 0, 0)]
    assert outside(body, points, 0.1).tolist() == [False, False, True, True]
    rib = solid(box(-0.4, 18, 10, 0.8, 27, 30))  # the points of its edges are none
    ends = [(x, y, z) for x in (-0.4, 0.4) for y in (18, 31, 45) for z in (10, 25, 40)]
    assert not outside(rib, ends, 0.2).any()


def test_what_a_line_meets():
    body = solid(box(0, 0, 0, 20, 20, 20), cylinder(10, 10, -1, 4, 22), kind=BRepAlgoAPI_Cut)
    up = (0, 0, 1)
    assert met_along(body, [(3, 3, 30)], up, -100, 0)
    assert not met_along(body, [(3, 3, 30)], up, -5, 100)
    assert not met_along(body, [(10, 10, 30)], up, -100, 100)  # through the bore
    assert met_along(body, [(10, 10, 30), (3, 3, 30)], up, -np.inf, np.inf)


def test_how_far_one_gets_before_a_wall():
    body = solid(box(0, 0, 0, 20, 20, 20), cylinder(10, 10, -1, 4, 22), kind=BRepAlgoAPI_Cut)
    side = [(3, 10, 5), (1, 10, 5)]
    assert free_along(body, side, (1, 0, 0), 50) == pytest.approx(3.0)  # to the bore
    assert free_along(body, side, [(1, 0, 0), (-1, 0, 0)], 50) == pytest.approx(1.0)
    assert free_along(body, side, (1, 0, 0), 2) == 2.0
    assert free_along(body, [(10, 10, 5)], (0, 0, 1), 50) == 50.0  # along the bore is no wall

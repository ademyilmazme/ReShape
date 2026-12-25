"""A solid asked at points: is it there, and where does a line through them meet its walls?"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.gp import gp_Dir, gp_Lin, gp_Pnt
from OCC.Core.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCC.Core.TopAbs import TopAbs_IN

from .guard import occ_guard
from .queries import BRepDistance
from .shapes import ShapeHandle

ON_MM = 1e-7
FAR_MM = 1e7
RAYS = ((0.8191, 0.3217, 0.4751), (-0.2943, 0.8711, 0.3931))  # along no wall and no edge


class Walls:
    """The faces of a solid, or of several that do not touch, ready to be met by lines."""

    def __init__(self, shape) -> None:
        self.shape, self.found = shape, IntCurvesFace_ShapeIntersector()
        self.found.Load(shape, ON_MM)

    def met(self, p, d, start: float, end: float) -> list[float]:
        """Where the line from ``p`` along ``d`` meets them, between ``start`` and ``end``."""
        line = gp_Lin(gp_Pnt(*map(float, p)), gp_Dir(*map(float, d)))
        self.found.Perform(line, max(float(start), -FAR_MM), min(float(end), FAR_MM))
        if not self.found.IsDone():
            return []
        return [self.found.WParameter(i) for i in range(1, self.found.NbPnt() + 1)]

    def odd(self, p, ray: int = 0) -> bool:
        """Does a ray from ``p`` meet the walls an odd number of times, as one from inside does?"""
        return len(self.met(p, RAYS[ray], 0.0, FAR_MM)) % 2 == 1

    def hold(self, p) -> bool:
        """Is ``p`` inside? The classifier of OpenCascade, which takes up to a hundred times as
        long, is asked only where two rays do not agree."""
        first = self.odd(p)
        return first if first == self.odd(p, 1) else self.classified(p)

    def classified(self, p) -> bool:
        """Is ``p`` inside, as the classifier of OpenCascade says?"""
        asked = BRepClass3d_SolidClassifier(self.shape)
        asked.Perform(gp_Pnt(*map(float, p)), ON_MM)
        return asked.State() == TopAbs_IN


def inside(body: ShapeHandle, points) -> np.ndarray:
    """Per point: is it inside the solid?"""
    with occ_guard("inside"):
        walls = Walls(body.shape)
        return np.array([walls.hold(p) for p in np.atleast_2d(points)], bool)


def outside(body: ShapeHandle, points, by: float) -> np.ndarray:
    """Per point: is it farther than ``by`` outside of the solid? (The classifier with ``by`` as
    its tolerance looks along one line only, not for the nearest wall.)"""
    points = np.atleast_2d(np.asarray(points, float))
    out = ~inside(body, points)
    if out.any():
        out[out] = BRepDistance(body).distance(points[out]).distance > by
    return out


def met_along(body: ShapeHandle, points, direction, start: float, end: float) -> bool:
    """Does the surface of the body cross one of the lines through ``points`` along ``direction``,
    between ``start`` and ``end`` as seen from the point?"""
    with occ_guard("met_along"):
        walls = Walls(body.shape)
        return any(walls.met(p, direction, start, end) for p in np.atleast_2d(points))


def free_along(body: ShapeHandle, points, directions, far: float) -> float:
    """How far one gets from every one of the points along its direction (or the one direction of
    all) before the surface of the body is met, at most ``far``."""
    points = np.atleast_2d(points)
    with occ_guard("free_along"):
        walls, least = Walls(body.shape), float(far)
        for p, d in zip(points, np.broadcast_to(directions, points.shape), strict=True):
            least = min([least, *walls.met(p, d, 0.0, least)])
    return least


__all__ = ["Walls", "free_along", "inside", "met_along", "outside"]

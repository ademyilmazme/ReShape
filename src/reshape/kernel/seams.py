"""Faces that go all the way round a periodic surface: is a place of it there twice?

The range of such a face is often longer than a turn: its seam is slanted, or the trimming curves
that a STEP reader made anew begin a rounding before the seam and end one beyond it. The part at
the beginning of the range that comes again a turn later, at its end, is its *surplus*. ``surplus``
tells whether the face goes round once all the same. Two reasons are enough:

- **The seam goes all across**, from one end of the face's other range to the other end, and
  nothing is before it or beyond its second use. The two uses are a turn apart, the inside of the
  face crosses neither of them, so it lies between them; a turn further on it lies beyond the
  second one. It does not matter how slanted or wavy the seam is.
- **Nothing but seams reaches into the surplus.** Take a line of the other parameter. In the
  surplus at the beginning it meets the seam as often as in the one at the end, and an odd number of
  times, as the seam does not turn back past its own ends. A place is inside when the number of
  curves on the way to it from outside is odd, so before the seam it is outside, and a turn later it
  is outside beyond it. Other trimming curves may reach in where they are level, or for no more
  than a speck (``SPECK_MM``): what could be there twice is as small.

A seam over a part of the face says nothing of the rest: a pipe with a window at its seam is there
twice once the two sides of the window have passed each other.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from OCC.Core.BRep import BRep_Tool

from .curvehull import pcurve_spline
from .outline import TRIM_SAG_MM
from .splines import ROUND_REL

# of a turn: so much longer a range is by rounding (1e-7 of an angle; seen on 5 000 faces: 6e-8),
# and two trimming curves so much off a turn from each other are a turn apart
TURN_REL = 1.6e-8
LEVEL_MM = 2.0 * TRIM_SAG_MM  # a piece of a curve no higher than this is level: the outline's error
SPECK_MM = 5e-4  # by as much two faces may overlap at their common edge (``sharedband.TIGHT_MM``)


def surplus(face, surface, bounds, trim: np.ndarray, sag: np.ndarray, uses) -> tuple[float, float]:
    """Per direction by how much the range ``bounds`` of a face is longer than the turn that it
    goes round once (module doc); nan where it goes round less, or that is not shown. ``trim``,
    ``sag`` and ``uses``: its outline (``outline.trim_outline``)."""
    out, long = [math.nan, math.nan], [0.0, 0.0]
    turns = (surface.IsUPeriodic, surface.UPeriod), (surface.IsVPeriodic, surface.VPeriod)
    for d, (periodic, period) in enumerate(turns):
        if not periodic():
            continue
        turn = float(period())
        more = bounds[2 * d + 1] - bounds[2 * d] - turn
        if more > TURN_REL * turn:
            long[d] = more
            if not _Round(face, surface, bounds, trim, sag, uses, d, turn, more).once():
                continue
        if more >= -ROUND_REL * turn:
            out[d] = max(more, 0.0)
    if min(long) > 0.0 and max(_size(surface, bounds, long)) > SPECK_MM:
        return math.nan, math.nan  # a turn in both directions at once was not looked at
    return out[0], out[1]


def _size(surface, bounds, long) -> tuple[float, float]:
    """The sides in mm of the corner of the range that is ``long`` in u and v."""
    u, v = bounds[0], bounds[2]
    a, b, c = (np.array(surface.Value(*p).Coord())
               for p in ((u, v), (u + long[0], v), (u, v + long[1])))  # fmt: skip
    return float(np.linalg.norm(b - a)), float(np.linalg.norm(c - a))


class _Round:
    """The outline of a face whose range in the direction ``d`` is ``more`` longer than a turn."""

    def __init__(self, face, surface, bounds, trim, sag, uses, d: int, turn: float, more: float
                 ) -> None:  # fmt: skip
        self.face, self.surface, self.bounds, self.uses = face, surface, bounds, uses
        self.trim, self.sag, self.d, self.turn, self.more = trim, sag, d, turn, more
        self.lo, self.hi = bounds[2 * d : 2 * d + 2]
        self.a, self.b = bounds[2 - 2 * d : 4 - 2 * d]
        # so close are the ends of two seams, and the seam's end and the face's: along d, across it
        self.near = TURN_REL * turn, ROUND_REL * (self.b - self.a)

    def once(self) -> bool:
        if not len(self.uses):
            return False
        seams, others = self._seams()
        return self._across(seams) or self._alone(seams, others)

    def _points(self, n: int) -> np.ndarray:
        """The points along the trimming curve ``n``: their parameter in ``d``, the other one."""
        u = self.uses[n]
        S = self.trim[u.first : u.last]
        return np.vstack([S[:, 0], S[-1:, 1]])[:, [self.d, 1 - self.d]]

    def _across(self, seams: list[int]) -> bool:
        """Do the seams make one line from one end of the face's other range to the other end?"""
        lines = [self._points(n) for n in seams]
        lines = sorted((X if X[0, 1] <= X[-1, 1] else X[::-1] for X in lines),
                       key=lambda X: X[0, 1])  # fmt: skip
        if not lines or lines[0][0, 1] > self.a + self.near[1]:
            return False
        if lines[-1][-1, 1] < self.b - self.near[1]:
            return False
        if any((np.abs(Y[0] - X[-1]) > self.near).any() for X, Y in pairwise(lines)):
            return False
        x, room = np.concatenate(lines)[:, 0], self.near[0] + self.sag.max()
        return x.min() <= self.lo + room and x.max() + self.turn >= self.hi - room

    def _alone(self, seams: list[int], others: list[int]) -> bool:
        """Does nothing else reach into the surplus, and is no line there met by two seams, or by
        one seam twice for sure?"""
        if self.more >= self.turn:
            return False  # the beginning and the end run into each other
        reach = []
        for n in seams:
            y, u = self._points(n)[:, 1], self.uses[n]
            ends, room = sorted((y[0], y[-1])), self.near[1] + self.sag[u.first : u.last].max()
            if y.min() < ends[0] - room or y.max() > ends[1] + room:
                return False
            reach.append(ends)
        reach.sort()
        if any(y[0] < x[1] - self.near[1] for x, y in pairwise(reach)):
            return False
        return all(self._small(part) for n in others for part in self._parts(n))

    def _parts(self, n: int):
        """Where the segments of curve ``n`` are within the surplus: the ranges of the other
        parameter."""
        u = self.uses[n]
        S, sag = self.trim[u.first : u.last], self.sag[u.first : u.last]
        x, y = S[..., self.d], S[..., 1 - self.d]
        lo, hi = self.lo + self.more + sag, self.hi - self.more - sag
        for past in (lo[:, None] - x, x - hi[:, None]):
            for k in np.flatnonzero(past.max(axis=1) >= 0.0).tolist():
                p, q = past[k]
                t = [0.0 if p >= 0.0 else p / (p - q), 1.0 if q >= 0.0 else p / (p - q)]
                at = y[k, 0] + np.array(t) * (y[k, 1] - y[k, 0])
                yield float(at.min() - sag[k]), float(at.max() + sag[k])

    def _small(self, part: tuple[float, float]) -> bool:
        """Is the surplus over the range ``part`` level, or a speck?"""
        at = [(x, y) if self.d == 0 else (y, x)
              for x in np.linspace(self.lo, self.lo + self.more, 5) for y in part]  # fmt: skip
        X = np.array([self.surface.Value(*p).Coord() for p in at]).reshape(5, 2, 3)
        high = np.linalg.norm(X[:, 1] - X[:, 0], axis=1).max()
        wide = np.linalg.norm(np.diff(X, axis=0), axis=2).sum(axis=0).max()
        return bool(high <= LEVEL_MM or max(high, wide) <= SPECK_MM)

    def _seams(self) -> tuple[list[int], list[int]]:
        """The uses that come again a turn further on, and those that belong to no such pair."""
        first, paired = [], set()
        way = np.array([self.turn, 0.0] if self.d == 0 else [0.0, self.turn])
        for n, u in enumerate(self.uses):
            for m in range(n):
                if m in paired or not self.uses[m].edge.IsSame(u.edge):
                    continue
                off = self._offset(self.uses[m].edge, u.edge)
                for one, sign in ((m, 1.0), (n, -1.0)):
                    if off is not None and np.abs(off - sign * way).max() <= self.near[0]:
                        first.append(one)
                        paired |= {m, n}
        return first, [n for n in range(len(self.uses)) if n not in paired]

    def _offset(self, one, other) -> np.ndarray | None:
        """How far the poles of the trimming curve of the use ``other`` are from those of ``one``
        (``None``: the two are not made alike)."""
        try:
            P, Q = (pcurve_spline(*BRep_Tool.CurveOnSurface(e, self.face)) for e in (one, other))
        except RuntimeError, ValueError:
            return None
        if P[0].shape != Q[0].shape or P[2] != Q[2]:
            return None
        knots = np.abs(P[1] - Q[1]).max() / max(np.ptp(P[1]), 1e-300)
        if max(knots, np.abs(P[0][:, 2] - Q[0][:, 2]).max()) > ROUND_REL:
            return None
        return Q[0][:, :2] / Q[0][:, 2:] - P[0][:, :2] / P[0][:, 2:]


__all__ = ["TURN_REL", "surplus"]

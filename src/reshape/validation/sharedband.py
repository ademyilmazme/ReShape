"""S4: what two adjacent faces share, and the part around it (reports 25 and 37).

Two faces that share an edge meet there, so no clearance can be asked of them at the edge. Three
distances around the shared edges and vertices matter:

- the **tight band** (``tight_band``): as far as an edge's own tolerance leaves the faces'
  positions undefined, which depends on the angle between them. Nothing can be decided inside it,
  on any B-Rep. It is as wide at each place as this one asks for: one width for all that two faces
  share, by the smallest angle and the largest tolerance anywhere on it, passed contacts 0.5 mm
  from an edge at a right angle because another one was a cusp;
- the **wide band** (``hull_band``): as far as faces that meet at the edge may be closer than the
  clear margin. Until report 37 everything inside it was passed. It passes nothing now; between
  the two bands a computed contact counts as a witness only where the crossing is proved;
- the **near part** (``Beside.near``): where a gap below the clear margin is the faces' meeting,
  not a wall too thin. There they must be apart by more than ``TOUCH_MM``, and close to the shared
  boundary by the amount ``opening`` asks for.

Along most edges all of this is known beforehand in ``Boxes`` much wider than the tight band
(``edgebox``): two cells in one of them need no further look.

``Boundaries`` holds those of many pairs of faces in one set of arrays, for pairs that are
subdivided together (``together``); each cell is then asked about with the number of its pair.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from ..kernel.bezier import native
from .trimdomain import _ranges

BAND_MIN_MM = 0.05  # smallest wide band
# a patch is attributed within ``band - sag`` of the polyline (``band_sag``), and one beyond it
# must be ``clear_margin`` from the other face: from a nearly flat edge (sin(alpha / 2) ~ 1)
# that leaves an annulus that is neither, where subdivision never ends. The band is at least
# (eps + clear_margin) / 0.75, so that band - 2 sag exceeds the margin
BAND_SAG_ROOM = 0.75
VERTEX_BAND_MM = 0.1  # band of a pair that shares only vertices (no wedge to measure)
# within this many bands of what two faces share, a gap below the clear margin is their meeting
# there, not a wall too thin (two edges leaving a corner in one direction part only as the
# square of the distance: SimJEB 345, 459): the faces must be apart by more than TOUCH_MM
# (the distance at which the frozen rule calls two faces touching)
NEAR_BANDS = 4.0
SEGMENT_MM = 0.02  # shortest segments the shared boundary is cut into
# the band the shared edges' own tolerances leave undefined (the two faces' boundaries may lie that
# far apart) and nothing more: what is clear beyond it is proven up to the B-Rep's tolerance
TIGHT_MM = 5e-4  # smallest such band
TOUCH_MM = 1e-5
LEAST_DEG = 0.5  # a wedge thinner than that has the band of this one
# Two edges that are tangent where they leave a common corner part as r^2 / 2R (a fillet ending on
# a flat face, R = 6 mm: below TOUCH_MM up to 0.011 mm from the corner). No fixed distance holds
# there. Nearer than this to the boundary the gap has to open with r^2, for radii up to 125 mm
OPENS_MM = 0.05
# sag of the polylines, a share of the band. What lies less than two of it from the band's rim is
# neither attributed nor beyond (SimJEB 9: a contact 0.0104 mm from the edge, band 0.0113)
SAG_SHARE = 64.0
SAG_MIN_MM = 2e-5
ALIGNED = 0.2  # a cell's lines follow the boundary when they cross it by less than this share
ON_LINE_MM = 1e-7  # a cell this far beyond a line of its box is in it
WORD = 64


def opening(r: np.ndarray) -> np.ndarray:
    """How far apart two faces have to be at the distance ``r`` from what they share: ``TOUCH_MM``,
    and ``TOUCH_MM (r / OPENS_MM)^2`` nearer than ``OPENS_MM``. The rim of the narrowest band
    (``TIGHT_MM``) asks for 1e-9 mm, a hundred times the rounding error of a cell a metre from
    the origin. Always positive: two faces that meet beside the boundary are never shown apart."""
    return TOUCH_MM * np.minimum(1.0, (np.asarray(r) / OPENS_MM) ** 2)


class Boxes(NamedTuple):
    """Boxes around the shared edges of several pairs of faces, in the parameter planes of both, in
    which these meet at the edge only (``edgebox``); those of one pair follow each other."""

    pair: np.ndarray  # (n,) the number of the pair
    edge: np.ndarray  # (n,) the shared edge
    lines: np.ndarray  # (n, 2, 4, 3) on each of the faces ``a u + b v + c >= 0`` four times, in mm
    radius: np.ndarray  # (n,) a contact in the box is within it of the edge
    height: np.ndarray  # (n,)

    @classmethod
    def none(cls) -> Boxes:
        few = np.zeros(0, int)
        return cls(few, few, np.zeros((0, 2, 4, 3)), np.zeros(0), np.zeros(0))

    @classmethod
    def of_all(cls, parts: Sequence[Boxes]) -> Boxes:
        """Those of one pair each, in one."""
        pair = np.repeat(np.arange(len(parts)), [len(b.pair) for b in parts])
        return cls(pair, *(np.concatenate(x) for x in zip(*(b[1:] for b in parts), strict=True)))

    def of(self, k: int) -> Boxes:
        """Those of the pair ``k``."""
        some = slice(*np.searchsorted(self.pair, [k, k + 1]))
        return Boxes(np.zeros(some.stop - some.start, int), *(x[some] for x in self[1:]))

    def holding(self, rect: np.ndarray, pair: np.ndarray, side: np.ndarray) -> np.ndarray:
        """Which boxes of its ``pair`` hold each rectangle ``(m, 4)`` in the own parameters of the
        face ``side``: a bit for each, in words ``(m, w)``."""
        words = 1 + (max(int(np.bincount(self.pair).max(initial=1)), 1) - 1) // WORD
        out = np.zeros((len(rect), words), np.uint64)
        first = np.searchsorted(self.pair, pair, side="left")
        k, q = _ranges(first, np.searchsorted(self.pair, pair, side="right"))
        L, r = self.lines[k, side[q]], rect[q]
        a, b = L[..., 0], L[..., 1]
        least = (np.where(a > 0.0, a * r[:, :1], a * r[:, 1:2]) + L[..., 2]
                 + np.where(b > 0.0, b * r[:, 2:3], b * r[:, 3:4]))  # fmt: skip
        on = np.flatnonzero((least >= -ON_LINE_MM).all(1))
        q, bit = q[on], (k - first[q])[on]
        np.bitwise_or.at(out, (q, bit // WORD), np.uint64(1) << (bit % WORD).astype(np.uint64))
        return out


class Beside(NamedTuple):
    """Cells beside a shared boundary (``Boundary.beside``)."""

    radius: np.ndarray  # (n,) every point of the cell is within it of the boundary
    in_band: np.ndarray  # (n,) every point of the cell within ``band - TOUCH_MM`` of the boundary
    near: np.ndarray  # (n,) ... within ``reach``
    across: np.ndarray  # (n, 2) extent across the boundary of the net's lines in u and in v
    aligned: np.ndarray  # (n,) one family of the net's lines follows the boundary
    at: np.ndarray  # (n,) the boundary passes no farther from the cell than it extends
    boxes: np.ndarray  # (n, w) the ``Boxes`` that hold the cell
    size: np.ndarray  # (n,) the cell's longest side, in halves of the lowest box (0: no boxes)

    def take(self, k: np.ndarray) -> Beside:
        return Beside(*(x[k] for x in self))


class Boundary:
    """Shared edges and vertices of an adjacent pair as polylines (a vertex: one point), each
    edge its own: joined end to end (as until 1.4), two separate shared edges had a straight
    segment between them, and an intersection along it was attributed to the shared boundary
    (S4-A). Every edge lies within ``sag`` of its polyline. ``bands``: the band at each point of
    every polyline, at most ``band``, which else is the one of them all."""

    def __init__(self, polys: Sequence[np.ndarray], sag: float, band: float, reach: float = 0.0,
                 bands: Sequence[np.ndarray] | None = None) -> None:  # fmt: skip
        self.sag, self.band, self.boxes = sag, band, Boxes.none()
        self.low = np.full(1, np.inf)  # half the height of the lowest box
        self.reach = max(NEAR_BANDS * band, reach)
        self._index(polys, bands or [np.full(len(x), band) for x in polys],
                    max(band / 8.0, SEGMENT_MM))  # fmt: skip

    def box(self, boxes: Boxes) -> None:
        """Take the ``boxes`` around the shared edges into account (of this pair alone)."""
        self.boxes = boxes
        self.low = np.array([0.5 * boxes.height.min(initial=np.inf)])

    def holds(self, a: Beside, b: Beside, ia, ib, cm: float, part=None) -> np.ndarray:
        """Per cell pair: is every contact between the two cells one at the shared boundary? One
        cell within ``band - TOUCH_MM`` of it is enough: a point of the other cell that touches
        it is then within ``band``, and one closer than ``cm`` is in the near part, where the
        faces must only not touch. (Until 1.4 both cells had to be inside: on a face whose
        lines do not follow the edge, a plane at a round hole, that takes L / r cells.) So are
        two cells in one of the ``Boxes``."""
        both = np.asarray(self.band + cm > self.reach)
        both = both if part is None else both[part]
        x, y = a.in_band[ia], b.in_band[ib]
        return np.where(both, x & y, x | y) | (a.boxes[ia] & b.boxes[ib]).any(1)

    def settled(self, a: Beside, b: Beside, ia, ib, gap: np.ndarray, open_: np.ndarray, cm: float,
                part=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """Per cell pair, ``gap`` apart, the distance asked of it: ``cm``, but beside what the
        faces share no clearance can hold; there they must not touch (``opening``). Of the pairs
        that are ``open_`` for ``cm`` the numbers of those apart by that, and which are at the
        shared boundary (``holds``)."""
        need = np.full(len(ia), cm)
        near = np.flatnonzero(open_ & a.near[ia] & b.near[ib])
        need[near] = opening(np.minimum(a.radius[ia[near]], b.radius[ib[near]]))
        apart = near[gap[near] >= need[near]]
        rest = open_.copy()
        rest[apart] = False
        return need, apart, rest & self.holds(a, b, ia, ib, cm, part)

    def outside(self, X: np.ndarray) -> np.ndarray:
        """How far each point is outside the band around the polylines (negative: inside), at the
        place where it is least so: near a cusp another one than the nearest."""
        r = X[:, None] - self.pts
        t = np.clip(np.einsum("nkj,kj->nk", r, self.tan), 0.0, self.len)
        return (np.linalg.norm(r - t[..., None] * self.tan, axis=2) - self.most).min(1)

    def beyond(self, X: np.ndarray) -> np.ndarray:
        """Points that no cell within the band can hold (``holds``: all of such a cell is within
        ``band - TOUCH_MM - sag`` of the polylines): two faces that touch there are never found
        apart."""
        return self.outside(X) > -TOUCH_MM - self.sag

    def undecided(self, x: np.ndarray) -> bool:
        """Whether a point may lie on either side of the rim of the band: closer to it than the
        polylines are to the edges."""
        return bool(self.beyond(x[None])[0]) and self.outside(x[None])[0] <= self.sag

    def _index(self, polys, bands, spacing: float) -> None:
        # per edge: points, tangents, lengths, places, turning, least and largest band, ends
        cols: list[tuple] = []
        seg, mid = [], []
        at, n = 0.0, 0
        for x, b in zip(polys, bands, strict=True):
            on = np.r_[True, np.linalg.norm(np.diff(x, axis=0), axis=1) > 0.0]
            x, b = x[on], b[on]
            m = max(len(x) - 1, 1)  # segments (a vertex: one of no length)
            d = np.diff(x, axis=0) if len(x) > 1 else np.zeros((1, 3))
            L = np.linalg.norm(d, axis=1)
            t = d / np.where(L > 0.0, L, 1.0)[:, None]
            bend = np.arctan2(np.linalg.norm(np.cross(t[:-1], t[1:]), axis=1),
                              np.einsum("ij,ij->i", t[:-1], t[1:]))  # fmt: skip
            place, turned = at + np.r_[0.0, np.cumsum(L[:-1])], np.r_[0.0, np.cumsum(bend)]
            ends = np.full(m, n), np.full(m, n + m - 1)
            cols.append((x[:m], t, L, place, turned, np.minimum(b[:m], b[-m:]),
                         np.maximum(b[:m], b[-m:]), *ends))  # fmt: skip
            c = np.maximum(np.ceil(L / spacing), 1).astype(int)
            # pieces of the segments, for the search of the nearest one
            of = np.repeat(np.arange(m), c)
            seg.append(n + of)
            mid.append((np.arange(len(of)) - np.repeat(np.cumsum(c) - c, c) + 0.5) * (L / c)[of])
            at += float(L.sum()) + 1.0
            n += m
        (self.pts, self.tan, self.len, self.run, self.turn, self.least, self.most, self.first,
         self.last) = (np.concatenate(c) for c in zip(*cols, strict=True))  # fmt: skip
        self.seg, mid = np.concatenate(seg), np.concatenate(mid)
        self.half = float((self.len / np.bincount(self.seg)).max()) / 2.0  # of the longest piece
        self.tree = cKDTree(self.pts[self.seg] + mid[:, None] * self.tan[self.seg])

    def _pieces(self, X: np.ndarray, k: int, part) -> tuple[np.ndarray, np.ndarray]:
        """The ``k`` pieces whose middles are nearest to each point, and how far these are."""
        far, piece = self.tree.query(X, k=k)
        return far.reshape(len(X), k), piece.reshape(len(X), k)

    def nearest(self, X: np.ndarray, part=None,
                within=np.inf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """Distance of each point from the polylines, the nearest segment, and the place on it. Of
        points farther than ``within`` the three pieces with the nearest middles are asked, which
        may miss it by half the length of a piece: never closer than the polylines."""
        n, k = len(X), min(3, len(self.seg))
        d, s, t = np.full(n, np.inf), np.zeros(n, int), np.zeros(n)
        some = np.arange(n)
        while len(some):
            far, piece = self._pieces(X[some], k, None if part is None else part[some])
            q = self.seg[piece]
            r = X[some, None] - self.pts[q]
            at = np.clip(np.einsum("nkj,nkj->nk", r, self.tan[q]), 0.0, self.len[q])
            off = np.linalg.norm(r - at[..., None] * self.tan[q], axis=2)
            if part is not None:  # a pair with few pieces of its own
                off[far >= 0.5 * self.away] = np.inf
            b, i = off.argmin(1), np.arange(len(some))
            d[some], s[some], t[some] = off[i, b], q[i, b], at[i, b]
            # one that was not asked is no closer than its middle less half its length
            open_ = (far[:, -1] - self.half < d[some]) & (d[some] <= within)
            some = some[open_] if k < len(self.seg) else some[:0]
            k = min(4 * k, len(self.seg))
        return d, s, t

    def distance(self, X: np.ndarray) -> np.ndarray:
        return self.nearest(X)[0]

    def _narrowest(self, k0: np.ndarray, k1: np.ndarray) -> np.ndarray:
        """The least band from the segments ``k0`` to ``k1`` of an edge."""
        if not len(k0):
            return np.zeros(0)
        k = _ranges(k0, k1 + 1)[0]
        return np.minimum.reduceat(self.least[k], np.r_[0, np.cumsum(k1 + 1 - k0)[:-1]])

    def beside(self, c: Any, known: Beside | None, side, part=None) -> Beside:
        """Per cell of ``c`` (``hullcells._Cells``) its place beside the boundary (``known``:
        that of its first cells; ``side``: of which of the two faces it is, one number or one per
        cell; ``part``: the pair of each one, ``Boundaries``).

        ``radius``: all of the cell is within it of the boundary. A chord of the boundary's
        polyline beside the cell, as long as the cell: all control points, so (convexity) the
        whole cell, lie within ``d`` of the chord. A curve that turns by ``theta`` < pi in all
        leaves its chord of length ``c`` by at most ``h = c / 2 tan(theta / 2)`` (no inscribed
        triangle turns more than the curve), and its projection covers the chord, so every
        point of the chord is within ``h`` of the polyline, which is within ``sag`` of the
        edge: ``radius = d + h + sag``."""
        side = np.broadcast_to(side, len(c))
        if known is not None:
            n = len(known.radius)
            if n == len(c):
                return known
            new = self.beside(c.take(slice(n, None)), None, side[n:],
                              None if part is None else part[n:])  # fmt: skip
            return Beside(*(np.concatenate(x) for x in zip(known, new, strict=True)))
        sag, band, reach = (x if part is None else x[part]
                            for x in (self.sag, self.band, self.reach))  # fmt: skip
        d, s, t = self.nearest(c.ctr, part, float(np.max(self.band)) + self.half)
        tan = self.tan[s]
        X = c.X - c.ctr[:, None]
        along = np.einsum("nkj,nj->nk", X, tan)
        G = (X - along[..., None] * tan[:, None]).reshape(*c.P.shape[:3], 3)
        across = np.stack([np.linalg.norm(np.ptp(G, axis=1), axis=2).max(1),
                           np.linalg.norm(np.ptp(G, axis=2), axis=2).max(1)], 1)  # fmt: skip
        at, ends = self.run[s] + t, []
        for x in (at + along.min(1), at + along.max(1)):
            k = np.searchsorted(self.run, x, side="right") - 1
            k = np.clip(k, self.first[s], self.last[s])
            r = np.clip(x - self.run[k], 0.0, self.len[k])
            ends.append((k, self.pts[k] + r[:, None] * self.tan[k]))
        (k0, p), (k1, q) = ends
        theta = self.turn[k1] - self.turn[k0]
        L2 = np.einsum("nj,nj->n", q - p, q - p)
        h = np.where(theta < 3.0, 0.5 * np.sqrt(L2) * np.tan(0.5 * np.minimum(theta, 3.0)),
                     np.inf)  # fmt: skip
        r = c.X - p[:, None]
        w = np.einsum("nkj,nj->nk", r, q - p) / np.where(L2 > 0.0, L2, 1.0)[:, None]
        r = r - np.clip(w, 0.0, 1.0)[..., None] * (q - p)[:, None]
        radius = np.linalg.norm(r, axis=2).max(1) + h + sag
        follows = (across <= ALIGNED * np.maximum(c.side, 1e-300)).any(1)
        pair = np.zeros(len(c), int) if part is None else part
        boxes = self.boxes.holding(native(c.rect, c.arc), pair, side)
        in_band = radius <= band - TOUCH_MM
        k = np.flatnonzero(in_band)
        in_band[k] = radius[k] <= self._narrowest(k0[k], k1[k]) - TOUCH_MM
        return Beside(radius, in_band, radius <= reach, across, follows, d <= across.max(1), boxes,
                      c.side.max(1) / self.low[pair])  # fmt: skip


class Boundaries(Boundary):
    """Those of several pairs of faces (module doc): ``part`` is the number of a cell's pair."""

    def __init__(self, parts: Sequence[Boundary]) -> None:
        self.sag, self.band, self.reach = (np.array([getattr(b, x) for b in parts], float)
                                           for x in ("sag", "band", "reach"))  # fmt: skip
        first = np.cumsum([0] + [len(b.pts) for b in parts])
        place = np.cumsum([0.0] + [b.run[-1] + b.len[-1] + 1.0 for b in parts])

        def of_all(name: str, add=None) -> np.ndarray:
            return np.concatenate([getattr(b, name) + (0 if add is None else add[k])
                                   for k, b in enumerate(parts)])  # fmt: skip

        self.pts, self.tan, self.len, self.turn, self.least = map(
            of_all, ("pts", "tan", "len", "turn", "least"))  # fmt: skip
        self.first, self.last, self.seg = (of_all(x, first) for x in ("first", "last", "seg"))
        self.run, self.low = of_all("run", place), of_all("low")
        self.half = max(b.half for b in parts)
        self.boxes = Boxes.of_all([b.boxes for b in parts])
        of = np.repeat(np.arange(len(parts)), [len(b.seg) for b in parts])
        # a coordinate more, in which two pairs are farther apart than anything in space
        self.away = 1e3 * (1.0 + float(np.abs(self.pts).max()))
        at = np.concatenate([b.tree.data for b in parts])
        self.tree = cKDTree(np.column_stack([at, self.away * of]))

    def _pieces(self, X: np.ndarray, k: int, part) -> tuple[np.ndarray, np.ndarray]:
        return super()._pieces(np.column_stack([X, self.away * part]), k, part)


def tight_band(tol, wedge) -> np.ndarray:
    """How far from an edge of the tolerance ``tol`` the positions of two faces that meet there at
    the angles ``wedge`` (radians; nan: not known) are undefined: ``(2 tol + TOUCH_MM) /
    sin(wedge / 2)``."""
    wedge = np.clip(np.nan_to_num(wedge, nan=math.pi), math.radians(LEAST_DEG), math.pi)
    lean = np.minimum(np.sin(0.5 * wedge), BAND_SAG_ROOM)
    return np.maximum((2.0 * np.asarray(tol) + TOUCH_MM) / lean, TIGHT_MM)


def hull_band(binfo: dict, cm: float, cap: float) -> float:
    """The wide band of an adjacent pair (1.1): ``(eps + cm) / sin(alpha / 2)`` with ``eps`` twice
    the largest tolerance of the shared edges and ``alpha`` the smallest angle between the faces
    along them, at least ``BAND_MIN_MM``, at most the near band of the relative check (``cap``).
    Faces that meet at a small angle can cross within their tolerances farther from the edge; that
    is the distance this band allows. Pairs sharing only vertices converge on a point at an
    unmeasured angle: ``VERTEX_BAND_MM``, with twice the vertices' tolerance as ``eps``."""
    eps, alpha = binfo["eps_mm"], binfo.get("wedge_deg")
    if binfo.get("vertex_only"):
        return min(cap, max(VERTEX_BAND_MM, eps))
    if alpha is None:
        return min(cap, max(BAND_MIN_MM, 4.0 * eps))
    lean = math.sin(math.radians(max(alpha, LEAST_DEG)) / 2.0)
    return min(cap, max(BAND_MIN_MM, (eps + cm) / min(lean, BAND_SAG_ROOM)))


def band_sag(band: float) -> float:
    """How far a shared edge may lie from its polyline when the band is ``band`` wide."""
    return min(max(band / SAG_SHARE, SAG_MIN_MM), band / 10.0)


def touching(binfo: dict) -> float:
    """How far from a shared edge two faces that do not cross can be ``TOUCH_MM`` or less apart,
    their edges' tolerances included: 5.7 mm in a wedge of 1e-4 degrees. Two points that close say
    nothing there."""
    alpha = binfo.get("wedge_deg")
    alpha = math.radians(min(90.0 if alpha is None else alpha, 90.0))
    return (binfo.get("eps_mm", 0.0) + TOUCH_MM) / max(math.sin(alpha), 1e-300)


__all__ = [
    "BAND_MIN_MM",
    "BAND_SAG_ROOM",
    "NEAR_BANDS",
    "OPENS_MM",
    "TOUCH_MM",
    "VERTEX_BAND_MM",
    "Beside",
    "Boundaries",
    "Boundary",
    "Boxes",
    "band_sag",
    "hull_band",
    "opening",
    "tight_band",
    "touching",
]

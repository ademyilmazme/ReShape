"""S4: what two adjacent faces share, and the part around it (reports 25 and 37).

Two faces that share an edge meet there, so no clearance can be asked of them at the edge. Three
distances around the shared edges and vertices matter:

- the **tight band** (``tight_band``): as far as the edges' own tolerances leave the faces'
  positions undefined. Nothing can be decided inside it, on any B-Rep;
- the **wide band** (``hull_band``): as far as faces that meet at the edge may be closer than the
  clear margin. Until report 37 everything inside it was passed. It passes nothing now; between
  the two bands a computed contact counts as a witness only where the crossing is proved;
- the **near part** (``Beside.near``): where a gap below the clear margin is the faces' meeting,
  not a wall too thin. There they must be apart by more than ``TOUCH_MM``, and close to the shared
  boundary by the amount ``opening`` asks for.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from ..kernel import ShapeHandle
from ..kernel.bezier import edge_wedge_deg
from ..kernel.checks import face_vertices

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
# Two edges that are tangent where they leave a common corner part as r^2 / 2R (a fillet ending on
# a flat face, R = 6 mm: below TOUCH_MM up to 0.011 mm from the corner). No fixed distance holds
# there. Nearer than this to the boundary the gap has to open with r^2, for radii up to 125 mm
OPENS_MM = 0.05
# sag of the polylines, a share of the band. What lies less than two of it from the band's rim is
# neither attributed nor beyond (SimJEB 9: a contact 0.0104 mm from the edge, band 0.0113)
SAG_SHARE = 64.0
SAG_MIN_MM = 2e-5
ALIGNED = 0.2  # a cell's lines follow the boundary when they cross it by less than this share


def opening(r: np.ndarray) -> np.ndarray:
    """How far apart two faces have to be at the distance ``r`` from what they share: ``TOUCH_MM``,
    and ``TOUCH_MM (r / OPENS_MM)^2`` nearer than ``OPENS_MM``. The rim of the narrowest band
    (``TIGHT_MM``) asks for 1e-9 mm, a hundred times the rounding error of a cell a metre from
    the origin. Always positive: two faces that meet beside the boundary are never shown apart."""
    return TOUCH_MM * np.minimum(1.0, (np.asarray(r) / OPENS_MM) ** 2)


class Beside(NamedTuple):
    """Cells beside a shared boundary (``Boundary.beside``)."""

    radius: np.ndarray  # (n,) every point of the cell is within it of the boundary
    in_band: np.ndarray  # (n,) every point of the cell within ``band - TOUCH_MM`` of the boundary
    near: np.ndarray  # (n,) ... within ``reach``
    across: np.ndarray  # (n, 2) extent across the boundary of the net's lines in u and in v
    aligned: np.ndarray  # (n,) one family of the net's lines follows the boundary
    at: np.ndarray  # (n,) the boundary passes no farther from the cell than it extends


class Boundary:
    """Shared edges and vertices of an adjacent pair as polylines (a vertex: one point), each
    edge its own: joined end to end (as until 1.4), two separate shared edges had a straight
    segment between them, and an intersection along it was attributed to the shared boundary
    (S4-A). Every edge lies within ``sag`` of its polyline."""

    def __init__(self, polys: list[np.ndarray], sag: float, band: float,
                 reach: float = 0.0) -> None:  # fmt: skip
        self.sag, self.band = sag, band
        self.reach = max(NEAR_BANDS * band, reach)
        self._index(polys, max(band / 8.0, SEGMENT_MM))

    def holds(self, a: Beside, b: Beside, ia, ib, cm: float) -> np.ndarray:
        """Per cell pair: is every contact between the two cells one at the shared boundary? One
        cell within ``band - TOUCH_MM`` of it is enough: a point of the other cell that touches
        it is then within ``band``, and one closer than ``cm`` is in the near part, where the
        faces must only not touch. (Until 1.4 both cells had to be inside: on a face whose
        lines do not follow the edge, a plane at a round hole, that takes L / r cells.)"""
        if self.band + cm > self.reach:
            return a.in_band[ia] & b.in_band[ib]
        return a.in_band[ia] | b.in_band[ib]

    def beyond(self, d: np.ndarray) -> np.ndarray:
        """Points at the distances ``d`` from the polylines that no cell within the band can hold
        (``holds``: all of such a cell is within ``band - TOUCH_MM - sag`` of them): two faces
        that touch there are never found apart."""
        return d > self.band - TOUCH_MM - self.sag

    def _index(self, polys, spacing: float) -> None:
        cols: list[tuple] = []  # per edge: points, tangents, lengths, places, turning, ends
        seg, mid = [], []
        at, n = 0.0, 0
        for x in polys:
            x = x[np.r_[True, np.linalg.norm(np.diff(x, axis=0), axis=1) > 0.0]]
            m = max(len(x) - 1, 1)  # segments (a vertex: one of no length)
            d = np.diff(x, axis=0) if len(x) > 1 else np.zeros((1, 3))
            L = np.linalg.norm(d, axis=1)
            t = d / np.where(L > 0.0, L, 1.0)[:, None]
            bend = np.arctan2(np.linalg.norm(np.cross(t[:-1], t[1:]), axis=1),
                              np.einsum("ij,ij->i", t[:-1], t[1:]))  # fmt: skip
            place, turned = at + np.r_[0.0, np.cumsum(L[:-1])], np.r_[0.0, np.cumsum(bend)]
            ends = np.full(m, n), np.full(m, n + m - 1)
            cols.append((x[:m], t, L, place, turned, *ends))
            for k in range(m):  # pieces of the segments, for the search of the nearest one
                c = max(1, int(np.ceil(L[k] / spacing)))
                seg.append(np.full(c, n + k))
                mid.append((np.arange(c) + 0.5) * L[k] / c)
            at += float(L.sum()) + 1.0
            n += m
        self.pts, self.tan, self.len, self.run, self.turn, self.first, self.last = (
            np.concatenate(c) for c in zip(*cols, strict=True)
        )
        self.seg = np.concatenate(seg)
        self.tree = cKDTree(self.pts[self.seg] + np.concatenate(mid)[:, None] * self.tan[self.seg])

    def nearest(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of the segments with the nearest pieces: distance of each point, the segment, and
        the place on it (never closer than the whole boundary)."""
        k = min(3, len(self.seg))
        s = self.seg[self.tree.query(X, k=k)[1].reshape(len(X), k)]
        r = X[:, None] - self.pts[s]
        t = np.clip(np.einsum("nkj,nkj->nk", r, self.tan[s]), 0.0, self.len[s])
        d = np.linalg.norm(r - t[..., None] * self.tan[s], axis=2)
        b = d.argmin(1)
        i = np.arange(len(X))
        return d[i, b], s[i, b], t[i, b]

    def distance(self, X: np.ndarray) -> np.ndarray:
        return self.nearest(X)[0]

    def beside(self, c: Any) -> Beside:
        """Per cell of ``c`` (``hullcells._Cells``) its place beside the boundary.

        ``radius``: all of the cell is within it of the boundary. A chord of the boundary's
        polyline beside the cell, as long as the cell: all control points, so (convexity) the
        whole cell, lie within ``d`` of the chord. A curve that turns by ``theta`` < pi in all
        leaves its chord of length ``c`` by at most ``h = c / 2 tan(theta / 2)`` (no inscribed
        triangle turns more than the curve), and its projection covers the chord, so every
        point of the chord is within ``h`` of the polyline, which is within ``sag`` of the
        edge: ``radius = d + h + sag``."""
        d, s, t = self.nearest(c.ctr)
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
        radius = np.linalg.norm(r, axis=2).max(1) + h + self.sag
        follows = (across <= ALIGNED * np.maximum(c.side, 1e-300)).any(1)
        return Beside(radius, radius <= self.band - TOUCH_MM, radius <= self.reach, across, follows,
                      d <= across.max(1))  # fmt: skip


def hull_band(
    result: ShapeHandle, res_tol: dict, edges: list[int], i: int, j: int, cm: float, cap: float
) -> tuple[float, dict]:
    """The wide band of an adjacent pair (1.1), and what ``tight_band`` needs: ``(eps + cm) /
    sin(alpha / 2)`` with ``eps`` twice the largest result tolerance of the shared edges and
    ``alpha`` the smallest angle between the faces along them (normals at the edge points), at
    least ``BAND_MIN_MM``, at most the near band of the relative check (``cap``). Faces that
    meet at a small angle can cross within their tolerances farther from the edge; that is the
    distance this band allows. Pairs sharing only vertices: ``VERTEX_BAND_MM``, and twice the
    vertices' tolerance as ``eps``."""
    ids = result.index.edges
    eps = 2.0 * max([res_tol.get(ids[e], 0.0) for e in edges] or [0.0])
    if not edges:  # shared vertices only: faces converge on a point at an unmeasured angle
        both = set(face_vertices(result, i)) & set(face_vertices(result, j))
        eps = 2.0 * max([res_tol.get(result.index.vertices[v], 0.0) for v in both] or [0.0])
        return min(cap, max(VERTEX_BAND_MM, eps)), {"eps_mm": eps, "vertex_only": True}
    wedges = [w for w in (edge_wedge_deg(result, e, i, j) for e in edges) if w is not None]
    if not wedges:
        return min(cap, max(BAND_MIN_MM, 4.0 * eps)), {"eps_mm": eps, "wedge_deg": None}
    alpha = max(min(wedges), 0.5)
    band = (eps + cm) / min(math.sin(math.radians(alpha) / 2.0), BAND_SAG_ROOM)
    return min(cap, max(BAND_MIN_MM, band)), {"eps_mm": eps, "wedge_deg": min(wedges)}


def band_sag(band: float) -> float:
    """How far a shared edge may lie from its polyline when the band is ``band`` wide."""
    return min(max(band / SAG_SHARE, SAG_MIN_MM), band / 10.0)


def tight_band(binfo: dict) -> float:
    """The part around what two faces share inside which its tolerances leave their positions
    undefined: ``(eps + TOUCH_MM) / sin(alpha / 2)``."""
    alpha = max(binfo.get("wedge_deg") or 180.0, 0.5)
    lean = min(math.sin(math.radians(alpha) / 2.0), BAND_SAG_ROOM)
    return max(TIGHT_MM, (binfo.get("eps_mm", 0.0) + TOUCH_MM) / lean)


__all__ = [
    "BAND_MIN_MM",
    "BAND_SAG_ROOM",
    "NEAR_BANDS",
    "OPENS_MM",
    "TOUCH_MM",
    "VERTEX_BAND_MM",
    "Beside",
    "Boundary",
    "band_sag",
    "hull_band",
    "opening",
    "tight_band",
]

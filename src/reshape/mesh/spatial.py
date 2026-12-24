"""Nearest-triangle queries on numpy meshes: exact point-triangle distance and a spatial index.

Evidence for the design: E9 and ``research/prototypes/e9_proximity/README.md``. Both exact
methods agree with brute force to 1e-9 mm. The kd-tree on triangle centroids is 3-7x faster on
regular meshes but degrades on needle-heavy CAD tessellations, where the candidate radius
``r_max`` (largest centroid-to-vertex distance) becomes huge; a bounding-box R-tree adapts to
each triangle's own extent. The default is therefore ``rtree``; ``kdtree`` is the E9
centroid method, kept as an option for regular meshes.

Both methods first get an upper bound ``d_ub`` from the exact distance to the nearest few
centroids (one batched ``cKDTree`` query), then collect every triangle that can be closer
(box intersection for ``rtree``, centroid radius ``d_ub + r_max`` for ``kdtree``) and take the
exact minimum over them, so the result is exact, not approximate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from rtree import index as rtree_index
from scipy.spatial import cKDTree

METHODS = ("rtree", "kdtree")
BATCH = 2048  # points per batch of ``TriangleIndex.nearest`` and ``count_within``
PAIRS = 1_000_000  # (point, triangle) pairs per evaluation in ``count_within``
ALL_PAIRS = 20_000  # as many are all looked at, without a search
PIECES = 500_000  # of the triangles for that search, at most
THIN = 1e-4  # height over the longest side of a triangle. In thinner ones the signs that say where
# the nearest point lies drown in rounding: on needles of 100 mm the distance was 1e-7 mm too large
# at 1e-4, 0.003 mm at 1e-6 and 50 mm at 1e-8. With a look at the edges it is right to 4e-5 mm


def _closest_on_segments(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Closest point of segment ``ab`` to ``p`` (a point if ``a == b``), elementwise."""
    ab = b - a
    denom = (ab * ab).sum(axis=1)
    safe = np.where(denom > 0, denom, 1.0)
    t = np.clip(((p - a) * ab).sum(axis=1) / safe, 0.0, 1.0)
    return a + ab * np.where(denom > 0, t, 0.0)[:, None]


def closest_points_on_triangles(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """Closest point of triangle ``(a, b, c)`` to ``p``, elementwise over rows of (n, 3) arrays.

    Vectorised region test of Ericson, Real-Time Collision Detection 5.1.5. For a ``THIN``
    triangle its signs are rounding, and undefined (0/0) for one without an area: the best of its
    inner point and the nearest ones on its three edges is taken.
    """
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        inside = a + ab * (vb / denom)[:, None] + ac * (vc / denom)[:, None]
        t_ab = (d1 / (d1 - d3))[:, None]
        t_ac = (d2 / (d2 - d6))[:, None]
        t_bc = ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None]
        on_ab = a + ab * t_ab
        on_ac = a + ac * t_ac
        on_bc = b + (c - b) * t_bc
    result = inside
    result = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[:, None], on_bc, result)
    result = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None], on_ac, result)
    result = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, result)
    result = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None], on_ab, result)
    result = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, result)
    result = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, result)
    bb, cc, bc = (np.einsum("ij,ij->i", x, y) for x, y in ((ab, ab), (ac, ac), (ab, ac)))
    longest = np.maximum(np.maximum(bb, cc), bb + cc - 2.0 * bc)
    thin = bb * cc - bc * bc <= (THIN * longest) ** 2  # height times longest side, squared
    bad = np.flatnonzero(thin | ~np.isfinite(result).all(axis=1))
    if len(bad):
        q, A, B, C, AB, AC = (x[bad] for x in (p, a, b, c, ab, ac))
        with np.errstate(divide="ignore", invalid="ignore"):
            v, w = (np.nan_to_num(x[bad] / denom[bad], posinf=0.0, neginf=0.0) for x in (vb, vc))
        v = v.clip(0.0, 1.0)[:, None]  # inside the triangle, whatever the signs say
        options = np.stack([A + AB * v + AC * np.clip(w[:, None], 0.0, 1.0 - v),
                            _closest_on_segments(q, A, B), _closest_on_segments(q, B, C),
                            _closest_on_segments(q, C, A)])  # fmt: skip
        dist = np.linalg.norm(options - q, axis=2)
        result[bad] = options[dist.argmin(axis=0), np.arange(len(bad))]
    return result


@dataclass(frozen=True, slots=True)
class NearestResult:
    distance: np.ndarray  # (n,) exact distance to the nearest triangle
    triangle: np.ndarray  # (n,) index of that triangle
    point: np.ndarray  # (n, 3) closest point on it


class TriangleIndex:
    """Exact nearest-triangle queries over ``vertices`` (n, 3) and ``triangles`` (m, 3)."""

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray, method: str = "rtree") -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        v = np.asarray(vertices, dtype=np.float64)
        t = np.asarray(triangles, dtype=np.int64)
        if v.ndim != 2 or v.shape[1] != 3 or t.ndim != 2 or t.shape[1] != 3 or len(t) == 0:
            raise ValueError("need vertices (n, 3) and a non-empty triangle array (m, 3)")
        if t.min() < 0 or t.max() >= len(v):
            raise ValueError("triangle indices out of range")
        self.method = method
        self._tri = v[t]  # (m, 3, 3)
        self._centroids = self._tri.mean(axis=1)
        self._tree = cKDTree(self._centroids)
        self._r_max = float(np.linalg.norm(self._tri - self._centroids[:, None, :], axis=2).max())
        self._rtree = None
        if method == "rtree":
            lo, hi = self._tri.min(axis=1), self._tri.max(axis=1)
            props = rtree_index.Property()
            props.dimension = 3
            self._rtree = rtree_index.Index(
                ((i, (*lo[i], *hi[i]), None) for i in range(len(lo))), properties=props
            )

    @property
    def n_triangles(self) -> int:
        return len(self._tri)

    def _exact(self, p: np.ndarray, tri_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = self._tri[tri_ids]
        pts = np.broadcast_to(p, (len(tri_ids), 3))
        q = closest_points_on_triangles(pts, t[:, 0], t[:, 1], t[:, 2])
        return np.linalg.norm(q - p, axis=1), q

    def nearest(
        self, points: np.ndarray, *, cancel_check: Callable[[], None] | None = None
    ) -> NearestResult:
        """Exact nearest triangle of every point; ``rtree``: in batches of ``BATCH`` points
        (one box query and one vectorised distance computation per batch, the same result as
        one point at a time). ``cancel_check`` runs every batch (every 256 points)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        distance = np.empty(n)
        triangle = np.empty(n, dtype=np.int64)
        foot = np.empty((n, 3))
        k = min(4, self.n_triangles)
        if self._rtree is None:
            return self._nearest_each(pts, k, cancel_check)
        tri = self._tri
        for s0 in range(0, n, BATCH):
            if cancel_check is not None:
                cancel_check()
            P = pts[s0 : s0 + BATCH]
            b = len(P)
            _, seeds = self._tree.query(P, k=k)
            seeds = np.asarray(seeds).reshape(b, k)
            rows = np.repeat(np.arange(b), k)
            sid = seeds.ravel()
            q = closest_points_on_triangles(P[rows], tri[sid, 0], tri[sid, 1], tri[sid, 2])
            d_ub = np.linalg.norm(q - P[rows], axis=1).reshape(b, k).min(axis=1)
            d_ub = d_ub * (1.0 + 1e-9) + 1e-12
            cand, counts = self._rtree.intersection_v(P - d_ub[:, None], P + d_ub[:, None])
            cand = np.asarray(cand, dtype=np.int64)
            counts = np.asarray(counts, dtype=np.int64)
            # the seeds too (each point then has a candidate whatever the rounding of its box)
            owner = np.r_[np.repeat(np.arange(b), counts), rows]
            cand = np.r_[cand, sid]
            q = closest_points_on_triangles(P[owner], tri[cand, 0], tri[cand, 1], tri[cand, 2])
            d = np.linalg.norm(q - P[owner], axis=1)
            # the first minimum of each point's candidates (in query order, as one at a time)
            order = np.lexsort((np.arange(len(d)), d, owner))
            first = order[np.r_[0, np.flatnonzero(np.diff(owner[order])) + 1]]
            distance[s0 : s0 + b] = d[first]
            triangle[s0 : s0 + b] = cand[first]
            foot[s0 : s0 + b] = q[first]
        return NearestResult(distance, triangle, foot)

    def within(self, points: np.ndarray, radius: float) -> NearestResult:
        """Nearest triangle of every point that has one within ``radius``; distance ``inf``
        and triangle -1 elsewhere. Cheaper than ``nearest`` for points far from the mesh (only
        boxes of half-width ``radius`` are queried)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        distance = np.full(n, np.inf)
        triangle = np.full(n, -1, dtype=np.int64)
        foot = np.full((n, 3), np.nan)
        tri = self._tri
        for s0 in range(0, n, BATCH):
            P = pts[s0 : s0 + BATCH]
            if self._rtree is not None:
                cand, counts = self._rtree.intersection_v(P - radius, P + radius)
                cand = np.asarray(cand, dtype=np.int64)
                owner = np.repeat(np.arange(len(P)), np.asarray(counts, dtype=np.int64))
            else:
                lists = self._tree.query_ball_point(P, radius + self._r_max * (1.0 + 1e-9))
                owner = np.repeat(np.arange(len(P)), [len(c) for c in lists])
                cand = np.asarray([i for c in lists for i in c], dtype=np.int64)
            if not len(cand):
                continue
            q = closest_points_on_triangles(P[owner], tri[cand, 0], tri[cand, 1], tri[cand, 2])
            d = np.linalg.norm(q - P[owner], axis=1)
            ok = d <= radius
            owner, cand, q, d = owner[ok], cand[ok], q[ok], d[ok]
            if not len(d):
                continue
            order = np.lexsort((np.arange(len(d)), d, owner))
            first = order[np.r_[0, np.flatnonzero(np.diff(owner[order])) + 1]]
            distance[s0 + owner[first]] = d[first]
            triangle[s0 + owner[first]] = cand[first]
            foot[s0 + owner[first]] = q[first]
        return NearestResult(distance, triangle, foot)

    def touching(self, points: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every pair of a point and a triangle that are no farther apart than ``radius`` (one
        value per point): the indices of both."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        found = [(np.zeros(0, np.int64), np.zeros(0, np.int64))]
        for s0 in range(0, len(pts), BATCH):
            P, r = pts[s0 : s0 + BATCH], radius[s0 : s0 + BATCH]
            if self._rtree is not None:
                cand, counts = self._rtree.intersection_v(P - r[:, None], P + r[:, None])
            else:
                lists = self._tree.query_ball_point(P, r + self._r_max * (1.0 + 1e-9))
                cand, counts = [i for c in lists for i in c], [len(c) for c in lists]
            cand = np.asarray(cand, dtype=np.int64)
            owner = np.repeat(np.arange(len(P)), np.asarray(counts, dtype=np.int64))
            t = self._tri[cand]
            q = closest_points_on_triangles(P[owner], t[:, 0], t[:, 1], t[:, 2])
            ok = np.linalg.norm(q - P[owner], axis=1) <= r[owner]
            found.append((s0 + owner[ok], cand[ok]))
        node, tri = (np.concatenate(x) for x in zip(*found, strict=True))
        return node, tri

    def _nearest_each(self, pts: np.ndarray, k: int, cancel_check) -> NearestResult:
        """The ``kdtree`` method, one point at a time (centroid radius candidates)."""
        n = len(pts)
        distance = np.empty(n)
        triangle = np.empty(n, dtype=np.int64)
        foot = np.empty((n, 3))
        _, seeds = self._tree.query(pts, k=k)
        seeds = np.asarray(seeds).reshape(n, k)
        for i in range(n):
            if cancel_check is not None and i % 256 == 0:
                cancel_check()
            p = pts[i]
            d_seed, _ = self._exact(p, seeds[i])
            d_ub = float(d_seed.min()) * (1.0 + 1e-9) + 1e-12
            cand = np.asarray(
                self._tree.query_ball_point(p, d_ub + self._r_max * (1.0 + 1e-9)), dtype=np.int64
            )
            d, q = self._exact(p, cand)
            j = int(d.argmin())
            distance[i], triangle[i], foot[i] = d[j], cand[j], q[j]
        return NearestResult(distance, triangle, foot)


def count_within(pts: np.ndarray, t: np.ndarray, tol: float) -> int:
    """How many points are within ``tol`` of one of the triangles ``t``. The triangles are cut
    into pieces no larger than that: a point is within ``tol`` when the centre of a piece is, and
    is not when none is within that and a piece's size. The exact distance is left for those in
    between (SimJEB 394, a plate with 839 holes: triangles as long as the plate, and until report
    39 each node was measured from all of those whose centre was within that length)."""
    if len(pts) * len(t) <= ALL_PAIRS:
        n, m = len(pts), len(t)
        return int(_nearly(pts, t, np.repeat(np.arange(n), m), np.tile(np.arange(m), n), tol).sum())
    centre, of, size = _pieces(t, 0.5 * tol)
    tree, reach = cKDTree(centre), tol + size * (1.0 + 1e-9)
    d = tree.query(pts, distance_upper_bound=reach)[0]
    rest = pts[(d > tol) & np.isfinite(d)]
    count = int((d <= tol).sum())
    for s in range(0, len(rest), BATCH):
        sub = rest[s : s + BATCH]
        found = tree.query_ball_point(sub, reach)
        node = np.repeat(np.arange(len(sub)), [len(x) for x in found])
        pairs = np.unique(node * len(t) + of[np.concatenate(found).astype(np.int64)])
        count += int(_nearly(sub, t, pairs // len(t), pairs % len(t), tol).sum())
    return count


def _nearly(pts: np.ndarray, t: np.ndarray, node, tri, tol: float) -> np.ndarray:
    """Per point: is it within ``tol`` of one of the triangles it is paired with?"""
    d = np.full(len(pts), np.inf)
    for c in range(0, len(node), PAIRS):
        nn, cc = node[c : c + PAIRS], tri[c : c + PAIRS]
        q = closest_points_on_triangles(pts[nn], t[cc, 0], t[cc, 1], t[cc, 2])
        np.minimum.at(d, nn, np.linalg.norm(q - pts[nn], axis=1))
    return d <= tol


def _pieces(t: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray, float]:
    """The triangles cut across their longest sides until no corner is farther than ``size`` from
    the centre of its piece: the centres, the triangle each belongs to, and the largest such
    distance (more than ``size`` where that takes too many pieces)."""
    of, centre, own, far, count = np.arange(len(t)), [], [], 0.0, 0
    while len(t):
        c = t.mean(axis=1)
        r = np.linalg.norm(t - c[:, None], axis=2).max(axis=1)
        done = (r <= size) | (count + 2 * len(t) > PIECES)
        centre.append(c[done])
        own.append(of[done])
        far, count = max(far, float(r[done].max(initial=0.0))), count + int(done.sum())
        t, of = t[~done], of[~done]
        k = np.arange(len(t))
        side = np.linalg.norm(t[:, [1, 2, 0]] - t, axis=2).argmax(axis=1)
        a, b, c = (t[k, (side + n) % 3] for n in range(3))
        m = 0.5 * (a + b)
        t = np.concatenate([np.stack([a, m, c], axis=1), np.stack([m, b, c], axis=1)])
        of = np.concatenate([of, of])
    return np.concatenate(centre), np.concatenate(own), far

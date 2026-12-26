"""The smooth groups of a mesh: triangles connected over the edges that are no creases; and, where
such a group is large, a wall (``WALL``), the errors of the creases about it put right first.

The classifier (``edges``) misses an edge of a crease here and there, and one missed edge joins two
faces into one group; and it finds creases where none are. The surfaces of a small group part it
again, or take in its pieces. The seven walls of a cooled turbine blade, 100 000 triangles and more
each, held the planes of a hundred ribs and the fillets of film holes by a few edges, and had 4000
holes of a triangle or two: no surface held any of those groups. Three steps:

**Broken chords** (``broken``). The facets of a smooth face leave it by no more than the mesh's
chord error. An edge inside one tells the curvature across it: the angle over the distance between
the middles of its two triangles; and so how far the larger of them, of altitude ``h``, is off the
face: ``angle * h**2 / (4 * (h1 + h2))``. Where that is ``BROKEN`` times the mesh's chord error, the
two triangles are not on one smooth face, however small the angle. (A triangle of a rib 1 mm wide
beside the facets of a wall, a twentieth of that, at 10 degrees: 0.04 mm in a mesh of 0.003 mm. Of
the borders between the planes and the freeform walls of that blade that the classifier had missed
two thirds are found, of the edges inside its walls 0.04 % are.) Such an edge alone is no crease: it
is one only where a piece comes off by it that creases enclose for the most part already.

**Scraps** (``_mended``). A piece of a few triangles (``SCRAP``) says nothing of a surface of its
own. It goes back to the large group beside it if so much of its border (``HANGS``) lies on edges
that are no broken chords: those may well be inside one smooth face.

**Parts** (``parted``). A crease of which most is there still has gaps where its angle fades: the
rim of a film hole that meets the wall at 15 to 90 degrees, the tangent line of a fillet. The group
is divided into the basins of the distance from its creases, whose borders cross every neck at its
narrowest. Then each basin is joined to the neighbour with which it has the longest open border, the
widest necks first, until every neck left is open for at most a tenth of the common border, or
narrower than a twentieth of the smaller part's size, the root of its area (``NARROW``). A part of
fewer than ``PART`` triangles is no face but a crumb between false creases, and goes back.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra

from .meshgraph import EdgeTable

WALL = 40_000  # triangles of a wall: a group so large that its creases are looked at again
BROKEN = 3.0  # times the mesh's chord error: what an edge inside a smooth face never implies
SCRAP = 20  # triangles of a scrap, at most (a seed patch of the segmentation has as many)
HANGS = 0.3  # share of its border by which a scrap hangs on the group it belongs to
NARROW = ((0.5, 0.25), (0.2, 0.1), (0.1, 0.05))  # what is open of a border, as shares of it and
# of the size of the smaller part: two are joined where both are more
PART = 500  # triangles of a part, at least


def implied_sag(table: EdgeTable) -> np.ndarray:
    """Per edge: how far the larger of its triangles is off the surface if that is smooth there."""
    length = np.maximum(table.length, 1e-300)
    h = 2.0 * table.tri_area[table.tri] / length[:, None]
    return table.alpha * h.max(axis=1) ** 2 / (4.0 * np.maximum(h.sum(axis=1), 1e-300))


def _components(tri: np.ndarray, m: int) -> np.ndarray:
    g = sp.coo_matrix((np.ones(len(tri)), (tri[:, 0], tri[:, 1])), shape=(m, m))
    return connected_components(g, directed=False)[1].astype(np.int64)  # (pairs of them are keys)


def broken(table: EdgeTable, free: np.ndarray, cap_mm: float) -> np.ndarray:
    """The edges among ``free`` (per edge: inside a group) that are broken chords and take a piece
    off. A piece that they enclose for the most part goes back to the neighbour it turns into
    least."""
    cut = free & (implied_sag(table) > BROKEN * cap_mm)
    m = len(table.triangles)
    piece = _components(table.tri[free & ~cut], m)
    while True:
        p = piece[table.tri]
        apart = p[:, 0] != p[:, 1]
        before, new = (np.bincount(p[e].ravel(), np.repeat(table.length[e], 2), m)
                       for e in (~free & apart, cut & apart))  # fmt: skip
        weak = (new > before)[p]
        e = np.flatnonzero(cut & apart & weak.any(axis=1))
        if not len(e):
            return cut & apart
        a, b = np.r_[p[e, 0], p[e, 1]], np.r_[p[e, 1], p[e, 0]]
        length, k = np.tile(table.length[e], 2), np.r_[weak[e, 0], weak[e, 1]]
        key, at = np.unique(a * m + b, return_inverse=True)
        turn = (np.bincount(at, length * np.tile(table.alpha[e], 2))
                / np.maximum(np.bincount(at, length), 1e-300))[at]  # fmt: skip
        a, b, turn = a[k], b[k], turn[k]
        k = _last(a, -turn, -b)
        piece = _components(np.column_stack([a[k], b[k]]), m)[piece]


def _mended(table: EdgeTable, group: np.ndarray, loose: np.ndarray, whole: np.ndarray
            ) -> np.ndarray:  # fmt: skip
    """``group`` (per triangle) with the scraps (module notes) given back to the large groups they
    lie on; ``loose``: per triangle, it is on no face yet; ``whole``: per edge, it is no broken
    chord."""
    while True:
        n = int(group.max()) + 1
        size = np.bincount(group, minlength=n)
        scrap = np.zeros(n, bool)
        scrap[group[loose]] = True
        scrap &= size <= SCRAP
        p = group[table.tri]
        on = p[:, 0] != p[:, 1]
        a, b = np.r_[p[on, 0], p[on, 1]], np.r_[p[on, 1], p[on, 0]]
        length = np.tile(table.length[on], 2)
        border = np.bincount(a, length, n)
        k = scrap[a] & (size[b] > WALL) & np.tile(whole[on], 2)
        key, at = np.unique(a[k] * n + b[k], return_inverse=True)
        a, b, hangs = key // n, key % n, np.bincount(at, length[k], len(key))
        k = hangs > HANGS * border[a]
        if not k.any():
            return group
        a, b, hangs = a[k], b[k], hangs[k]
        k = _last(a, hangs, -b)
        to = np.arange(n)
        to[a[k]] = b[k]
        group = to[group]


def _depth(table: EdgeTable, tris: np.ndarray, ends: np.ndarray, e: np.ndarray,
           free: np.ndarray) -> np.ndarray:  # fmt: skip
    """Per triangle of ``tris``: the way from its middle over the open edges (``free``, of those
    numbered ``e``; ``ends``: the triangles there, -1 outside) to the nearest other one."""
    n = len(tris)
    rim = np.full(n, np.inf)
    for s in ends.T:
        k = ~free & (s >= 0)
        height = 2.0 * table.tri_area[tris[s[k]]] / np.maximum(table.length[e[k]], 1e-300)
        np.minimum.at(rim, s[k], height / 3.0)
    at = np.flatnonzero(np.isfinite(rim))
    middle = table.vertices[table.triangles[tris]].mean(axis=1)
    a, b = ends[free].T
    w = np.linalg.norm(middle[a] - middle[b], axis=1)
    g = sp.csr_matrix((np.r_[w, w, rim[at]] + 1e-12,  # (0 would be no edge)
                       (np.r_[a, b, np.full(len(at), n)], np.r_[b, a, at])),
                      shape=(n + 1, n + 1))  # fmt: skip
    d = dijkstra(g, indices=n)[:n]
    return np.where(np.isfinite(d), d, 0.0)


def _last(key: np.ndarray, *by: np.ndarray) -> np.ndarray:
    """Per value of ``key`` the number of its entry that comes last in the order ``by``."""
    order = np.lexsort((*by[::-1], key))
    return order[np.r_[np.diff(key[order]) != 0, True]] if len(order) else order


def _basins(depth: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per triangle the summit it leads to, always on to its deepest neighbour (pairs a, b)."""
    x, y = np.r_[a, b], np.r_[b, a]
    k = _last(x, depth[y], y)
    x, y = x[k], y[k]
    k = (depth[y] > depth[x]) | ((depth[y] == depth[x]) & (y > x))
    up = np.arange(len(depth))
    up[x[k]] = y[k]
    while (up[up] != up).any():
        up = up[up]
    return np.unique(up, return_inverse=True)[1]


def _joined(part: np.ndarray, ends: np.ndarray, length: np.ndarray, free: np.ndarray,
            size: np.ndarray, wanted: Callable[..., np.ndarray]) -> np.ndarray:  # fmt: skip
    """``part`` (per triangle, ``size``: its own) with each part joined to the neighbour with which
    it has the longest open border (``length`` of the ``free`` edges between the triangles
    ``ends``), while ``wanted(sizes of the two, open border, creased border)`` allows any, for the
    first of the two."""
    while True:
        n = int(part.max()) + 1
        p = part[ends]
        on = p[:, 0] != p[:, 1]
        a, b = np.r_[p[on, 0], p[on, 1]], np.r_[p[on, 1], p[on, 0]]
        key, at = np.unique(a * n + b, return_inverse=True)
        pairs = np.column_stack([key // n, key % n])
        wide, shut = (np.bincount(at, np.tile(length[on] * k[on], 2), len(key))
                      for k in (free, ~free))  # fmt: skip
        ok = (wide > 0.0) & wanted(np.bincount(part, size, n)[pairs], wide, shut)
        if not ok.any():
            return part
        a, b = pairs[ok].T
        k = _last(a, wide[ok], -b)
        part = _components(np.column_stack([a[k], b[k]]), n)[part]


def parted(table: EdgeTable, tris: np.ndarray, cut: np.ndarray,
           pairs_of: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:  # fmt: skip
    """The part of each of the connected triangles ``tris`` (module notes); ``cut``: per edge of
    the mesh, a crease; ``pairs_of(triangles)``: their edges (``meshgraph.edges_of``)."""
    at = np.full(len(table.triangles), -1)
    at[tris] = np.arange(len(tris))
    e = np.unique(pairs_of(tris))
    ends = at[table.tri[e]]
    inner = (ends >= 0).all(axis=1)
    free = inner & ~cut[e]
    part = _basins(_depth(table, tris, ends, e, free), *ends[free].T)
    ends, length, free = ends[inner], table.length[e[inner]], free[inner]
    for share, neck in NARROW:
        part = _joined(part, ends, length, free, table.tri_area[tris],
                       lambda area, wide, shut, share=share, neck=neck: (wide > share * (
                           wide + shut)) & (wide > neck * np.sqrt(area.min(axis=1))))  # fmt: skip
    return _joined(part, ends, length, free, np.ones(len(tris)), lambda n, _w, _s: n[:, 0] < PART)


def smooth_groups(table: EdgeTable, cut: np.ndarray, loose: np.ndarray, cap_mm: float | None,
                  pairs_of: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:  # fmt: skip
    """The number per triangle of its smooth group (module notes): the triangles that are ``loose``
    (on no face yet), connected over the edges that are not ``cut``; every other one is alone.
    ``cap_mm``: the mesh's chord error (``None``: unknown, the creases stay as they are)."""
    m = len(table.triangles)
    free = ~cut & loose[table.tri].all(axis=1)
    group = _components(table.tri[free], m)
    large = np.bincount(group, minlength=m) > WALL
    if cap_mm is None or not large.any():
        return group
    a, b = table.tri.T
    shut = ~free | broken(table, free & large[group[a]], cap_mm)
    whole = implied_sag(table) <= BROKEN * cap_mm
    pieces = _components(table.tri[~shut], m)
    group = _mended(table, pieces, loose, whole)
    # the edges by which a scrap hangs on its group are open now, a crease inside a group is none
    shut &= ~(whole & (pieces[a] != pieces[b]) & (group[a] == group[b]))
    for g in np.flatnonzero(np.bincount(group) > WALL):
        tris = np.flatnonzero(group == g)
        group[tris] = group.max() + 1 + parted(table, tris, shut, pairs_of)
    return np.unique(group, return_inverse=True)[1]


__all__ = ["WALL", "broken", "implied_sag", "parted", "smooth_groups"]

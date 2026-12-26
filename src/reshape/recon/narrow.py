"""Strips whose two borders are one line (report 42).

A freeform surface holds the triangles of a large wall within the tolerance, so two faces of the
part that miss each other by less are one wall, and the step between them is left over: a strip of
the plane that cuts the wall there, 0.01 to 0.04 mm wide and up to 3 mm long, with the wall on both
of its sides. Both borders are the line where the plane cuts the wall's surface. Edges made of them
lie on each other, and the wall has no valid face, however they are made (the slots along the
trailing edge of a turbine blade). So has the last bit of a wall between two others that ends where
the tolerance ends it.

``without_width`` gives a strip to a surface beside it that holds it like its own triangles: a step
to the one that all of its corners are on and that it stands across, and a strip narrower than the
sewing tolerance, within which two edges are one, to any. All borders together get shorter by it. A
narrow face between two others stays.

The two borders are one line where the same surface is on both sides of the strip, or where the
strip as a whole is that narrow. The end of a face that runs to a point between two others has
neither, though every triangle of a fan there is a sliver: on the blade 32 such ends went to a wall
that was 0.01 to 0.05 mm off them, while their own planes and cylinders held them to 1e-5 mm. The
common edge then made a hook of that size, and NX called the faces beside it self-intersecting
(report 44). So they stay, unless their own surface holds them no better.

What is left over in single triangles is no face either: slivers of 1e-7 mm^2 inside a wall, and the
pieces that are cut off a region when its neighbours have taken what was between. All their corners
are the wall's, whose surface holds them; a face made of one has edges that lie on each other or
cross, and the kernel finds no triangles for it. ``without_crumbs`` gives them to that wall. A
region of its own that is as small stays, and so does one with a corner between other faces."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import fits as F
from .meshgraph import members

BACK = 1.5  # the border of a strip is so much longer than its root: it goes on and comes back
ACROSS = 0.866  # the cosine between a step and the wall it is in (one along it is a face beside it)
BOTH = 0.7  # of the way round a strip is beside the wall that is on both of its sides
STEP_MM = 1e-3  # for the normal of an analytic surface by differences of its distance


def _feet(kind: str, g: dict, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points of a surface closest to ``P``, and how far they are."""
    if kind == "bspline":
        Y = g["surface"].evaluate(*g["surface"].closest(P)[0].T)
        return Y, np.linalg.norm(P - Y, axis=1)
    n = np.stack([F.residuals(kind, g, P + h) - F.residuals(kind, g, P - h)
                  for h in STEP_MM * np.eye(3)], axis=1) / (2.0 * STEP_MM)  # fmt: skip
    d = F.residuals(kind, g, P)
    return P - d[:, None] * n, np.abs(d)


def _beside(T: np.ndarray, labels: np.ndarray, edge: np.ndarray, thin: np.ndarray,
            slim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """``(triangle, region)``: each of the triangles ``thin`` with every other region that is at
    all of its corners, or at one of them where the triangle is ``slim``."""
    n = int(labels.max()) + 1
    at = np.flatnonzero(edge[T].any(axis=1))
    known = np.unique(T[at].ravel() * n + np.repeat(labels[at], 3))  # (corner, region)
    v = T[thin].ravel() * n
    first, last = np.searchsorted(known, v), np.searchsorted(known, v + n)
    k = np.repeat(np.arange(len(v)), last - first)
    q = known[first[k] + np.arange(len(k)) - np.repeat(np.cumsum(last - first) - (last - first),
                                                       last - first)] % n  # fmt: skip
    pairs, corners = np.unique(thin[k // 3] * n + q, return_counts=True)
    t, q = np.divmod(pairs, n)
    ok = (q != labels[t]) & ((corners == 3) | slim[t])
    return t[ok], q[ok]


def _narrow(V: np.ndarray, T: np.ndarray, t: np.ndarray, q: np.ndarray, fits: dict, tau: float,
            cap: float | None, most: np.ndarray) -> np.ndarray:  # fmt: skip
    """Per pair of ``_beside``: the direction of the triangle on the surface of the region, and how
    far it is off; ``nan`` where that does not hold it, or has more of it than the area ``most``
    (per triangle of the mesh)."""
    out = np.full((len(t), 4), np.nan)
    for r, at in members(q).items():
        if r not in fits:
            continue
        tris = t[at]
        v, back = np.unique(T[tris], return_inverse=True)
        Y, off = _feet(*fits[r], V[v])
        Y, off = Y[back.reshape(-1, 3)], off[back.reshape(-1, 3)].max(axis=1)
        side = np.roll(Y, -1, axis=1) - Y
        size = np.linalg.norm(side, axis=2)
        k, long = size.argmax(axis=1), np.maximum(size.max(axis=1), 1e-300)
        area = 0.5 * np.linalg.norm(np.cross(side[:, 0], side[:, 1]), axis=1)
        ok = (off <= tau) & (area <= most[tris])
        if ok.any():
            ok[ok] = F.facet_ok(*fits[r], V, T[tris[ok]], tau, cap=cap)
        way = side[np.arange(len(tris)), k] / long[:, None]
        out[at[ok]] = np.c_[way, off][ok]
    return out


def _off_own(V: np.ndarray, T: np.ndarray, labels: np.ndarray, t: np.ndarray, fits: dict
             ) -> np.ndarray:  # fmt: skip
    """Per triangle of ``t``: how far its corners are off the surface of its region."""
    out = np.full(len(t), np.inf)
    for r, at in members(labels[t]).items():
        if r in fits:
            d = np.abs(F.residuals(*fits[r], V[T[t[at]]].reshape(-1, 3)))
            out[at] = d.reshape(-1, 3).max(axis=1)
    return out


Told = tuple[np.ndarray, np.ndarray]  # pairs of ``_beside`` as numbers, what ``_narrow`` said


def _strips(
    table: Any,
    labels: np.ndarray,
    fits: dict,
    tau: float,
    cap: float | None,
    wide: float,
    told: Told,
) -> tuple[list[tuple[float, int, np.ndarray, np.ndarray]], Told]:
    """``(how far off, region beside it, its triangles, those around it)`` of every strip without a
    width, the closest to its new surface first. ``told``: that of the earlier calls."""
    V, T, pairs = table.vertices, table.triangles, table.tri
    across = labels[pairs[:, 0]] != labels[pairs[:, 1]]
    edge = np.zeros(len(V), bool)
    edge[table.edges[across]] = True
    thin = np.flatnonzero(edge[T].all(axis=1))  # (a strip has no vertex inside)
    size = np.linalg.norm(V[T] - V[np.roll(T, -1, axis=1)], axis=2).max(axis=1)
    slim = 2.0 * table.tri_area <= wide * size
    t, q = _beside(T, labels, edge, thin, slim)
    most = np.where(slim, np.inf, ACROSS * table.tri_area)
    key = np.sort(q * len(T) + t)
    q, t = np.divmod(key, len(T))
    new = np.isin(key, told[0], invert=True)
    pairs_of, said = np.r_[told[0], key[new]], _narrow(V, T, t[new], q[new], fits, tau, cap, most)
    said, order = np.r_[told[1], said], np.argsort(pairs_of)
    told = pairs_of[order], said[order]
    said = told[1][np.searchsorted(told[0], key)]
    ok = np.isfinite(said[:, 3])
    t, q, key, way, off = t[ok], q[ok], key[ok], said[ok, :3], said[ok, 3]
    # each of them with the triangles across its sides
    mine = np.zeros(len(T), bool)
    mine[t] = True
    e = np.flatnonzero(mine[pairs].any(axis=1))
    a, b = np.r_[pairs[e, 0], pairs[e, 1]], np.r_[pairs[e, 1], pairs[e, 0]]
    e = np.r_[e, e]
    of = np.argsort(a, kind="stable")
    a, b, e = a[of], b[of], e[of]
    first, last = np.searchsorted(a, t), np.searchsorted(a, t, side="right")
    c = np.repeat(np.arange(len(t)), last - first)
    s = first[c] + np.arange(len(c)) - np.repeat(np.cumsum(last - first) - (last - first),
                                                 last - first)  # fmt: skip
    b, e = b[s], e[s]
    side = V[table.edges[e, 1]] - V[table.edges[e, 0]]
    long, size = np.linalg.norm(side, axis=1), np.abs((side * way[c]).sum(axis=1))
    same = labels[b] == labels[t[c]]
    to = np.minimum(np.searchsorted(key, q[c] * len(T) + b), max(len(key) - 1, 0))
    inner = same & (key[to] == q[c] * len(T) + b) if len(key) else same
    g = coo_matrix((np.ones(int(inner.sum())), (c[inner], to[inner])), shape=(len(t), len(t)))
    k, part = connected_components(g, directed=False)
    at = part[c]
    end = same & ~inner  # (its sides towards the rest of its region)
    root, border = np.bincount(at, size * end, k), np.bincount(at, size * ~same, k)
    good = (border >= BACK * root) & (border - root > 2.0 * wide)
    good &= np.bincount(at, long * (labels[b] == q[c]), k) > np.bincount(at, long * end, k)
    far, own, round_ = np.zeros(k), np.zeros(k), border + root  # (once along it and once back)
    np.maximum.at(far, part, off)
    np.maximum.at(own, part, _off_own(V, T, labels, t, fits))
    one_line = np.bincount(at, size * (labels[b] == q[c]), k) >= BOTH * round_
    one_line |= (far <= wide) & (2.0 * np.bincount(part, table.tri_area[t], k) <= wide * round_)
    good &= one_line | (far <= own)
    beside = members(at)
    out = [(float(off[rows].max()), int(q[rows[0]]), t[rows], b[beside[p]])
           for p, rows in members(part).items() if good[p]]  # fmt: skip
    return sorted(out, key=lambda x: (x[0], x[1], int(x[2][0]))), told


def without_width(table: Any, labels: np.ndarray, fits: dict[int, tuple[str, dict]], tau_mm: float,
                  cap_mm: float | None, sew_mm: float) -> tuple[np.ndarray, int]:  # fmt: skip
    """``labels`` with the strips of the module notes given to the regions beside them, and how
    many. ``table``: the mesh's ``EdgeTable``; ``cap_mm``: the chord error of its facets;
    ``sew_mm``: the sewing tolerance."""
    labels, n, told = labels.copy(), 0, (np.zeros(0, np.int64), np.zeros((0, 4)))
    while True:  # (the borders get shorter every time: this ends)
        before, old = n, labels.copy()
        found, told = _strips(table, old, fits, tau_mm, cap_mm, sew_mm, told)
        for _off, q, tris, near in found:
            # (not beside one that has just changed: that one's border is another now)
            if (labels[tris] == old[tris]).all() and (labels[near] == old[near]).all():
                labels[tris] = q
                n += 1
        if n == before:
            return labels, n


def _crumbs(table: Any, labels: np.ndarray, fits: dict, tau: float, cap: float | None,
            wide: float, cut_off: int) -> list[tuple[float, int, int]]:  # fmt: skip
    """``(how far off, crumb, the region beside it that holds it)``, the closest first."""
    V, T, pairs = table.vertices, table.triangles, table.tri
    n = int(labels.max()) + 1
    a, b = labels[pairs].T
    a, b, edges = a[a != b], b[a != b], table.edges[a != b]
    edge = np.zeros(len(V), bool)
    edge[edges] = True
    size = np.bincount(labels, minlength=n)
    bare = np.bincount(labels, edge[T].all(axis=1), n) == size  # no corner of its own
    tris = np.flatnonzero(bare[labels])
    few = [tris[at] for r, at in members(labels[tris]).items()
           if (r >= cut_off or 2.0 * table.tri_area[tris[at]].sum() <= wide * np.linalg.norm(
               np.ptp(V[T[tris[at]]].reshape(-1, 3), axis=0)))
           and not (r in fits and "split" in fits[r][1])]  # fmt: skip
    if not few:
        return []
    t, q = _beside(T, labels, edge, np.concatenate(few), np.zeros(len(T), bool))
    ok = np.isin(labels[t] * n + q, np.r_[a * n + b, b * n + a])  # (across an edge)
    ok &= np.isin(q, [r for r, (_kind, g) in fits.items() if "split" not in g])
    t, q = t[ok], q[ok]
    off = _narrow(V, T, t, q, fits, tau, cap, np.full(len(T), np.inf))[:, 3]
    held = np.isfinite(off)
    key, at, count = np.unique(labels[t[held]] * n + q[held], return_inverse=True,
                               return_counts=True)  # fmt: skip
    far = np.zeros(len(key))
    np.maximum.at(far, at.reshape(-1), off[held])
    whole = count == size[key // n]
    return sorted(zip(far[whole].tolist(), (key[whole] // n).tolist(),
                      (key[whole] % n).tolist(), strict=True))  # fmt: skip


def without_crumbs(table: Any, labels: np.ndarray, fits: dict[int, tuple[str, dict]],
                   tau_mm: float, cap_mm: float | None, sew_mm: float, cut_off: int
                   ) -> tuple[np.ndarray, int]:  # fmt: skip
    """``labels`` with the crumbs of the module notes given to the regions beside them, and how
    many. ``cut_off``: the regions from this number on are pieces cut off others; the other
    arguments as for ``without_width``."""
    labels, count = labels.copy(), 0
    while found := _crumbs(table, labels, fits, tau_mm, cap_mm, sew_mm, cut_off):
        given, larger = set(), set()
        for _off, r, q in found:  # (one that has just changed is looked at again)
            if r not in given | larger and q not in given:
                labels[labels == r] = q
                given.add(r)
                larger.add(q)
        count += len(given)
    return labels, count


__all__ = ["without_crumbs", "without_width"]

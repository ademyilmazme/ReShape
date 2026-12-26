"""Freeform surfaces as close as the mesh can tell (report 44).

A freeform fit is done when its vertices are within half the tolerance, 0.025 mm at the default
target. Many meshes say no more than that. One of exact points whose facets are fine does: those of
a cooled turbine blade are at most 0.0034 mm off the part, and its surfaces were still up to
0.086 mm off their own facets. Nothing holds a surface between the corners of a wide facet: beside
the flat ground next to a film hole it bulged out and met the face at the hole's rim at 2 degrees
instead of 90, and crossed it behind the rim. An edge goes where two surfaces meet, and an error e
of one moves it by e / sin(angle): where two inner walls met at 2 to 9 degrees, NX could not make
one curve of it.

So where the mesh is exact and its chord error is within ``CLOSE`` of the tolerance, every freeform
surface that is farther than this from a vertex or a facet of its region is fitted again, once the
regions are final. It starts from the surface there is: the parameters of the points are known, and
knots are added only in the spans that hold most of the excess, along the direction that helps
more. (A film hole then took 750 poles where a finer grid all over took 2300 for the same
distance.) A finer net asks for more data, and the facets have them: ``PER_SPAN`` by ``PER_SPAN``
points in every cell, a vertex where there is one and else a point of the facet there. With the
centroids and the midpoints of the edges alone, the refined surface was close to all of these and
bent over between them, at the end of a facet 0.5 mm long that seven spans crossed.

The new surface is taken when it is closer and folds no more than the one before. Where the part has
a step or a fin within the tolerance (0.05 mm at the mouths of some film holes), a surface that
follows it folds: then the closest of the steps before is taken that does not, or a stiffer surface
is tried, and if that folds as well the old one stays. Surfaces of revolution and extrusions are
left alone: they are what they are, and as close as their profile."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import workclock
from .bsurface import DEGREE, PERIODIC, FreeformSurface
from .freeform import FACET_WEIGHT, MAX_POLES, _solve
from .meshgraph import members
from .pleats import pleats
from .sections import MOST_DATA, folded_at
from .tube import _full

BSPLINE = "bspline"
CLOSE = 0.2  # of the fit tolerance: as far as a surface may be from its vertices and facets
ROUNDS = 10
SMOOTH = (1e-4, 1e-2)  # second-difference penalties: as ``sections``, and where that folds
MOST = 0.9  # of the excess: the spans that hold it are split in one round
HELPS = 0.8  # of the excess of the best net so far: a round that leaves more did not help
PER_SPAN = 3  # data points along u and along v in a knot span
FINEST = 40  # a facet is divided into at most this many parts along an edge
MIN_SPAN_MM = 0.02  # no span is made narrower

Net = tuple[np.ndarray, np.ndarray]  # inner knots along u and v


def _inner(knots: np.ndarray) -> np.ndarray:
    k = np.unique(knots)
    return k[(k > 0.0) & (k < 1.0)]


def _sizes(net: Net, closure: str) -> tuple[int, int]:
    """The poles along u (that differ) and v."""
    return len(net[0]) + 1 + (0 if closure == PERIODIC else DEGREE), len(net[1]) + 1 + DEGREE


def _place(inner: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Where ``x`` is among the spans: 2.5 is the middle of the third one."""
    return np.interp(x, np.r_[0.0, inner, 1.0], np.arange(len(inner) + 2.0))


def _cells(net: Net, uv: np.ndarray) -> np.ndarray:
    """In which part of which cell of the net the points are: ``PER_SPAN`` by ``PER_SPAN`` parts."""
    n = [PER_SPAN * (len(k) + 1) for k in net]
    a, b = (np.clip((PER_SPAN * _place(k, uv[:, i])).astype(np.int64), 0, n[i] - 1)
            for i, k in enumerate(net))  # fmt: skip
    return a * n[1] + b


def _split(inner: np.ndarray, x: np.ndarray, over: np.ndarray, size_mm: float, room: int
           ) -> np.ndarray:  # fmt: skip
    """``inner`` with a knot in the middle of the spans that hold ``MOST`` of the excess ``over`` at
    ``x`` (squared: the worst places first), at most ``room`` of them."""
    edges = np.r_[0.0, inner, 1.0]
    k = np.clip(_place(inner, x).astype(np.int64), 0, len(edges) - 2)
    held = np.bincount(k, over * over, len(edges) - 1)
    held[np.diff(edges) * size_mm <= 2.0 * MIN_SPAN_MM] = 0.0
    order = np.argsort(-held, kind="stable")
    n = int(np.searchsorted(np.cumsum(held[order]), MOST * held.sum())) + 1
    k = order[: max(0, min(n, room))]
    k = k[held[k] > 0.0]
    return np.sort(np.r_[inner, 0.5 * (edges[k] + edges[k + 1])])


@dataclass(frozen=True, slots=True)
class _Points:
    """Points of a region, their parameters, how far they are off and the facet each is on (-1: a
    vertex)."""

    X: np.ndarray
    uv: np.ndarray
    off: np.ndarray
    facet: np.ndarray


class _Region:
    """The vertices ``P`` and facets ``tri`` of a region as the data of its surface."""

    def __init__(self, surface: FreeformSurface, P: np.ndarray, tri: np.ndarray, aim: float,
                 smooth: float) -> None:  # fmt: skip
        self.P, self.tri, self.aim, self.smooth = P, tri, aim, smooth
        self.closure, self.method = surface.closure, surface.method
        steps = (np.linalg.norm(np.diff(surface.poles, axis=k), axis=2) for k in (0, 1))
        self.ext = np.array([length.sum(axis=k).max() for k, length in enumerate(steps)])

    def between(self, net: Net, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points of the facets in the parts of the net's cells that have no vertex, one in each:
        ``(points, parameters, facets)``; ``uv``: the parameters of the vertices."""
        at = uv[self.tri]
        place = np.stack([_place(k, at[:, :, i]) for i, k in enumerate(net)], 2)
        spread = np.ptp(place, axis=1)
        if self.closure:  # a facet across the seam: its corners on one side of it
            at[:, :, 0] -= np.round(at[:, :, 0] - at[:, :1, 0])
            spread[:, 0] = np.minimum(spread[:, 0], len(net[0]) + 1.0 - spread[:, 0])
        parts = np.minimum(np.ceil(PER_SPAN * spread.max(axis=1)), FINEST).astype(np.int64)
        taken = np.unique(_cells(net, uv))
        found = [(np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, np.int64))]
        for n in np.unique(parts[parts > 1]).tolist():
            f = np.flatnonzero(parts == n)
            i, j = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n)))
            w = np.stack([i, j, n - i - j], 1)[(i + j <= n) & (i + j > 0)] / n  # (no corners)
            p = np.einsum("mk,fki->fmi", w, at[f]).reshape(-1, 2)
            if self.closure:
                p[:, 0] = np.mod(p[:, 0], 1.0)
            cell, first = np.unique(_cells(net, p), return_index=True)
            first = first[~np.isin(cell, taken)]
            taken = np.union1d(taken, cell)
            q, m = f[first // len(w)], w[first % len(w)]
            found.append((np.einsum("pk,pki->pi", m, self.P[self.tri[q]]), p[first], q))
        X, at, facet = (np.concatenate([x[k] for x in found]) for k in range(3))
        return X, at, facet

    def seen(self, surface: FreeformSurface, uv: np.ndarray, net: Net) -> _Points:
        """All vertices (looked for from the parameters ``uv``) and the facet points of ``net``.
        What is off by more than the aim there is looked for elsewhere as well."""
        X, at, facet = self.between(net, uv)
        X, at = np.r_[self.P, X], np.r_[uv, at]
        at, d = surface.newton(X, at)
        far = np.flatnonzero(np.abs(d) > self.aim)
        if len(far):
            other, e = surface.closest(X[far], accept=self.aim)
            nearer = np.abs(e) < np.abs(d[far])
            at[far[nearer]], d[far[nearer]] = other[nearer], e[nearer]
        return _Points(X, at, np.abs(d), np.r_[np.full(len(self.P), -1), facet])

    def excess(self, seen: _Points) -> float:
        """The summed excess of the vertices, and of the facets each at its worst point."""
        over, on = np.maximum(seen.off - self.aim, 0.0), seen.facet >= 0
        worst = np.zeros(len(self.tri))
        np.maximum.at(worst, seen.facet[on], over[on])
        return float(over[~on].sum() + worst.sum())

    def told(self, net: Net, seen: _Points) -> np.ndarray:
        """The points a surface on ``net`` is fitted to: all of a small region; of a large one the
        facet points, the vertices that are off, and one vertex in every part of a cell."""
        n = len(self.P)
        if n <= MOST_DATA:
            return np.arange(len(seen.X))
        one = np.unique(_cells(net, seen.uv[:n]), return_index=True)[1]
        off = np.flatnonzero(seen.off[:n] > self.aim)
        return np.r_[np.union1d(one, off), np.arange(n, len(seen.X))]

    def fit(self, net: Net, seen: _Points, corrections: int):
        """The surface on ``net``, and the excess of the points it was fitted to; or ``None``."""
        some = self.told(net, seen)
        X, uv, facet = seen.X[some], seen.uv[some], seen.facet[some]
        weight = np.where(facet < 0, 1.0, FACET_WEIGHT**2)
        workclock.spend(0.25 * workclock.FREEFORM_UNITS * (1 + corrections))
        for _ in range(1 + corrections):
            surf = _solve(uv, X, _full(net[0], self.closure), _full(net[1], ""), self.ext,
                          self.smooth, None, self.closure, weight)  # fmt: skip
            if surf is None:
                return None
            uv, d = surf.newton(X, uv)
        surf = replace(surf, seed_uv=uv, method=self.method, cache={})
        return surf, self.excess(_Points(X, uv, np.abs(d), facet))

    def finer(self, net: Net, seen: _Points) -> list[Net]:
        """``net`` with more knots where the points are off: along u, along v and both (last)."""
        k = np.flatnonzero(seen.off > self.aim)
        over, (nu, nv) = seen.off[k] - self.aim, _sizes(net, self.closure)
        u = _split(net[0], seen.uv[k, 0], over, self.ext[0], MAX_POLES // nv - nu)
        v = _split(net[1], seen.uv[k, 1], over, self.ext[1], MAX_POLES // nu - nv)
        more = [(u, net[1])] if len(u) > len(net[0]) else []
        more += [(net[0], v)] if len(v) > len(net[1]) else []
        if len(more) == 2 and np.prod(_sizes((u, v), self.closure)) <= MAX_POLES:
            more.append((u, v))
        return more


def refined(surface: FreeformSurface, P: np.ndarray, tri: np.ndarray, aim: float,
            smooth: float = SMOOTH[0]):  # fmt: skip
    """``(largest distance of surface, [(largest distance, a surface), ...])``: surfaces with more
    and more knots, each closer than the one before to the vertices ``P`` and the facets ``tri``
    where they are farther than ``aim`` from it."""
    region, n = _Region(surface, P, tri, aim, smooth), len(P)
    net, nets = (_inner(surface.uknots), _inner(surface.vknots)), []
    seen = region.seen(surface, surface.closest(P, accept=aim)[0], net)
    before, best, steps = float(seen.off.max()), region.excess(seen), []
    last, least, stale = surface, np.inf, 0
    for _ in range(ROUNDS if best > 0.0 else 0):
        if nets:  # (first the same net, with the facets as data)
            seen = region.seen(last, seen.uv[:n], nets[-1])  # the data of the finest one
        if len(nets) > 1:  # one fit each tells which is worth its poles
            tried = [(got[1] * np.sqrt(np.prod(_sizes(one, region.closure))), k)
                     for k, one in enumerate(nets)
                     if (got := region.fit(one, seen, 0)) is not None]  # fmt: skip
            if not tried:
                break
            nets = [nets[min(tried)[1]]]
        net = nets[0] if nets else net
        got = region.fit(net, seen, 2)
        if got is None:
            break
        last = got[0]
        seen = region.seen(last, seen.uv[:n], net)
        over = region.excess(seen)
        if over < best:
            best = over
            steps.append((float(seen.off.max()), last))
        stale = 0 if over < HELPS * least else stale + 1
        least = min(least, over)
        if over == 0.0 or stale > 1 or not (nets := region.finer(net, seen)):
            break
    return before, steps


def _turned(surface: FreeformSurface, t: np.ndarray, wide_mm: float) -> float:
    """The area of the triangles ``t`` that look the other way than the surface below them; one
    not as high as ``wide_mm`` has no direction to speak of."""
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    twice = np.linalg.norm(n, axis=1)
    k = np.flatnonzero(twice > wide_mm * np.linalg.norm(t[:, [1, 2, 0]] - t, axis=2).max(axis=1))
    at = surface.closest(t[k].mean(axis=1), accept=wide_mm)[0]
    _x, su, sv = surface.derivatives(at[:, 0], at[:, 1], 1)
    side = np.einsum("ij,ij->i", np.cross(su, sv), n[k])
    return 0.5 * float(min(twice[k][side < 0.0].sum(), twice[k][side > 0.0].sum()))


def _folds(surface: FreeformSurface, P: np.ndarray, aim: float) -> int:
    v = surface.closest(P, accept=aim)[0][:, 1]
    v0, v1 = float(v.min()), float(v.max())
    return len(folded_at(surface, v0, v1)) + len(pleats(surface, v0, v1)[0])


def _better(surf: FreeformSurface, P: np.ndarray, tri: np.ndarray, aim: float, tau: float):
    """``(the closest surface found that folds no more than surf or None, what was done)``."""
    note = {"poles_before": surf.poles[..., 0].size, "folded": 0}
    looks = (_folds, P, aim), (_turned, P[tri], 2.0 * aim)
    for smooth in SMOOTH:
        was, steps = refined(surf, P, tri, aim, smooth)
        note["before_mm"] = was
        for now, new in reversed(steps):  # (surf is only asked when there is anything to compare)
            if now <= max(was, tau) and all(
                not (n := count(new, X, by)) or n <= count(surf, X, by) for count, X, by in looks
            ):
                return new, note | {"now_mm": now, "poles": new.poles[..., 0].size}
            note["folded"] += 1
        if not steps:
            break
    return None, note


def closer(V: np.ndarray, T: np.ndarray, labels: np.ndarray, fits: dict[int, tuple[str, dict]], *,
           tau_mm: float, cap_mm: float | None) -> tuple[dict, list[dict[str, Any]]]:  # fmt: skip
    """``fits`` with closer freeform surfaces where the mesh can tell (module notes), and what was
    done: per region the largest distance before and now. ``cap_mm``: the chord error of the
    facets; the vertices are exact."""
    out, done, aim = dict(fits), [], CLOSE * tau_mm
    if cap_mm is None or cap_mm > aim:
        return out, done
    tris_of = members(labels, fits)
    for r, (kind, g) in sorted(fits.items()):
        surf = g.get("surface")
        if kind != BSPLINE or surf.swept or "split" in g:
            continue
        vi, tri = np.unique(T[tris_of[r]], return_inverse=True)
        new, note = _better(surf, V[vi], tri.reshape(-1, 3), aim, tau_mm)
        if new is not None:
            out[r] = kind, {**g, "surface": new}
        if new is not None or note["folded"]:
            done.append({"region": r, **note})
    return out, done


__all__ = ["CLOSE", "closer", "refined"]

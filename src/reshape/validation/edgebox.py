"""S4: boxes around shared edges in which two faces are known to meet at the edge only (report 39).

The subdivision of two faces (``hullsep``) takes about ``L / r`` cells along a shared edge of length
``L`` at every distance ``r`` from it, down to the band the edge's tolerance leaves undefined. All
of it is known at once for a run of the edge along which the two faces open like a wedge.

**Statement.** Let ``C`` be the curve of the edge, ``c`` its trimming curve on the face ``F`` with
the surface ``S``. In the parameter plane take a line through each end of a run of ``c``, along the
directions ``d0`` and ``d1`` that lead into the face, and a line across the two. A point ``q`` of
the face between these lines lies, by continuity, on a line through some point ``c(t)`` of the run
whose direction ``d`` is between ``d0`` and ``d1``, on the face's side of the curve. So

    S(q) = S(c(t)) + p,    p = the integral of dS d on the way from ``c(t)`` to ``q``,

and ``p`` lies in the convex cone of ``dS d0`` and ``dS d1`` over a rectangle that holds all these
ways (``netcone``). On ``G`` the same: ``S'(q') = S'(c'(t')) + p'``. ``S(c(t))`` is within the
edge's tolerance ``tol`` of ``C(t)``, and ``C(t) - C(t')`` lies in the cone of the edge's tangents
along the run, or in its opposite. If a unit vector ``n`` has ``n . p >= m |p|`` and ``n . p' <= -m
|p'|`` for both cones and ``n . C' >= 0`` along the run, and another one the same with ``n . C' <=
0``, then

    |S(q) - S'(q')| >= m (|p| + |p'|) - 2 tol.

The two faces cross nowhere in their boxes by more than the edge's tolerances leave open, and points
of the two that are ``g`` or less apart are no farther than ``(g + 2 tol) / m + tol`` from the edge.

**The side away from the face.** There the box goes on as far as no other trimming curve comes, so
that a cell across the edge can lie in it; the face has no points there. Points that the outline's
own distance from the trimming curves (``outline.TRIM_SAG_MM``) leaves on the wrong side are
nearer to the edge than the narrowest band.

A run for which no height of the box works is cut in two, and so is one whose box is low against its
length, if its halves have higher ones."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..kernel.bezier import FacePatches
from .edgerun import ASIDE_MM, INTERVALS, Edges, Joint, Runs, Shape, Shared
from .sharedband import ON_LINE_MM, TIGHT_MM, TOUCH_MM, Boxes, tight_band

OVERLAP = 0.25  # a run goes on by so much of its length at either end
HEIGHTS = 11  # tried for a run, each half the one before, from twice its length on
FIRST = 3  # ... beginning with this one
LOW = 0.25  # a box this low against its length is cut, if its halves have ...
HIGHER = 1.5  # ... boxes so much higher
AHEAD = 0.2  # cosine between the edge's tangent and the chord of a run, at least
WIDER = 2.0  # bands around the edge that a contact in a box may lie in
ROUNDING = 1e-9  # of the products of unit vectors
RUNS = 1024  # at once


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ni,ni->n", a, b)


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0.0, n, np.nan)


class _Way:
    """The chords of some runs, and the cones of the edges' tangents along them."""

    def __init__(self, ed: Edges, runs: Runs) -> None:
        chord = ed.X[runs.of, runs.i1] - ed.X[runs.of, runs.i0]
        self.size, self.T = np.linalg.norm(chord, axis=1), _unit(chord)
        self.legs, self.run = ed.legs_of(runs)
        self.along = _dot(self.legs, self.T[self.run])
        ahead = np.full(len(chord), np.inf)
        np.minimum.at(ahead, self.run, self.along)
        self.ok = (ahead >= AHEAD) & np.isfinite(ahead)

    def across(self, runs: np.ndarray, F: np.ndarray, G: np.ndarray):
        """For ``runs`` with the mean directions ``F`` and ``G`` of their faces: the unit vector
        ``n`` from ``G`` to ``F`` across the chord, and the least ``k`` for which ``n + k T`` and
        ``n - k T`` have the edge's tangents on one side each."""
        T = self.T[runs]
        n = _unit(_unit(F - _dot(F, T)[:, None] * T) - _unit(G - _dot(G, T)[:, None] * T))
        at = np.full(len(self.T), -1)
        at[runs] = np.arange(len(runs))
        q = at[self.run]
        on = q >= 0
        k = np.zeros(len(runs))
        np.maximum.at(k, q[on], np.abs(_dot(self.legs[on], n[q[on]])) / self.along[on])
        return n, k


class _Search:
    """The highest boxes that show something, per run of a shared edge."""

    def __init__(self, ed: Edges, cm: float) -> None:
        self.ed, self.cm = ed, cm

    def need(self, runs: Runs) -> np.ndarray:
        """The least ``m`` that is of use: contacts are within ``WIDER`` bands of the edge, and what
        is less than the clear margin apart is where the faces need only not touch."""
        ed, (of, i0, i1) = self.ed, runs
        k = np.arange(INTERVALS + 1)
        on = (k >= i0[:, None]) & (k <= i1[:, None])
        band = tight_band(ed.tol[of], np.where(on, ed.wedge[of], np.inf).min(1))
        tol = ed.tol[of] + ON_LINE_MM
        far = np.maximum(ed.reach[of] - self.cm - tol, 1e-300)
        return np.maximum((TOUCH_MM + 2.0 * tol) / (WIDER * band - tol),
                          (self.cm + 2.0 * tol) / far)  # fmt: skip

    def best(self, runs: Runs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per run the height of its box (0: none), ``m`` there, and whether its lines had to stay
        upright at the ends of the edge."""
        n = len(runs.of)
        h, m, upright = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        for s in range(0, n, RUNS):
            part = np.arange(s, min(s + RUNS, n))
            for straight in (False, True):
                some = Runs(*(x[part] for x in runs))
                h[part], m[part], leans = self._heights(some, np.full(len(part), straight))
                upright[part] = straight
                part = part[leans & (h[part] == 0.0)]
                if not len(part):
                    break
        return h, m, upright

    def _heights(self, runs: Runs, upright: np.ndarray):
        """The highest of the ``HEIGHTS`` that gives ``need``, by bisection."""
        shape, way = Shape(self.ed, runs, upright), _Way(self.ed, runs)
        h, m, need = np.zeros(len(runs.of)), np.zeros(len(runs.of)), self.need(runs)
        todo = np.flatnonzero(shape.ok.reshape(-1, 2).all(1) & way.ok)
        todo = todo[self._limit(way, runs, todo) >= need[todo]]
        bad, good = np.full(len(todo), -1), np.full(len(todo), HEIGHTS)
        k = np.full(len(todo), FIRST)
        while len(todo):
            high = 2.0 * way.size[todo] * 0.5**k
            got = self._opening(shape, way, todo, high)
            ok = got >= need[todo]
            h[todo[ok]], m[todo[ok]] = high[ok], got[ok]
            bad, good = np.where(ok, bad, k), np.where(ok, k, good)
            on = good - bad > 1
            todo, bad, good = todo[on], bad[on], good[on]
            k = (bad + good) // 2
        return h, m, shape.leans

    def _limit(self, way: _Way, runs: Runs, some: np.ndarray) -> np.ndarray:
        """``m`` of the faces' directions at the places of ``some`` of the runs alone: about the
        most that a box of any height can have."""
        of, i0, i1 = (x[some] for x in runs)
        k = np.arange(INTERVALS + 1)
        on = ((k >= i0[:, None]) & (k <= i1[:, None]))[..., None]
        F, G = (np.where(on, np.nan_to_num(self.ed.into[of, s]), 0.0) for s in (0, 1))
        n, lean = way.across(some, F.sum(1), G.sum(1))
        up = [sign * np.einsum("nkj,nj->nk", x, n)
              - lean[:, None] * np.abs(np.einsum("nkj,nj->nk", x, way.T[some]))
              for x, sign in ((F, 1.0), (G, -1.0))]  # fmt: skip
        least = np.where(on[..., 0], np.minimum(*up), np.inf).min(1) / np.sqrt(1.0 + lean**2)
        return np.nan_to_num(least, nan=-np.inf)

    def _opening(self, shape: Shape, way: _Way, runs: np.ndarray, h: np.ndarray) -> np.ndarray:
        """``m`` of boxes ``h`` high along ``runs`` (minus infinity: their lines cross)."""
        ed, rs, h = self.ed, (2 * runs[:, None] + [0, 1]).ravel(), np.repeat(h, 2)
        above = np.repeat(shape.top(rs, h)[1].reshape(-1, 2).all(1), 2)
        n, s = shape.n[rs], shape.s[rs]
        b, rect = ed.bounds[n, s], shape.around(rs, h)
        rect = np.clip(rect, b[:, [0, 0, 2, 2]], b[:, [1, 1, 3, 3]])
        axis, found = np.zeros((len(rs), 3)), []
        for g, nets in enumerate(ed.pools):
            sel = np.flatnonzero((ed.pool[n, s, 0] == g) & above)
            for V, none, r in nets.directions(ed.pool[n, s, 1][sel], rect[sel], shape.d[rs[sel]]):
                np.add.at(axis, sel[r], V.sum(1))
                found.append((V, none, sel[r]))
        way_n, lean = way.across(runs, axis[::2], axis[1::2])
        m = np.where(above[::2], np.inf, -np.inf)
        for V, none, r in found:
            q = r // 2
            up = np.einsum("nki,ni->nk", V, way_n[q]) * (1.0 - 2.0 * (r % 2))[:, None]
            up -= lean[q, None] * np.abs(np.einsum("nki,ni->nk", V, way.T[runs[q]]))
            np.minimum.at(m, q, np.where(none, np.inf, up).min(1))
        m = m / np.sqrt(1.0 + lean**2) - ROUNDING
        return np.where(np.isfinite(m), m, -np.inf)

    def divide(self, cores: Runs) -> list[tuple[Runs, tuple[np.ndarray, ...]]]:
        """``cores`` and their parts that have boxes, and what ``best`` says of each."""
        out, found = [], self.best(_grown(cores))
        while len(cores.of):
            of, a, b = cores
            chord = np.linalg.norm(self.ed.X[of, b] - self.ed.X[of, a], axis=1)
            low = (found[0] == 0.0) | (found[0] < LOW * chord)  # a closed edge has no chord
            cut = np.flatnonzero(low & (b - a > 1))
            halves = _halves(cores, cut)
            got = self.best(_grown(halves))
            whole = found[0][cut]
            better = (whole == 0.0) | (got[0].reshape(-1, 2).max(1) > HIGHER * whole)
            stay = found[0] > 0.0
            stay[cut[better]] = False
            out.append((Runs(*(x[stay] for x in cores)), tuple(x[stay] for x in found)))
            on = np.repeat(better, 2)
            cores, found = Runs(*(x[on] for x in halves)), tuple(x[on] for x in got)
        return out

    def boxes(self) -> Boxes:
        ed, out = self.ed, []
        cores = Runs(np.arange(ed.n), np.zeros(ed.n, int), np.full(ed.n, INTERVALS))
        while len(cores.of):
            low = []
            for core, (h, m, upright) in self.divide(cores):
                if not len(h):
                    continue
                runs = _grown(core)
                shape = Shape(ed, runs, upright)
                depth = shape.depth(ed, np.repeat(h, 2))
                ok = (depth >= 2.0 * ASIDE_MM).reshape(-1, 2).all(1)
                ok[ok] = (ed.aside(runs.of[ok], (runs.i0 + runs.i1)[ok] // 2) == 1.0).all(1)
                tol = ed.tol[runs.of] + ON_LINE_MM
                r = np.maximum((TOUCH_MM + 2.0 * tol) / m + tol, TIGHT_MM)
                lines = shape.lines(np.repeat(h, 2), depth).reshape(-1, 2, 4, 3)
                out.append([x[ok] for x in (runs.of, runs.i0, lines, r, h)])
                low.append(_halves(core, np.flatnonzero(~ok & (core.i1 - core.i0 > 1))))
            cores = Runs(*(np.concatenate(x) for x in zip(*low, strict=True))) if low else _none()
        if not out:
            return Boxes.none()
        of, i0, *rest = (np.concatenate(x) for x in zip(*out, strict=True))
        k = np.lexsort((i0, of))
        return Boxes(ed.pair[of[k]], ed.edge[of[k]], *(x[k] for x in rest))


def _none() -> Runs:
    return Runs(*(np.zeros(0, int) for _ in range(3)))


def _halves(cores: Runs, k: np.ndarray) -> Runs:
    of, a, b = (x[k] for x in cores)
    mid = (a + b) // 2
    return Runs(np.repeat(of, 2), np.stack([a, mid], 1).ravel(), np.stack([mid, b], 1).ravel())


def _grown(cores: Runs) -> Runs:
    """Runs that go on beyond their ``cores``, so that two cells near a cut share one of them."""
    of, a, b = cores
    more = np.maximum(np.rint(OVERLAP * (b - a)).astype(int), 1)
    return Runs(of, np.maximum(a - more, 0), np.minimum(b + more, INTERVALS))


def edge_boxes(patches: Callable[[int], FacePatches | None],
               joints: Callable[[int, tuple[int, int]], Joint | None],
               pairs: Sequence[Shared], cm: float) -> Boxes:  # fmt: skip
    """The boxes around the shared edges of ``pairs`` of faces (``patches``: of a face;
    ``joints``: of an edge and two faces). ``cm``: the clear margin."""
    ed = Edges(patches, joints, pairs)
    if not ed.n:
        return Boxes.none()
    with np.errstate(invalid="ignore", divide="ignore"):  # a run without a direction has no box
        return _Search(ed, cm).boxes()


__all__ = ["Shared", "edge_boxes"]

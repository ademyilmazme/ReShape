"""S4-C: certificates that two adjacent faces meet only where they are meant to (report 37).

Two faces share an edge or a vertex, so no bound on their distance can separate them there. The
certificates prove instead that they have no **other** common point near it. They are applied to
a pair of cells, one of each face, given as (u, v) rectangles.

**Edge.** Every point of the first cell inside the trimmed face is ``c_A(s) + r d_A`` with ``r >=
0``: its foot on the shared edge's pcurve along a fixed direction ``d_A`` (``_chart`` proves
that for the cell). By the fundamental theorem of calculus the two surface points differ by

    A - B = (s - t) T + r U - q V + e,   |e| <= eta,

``T``, ``U``, ``V`` averages of the edge's tangent and of the two faces' derivatives along ``d_A``
and ``d_B``, so points of the convex hulls that ``kernel.trimhull`` encloses them in, and ``eta``
the mismatch of the two boundaries (the edge's tolerance, once per face). If for each sign
``g`` of ``s - t`` some unit vector ``n`` has ``n . g T >= m_T``, ``n . U >= m_U`` and ``n . (-V)
>= m_V``, all positive on the whole hulls, then

    |A - B| >= |s - t| m_T + r m_U + q m_V - eta,

and the faces meet within the cells only where that is at most ``eta``: on the edge, up to a
``width`` of ``eta`` times the largest ratio of a derivative to its margin. The direction of an
edge's last cell is the face's other edge at the corner, so the chart holds up to the vertex.

**Vertex.** In a corner of less than 180 degrees every point is ``p + a d_1 + b d_2`` with ``a, b
>= 0``. The faces meet at the vertex only when no non-negative combination of the first
face's ``S d_1, S d_2`` equals one of the second's: a vector ``n`` positive on the first pair
and negative on the second.

``n`` comes from a floating-point search (the point of the hull nearest the origin, refined
with the worst vectors); what is proven is the sign of its products with every generator of
the hulls, less a bound of their rounding errors (``ROUND``). Nothing is sampled except which
side of a pcurve the face is on. A failed certificate says nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from ..kernel.trimhull import CurvePiece, Derivatives, edge_pieces, restricted, trim_pieces

ROUND = 2.0**-40  # relative bound of a generator's rounding error (some hundred operations on
# coefficients of the size of the part, far above gamma_n of the longest sum here)
CUTS = 16  # refinements of a separating vector
SUB = 32  # sub-pieces a polynomial Bezier piece of a curve is cut into (its parameter is the
SUB_CONIC = 8  # edge's), and a rational one (a third of a turn; its parameter runs unevenly)
SPREAD_DEG = 3.0  # a corner's chart direction is turned this far outside the face
CERT_CALLS = 1500  # adjacency certificates tried on one face pair
CERT_OPEN = 3000  # ... while no more patch pairs than this are open
CERT_WORK = 200  # work units of one
WIDTH_ETA = 4.0  # the part around the edge left unproven, in boundary mismatches
WIDTH_MM = 1e-5  # ... or this (the frozen rule's touch distance)
CORNER_MM = 0.05  # a face's corner this near the shared vertex is that vertex
WIDEST_DEG = 120.0  # sectors wider than this are split


def separating(groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    """A unit vector ``n`` with ``n . g > 0`` for every vector ``g`` of every group, and per
    group the smallest product (its rounding bound taken off); ``None`` if none is found."""
    sizes = [np.linalg.norm(g, axis=1) for g in groups]
    if any((s <= 0.0).any() for s in sizes):
        return None
    unit = [g / s[:, None] for g, s in zip(groups, sizes, strict=True)]
    active = [u.mean(axis=0) for u in unit]
    for _ in range(CUTS):
        G = np.array(active).T
        w = 1e3
        lam, _r = nnls(np.vstack([G, np.full(G.shape[1], w)]), np.r_[0.0, 0.0, 0.0, w])
        x = G @ lam
        size = float(np.linalg.norm(x))
        if size <= 1e-12:
            return None
        n = x / size
        worst = [int(np.argmin(u @ n)) for u in unit]
        low = [float(u[k] @ n) for u, k in zip(unit, worst, strict=True)]
        if min(low) > 0.5 * size:
            return n, np.array([float((g @ n - ROUND * s).min())
                                for g, s in zip(groups, sizes, strict=True)])  # fmt: skip
        active += [u[k] for u, k, v in zip(unit, worst, low, strict=True) if v <= 0.5 * size]
    m = np.array([float((g @ n - ROUND * s).min()) for g, s in zip(groups, sizes, strict=True)])
    return (n, m) if (m > 0.0).all() else None


def _along(over, d) -> np.ndarray:
    """Generators of ``d_u S_u + d_v S_v`` over an enclosure ``(S_u hull, S_v hull)``."""
    gu, gv = over
    if d[0] == 0.0 or d[1] == 0.0:
        return d[0] * gu if d[1] == 0.0 else d[1] * gv
    return (d[0] * gu[:, None] + d[1] * gv[None]).reshape(-1, 3)


@dataclass(frozen=True, slots=True)
class _Sub:
    """A sub-piece of a curve: its control points and an interval of the edge's parameter that
    holds it (a sub-piece wider at either end than the rational parameter tells)."""

    q: np.ndarray
    t: tuple[float, float]


def _cut(pieces: list[CurvePiece]) -> list[_Sub]:
    """The pieces cut into sub-pieces, in order."""
    out = []
    for p in pieces:
        w = p.ctrl[:, -1]
        even = float(np.ptp(w)) <= 1e-12 * float(w.max())
        n, spare = (SUB, 0) if even else (SUB_CONIC, 1)
        step = (p.t[1] - p.t[0]) / n
        for i in range(n):
            q = restricted(p.ctrl, 0, i / n, (i + 1) / n)
            out.append(_Sub(q[:, :-1] / q[:, -1:], (p.t[0] + (i - spare) * step,
                                                    p.t[0] + (i + 1 + spare) * step)))  # fmt: skip
    return out


@dataclass(slots=True)
class _Chart:
    rect: tuple  # the cell and the feet of its points
    d: np.ndarray  # chart direction in (u, v)
    feet: list[tuple[float, float]]  # intervals of the edge's parameter that hold the feet
    slack: float  # (u, v) distance by which another trim leaves the chart


class _Side:
    """One face of the pair."""

    def __init__(self, handle, k: int) -> None:
        from ..kernel.bezier import face_patches

        self.k = k
        self.deriv = Derivatives(handle, k)
        self.fp = face_patches(handle, k)
        self.trims = [(p.edge, q) for p in trim_pieces(handle, k) for q in _cut([p])]
        u0, u1, v0, v1 = self.fp.bounds
        self.span = max(u1 - u0, v1 - v0)
        self._corner: dict[tuple, np.ndarray | None] = {}
        self.box_lo = np.array([x.q.min(axis=0) for _e, x in self.trims])
        self.box_hi = np.array([x.q.max(axis=0) for _e, x in self.trims])

    def of_edge(self, e: int) -> list[_Sub]:
        return [q for f, q in self.trims if f == e]

    def corner(self, v: np.ndarray) -> np.ndarray | None:
        """The face's corner at the point ``v``: where the pcurves of two of its edges end
        together on ``v``. ``None`` when there is none, or more than one."""
        key = tuple(np.round(v, 9))
        if key not in self._corner:
            q = np.array([x.q[k] for _e, x in self.trims for k in (0, -1)])
            e = np.repeat([e for e, _x in self.trims], 2)
            found: list[np.ndarray] = []
            for n in range(len(q)):
                same = np.linalg.norm(q - q[n], axis=1) <= 1e-6 * self.span
                if (len(set(e[same].tolist())) >= 2
                        and all(np.linalg.norm(q[n] - f) > 1e-6 * self.span for f in found)
                        and np.linalg.norm(self.deriv.value(q[n]) - v) <= CORNER_MM):  # fmt: skip
                    found.append(q[n])
            self._corner[key] = found[0] if len(found) == 1 else None
        return self._corner[key]

    def inside(self, p) -> bool:
        from .trimdomain import _inside

        return bool(_inside(np.asarray(p, float).reshape(1, 2), self.fp.trim)[0])

    def others(self, e: int, rect) -> list[np.ndarray]:
        lo, hi = np.array([rect[0], rect[2]]), np.array([rect[1], rect[3]])
        hit = ((self.box_lo <= hi) & (self.box_hi >= lo)).all(axis=1)
        return [self.trims[n][1].q for n in np.flatnonzero(hit) if self.trims[n][0] != e]


def _hull_rect(rect, pts: np.ndarray) -> tuple:
    return (min(rect[0], pts[:, 0].min()), max(rect[1], pts[:, 0].max()),
            min(rect[2], pts[:, 1].min()), max(rect[3], pts[:, 1].max()))  # fmt: skip


def _corners(rect) -> np.ndarray:
    return np.array([(u, v) for u in rect[:2] for v in rect[2:]])


def _run(curve: list[_Sub], m: np.ndarray, lo: float, hi: float, rect) -> list[int] | None:
    """The sub-pieces of the pcurve beside the cell: from the nearest one on, both ways, as long
    as the pcurve is monotone along ``m``, until they span ``[lo, hi]`` or the pcurve ends
    (a closed one goes on through its start)."""
    mid = np.array([0.5 * (rect[0] + rect[1]), 0.5 * (rect[2] + rect[3])])
    n = len(curve)
    near = int(np.argmin([np.linalg.norm(x.q - mid, axis=1).min() for x in curve]))
    d = [np.diff(x.q @ m) for x in curve]
    sign = 1.0 if d[near].sum() > 0.0 else -1.0
    if (sign * d[near] <= 0.0).any():
        return None
    closed = np.linalg.norm(curve[0].q[0] - curve[-1].q[-1]) <= 1e-9 * (1.0 + np.abs(mid).max())
    run = [near]
    for step in (1, -1):
        goal = hi if step * sign > 0 else lo
        k = near
        while len(run) < n:
            w = curve[k].q @ m
            if (w.max() >= hi) if goal == hi else (w.min() <= lo):
                break
            k += step
            if not 0 <= k < n:
                if not closed:
                    break
                k %= n
            if (sign * d[k] <= 0.0).any():
                return None
            run = [*run, k] if step > 0 else [k, *run]
    return run


def _chart(side: _Side, curve: list[_Sub], e: int, rect, d) -> _Chart | None:
    """Proof that the part of ``rect`` inside the face is ``c(s) + r d``, ``r >= 0``, on the
    pcurve ``curve`` (sub-pieces in order): beside the cell the pcurve is monotone across
    ``d`` and spans the cell's shadow along ``d``, or ends where the face's other edges stay
    inside the shadow; and nothing else of the boundary enters the outer side."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    m = np.array([-d[1], d[0]])
    corners = _corners(rect)
    lo, hi = float((corners @ m).min()), float((corners @ m).max())
    run = _run(curve, m, lo, hi, rect)
    if run is None:
        return None
    z = [(curve[k].q @ m, curve[k].q @ d) for k in run]
    ends = min(float(x.min()) for x, _y in z), max(float(x.max()) for x, _y in z)
    slack = 0.0
    box = np.array([rect[0], rect[2]]), np.array([rect[1], rect[3]])
    rest = [curve[k].q for k in range(len(curve)) if k not in run]
    rest = [q for q in rest if (q.min(axis=0) <= box[1]).all() and (q.max(axis=0) >= box[0]).all()]
    for q in [*side.others(e, rect), *rest]:
        x, y = q @ m, q @ d
        slack = max(slack, ends[0] - float(x.min()), float(x.max()) - ends[1])
        near = [h for g, h in z if g.max() >= x.min() and g.min() <= x.max()]
        if near:
            slack = max(slack, float(max(h.max() for h in near) - y.min()))
    # a corner of the cell on the outer side must be outside the face; then all of it is
    for p in corners:
        x, y = float(p @ m), float(p @ d)
        near = [h for g, h in z if g.max() >= x and g.min() <= x]
        out = (near and y < min(h.min() for h in near)) or not ends[0] <= x <= ends[1]
        if out and side.inside(p):
            return None
    return _Chart(_hull_rect(rect, np.concatenate([curve[k].q for k in run])), d,
                  [curve[k].t for k in run], max(slack, 0.0))  # fmt: skip


def _sector(side: _Side, v: np.ndarray, rect):
    """The corner of the face at the point ``v`` as seen from the cell: ``(p, rectangle holding
    the cell and p, [(d1, d2)])`` with the part of the cell inside the face in the sectors
    ``p + a d1 + b d2`` (each below ``WIDEST_DEG``); ``None`` when the cell sees more of the
    boundary than the two edges that meet there."""
    span = side.span
    p = side.corner(v)
    if p is None:
        return None
    whole = _hull_rect(rect, p[None])
    seen = side.others(-1, whole)
    turn, size = [], []
    for c in seen:
        f = c - p
        r = np.linalg.norm(f, axis=1)
        far = r > 1e-6 * span
        turn += np.arctan2(f[far, 1], f[far, 0]).tolist()
        size += r[far].tolist()
    if len(turn) < 2:
        return None
    a = np.sort(np.array(turn) % (2.0 * math.pi))
    gap = np.diff(np.r_[a, a[0] + 2.0 * math.pi])
    # the rays of the two edges leave two gaps between them: the face fills one
    reach = 0.5 * min(size)
    best = None
    for k in np.argsort(-gap)[:2].tolist():
        m = a[k] + 0.5 * gap[k]
        if side.inside(p + reach * np.array([math.cos(m), math.sin(m)])):
            if best is not None:
                return None
            best = m
    if best is None:
        return None
    m = best  # the face lies from the farthest ray one way to the farthest the other
    rel = (np.array(turn) - m + math.pi) % (2.0 * math.pi) - math.pi
    lo, hi = float(rel[rel < 0].min()), float(rel[rel > 0].max())
    if hi - lo > 1.9 * math.pi:
        return None
    n = max(1, math.ceil((hi - lo) / math.radians(WIDEST_DEG)))
    t = m + np.linspace(lo - 1e-9, hi + 1e-9, n + 1)
    d = np.column_stack([np.cos(t), np.sin(t)])
    for c in _corners(rect):  # a corner of the cell out of the sector must be outside the face
        w = (math.atan2(*(c - p)[::-1]) - m + math.pi) % (2.0 * math.pi) - math.pi
        if not lo <= w <= hi and side.inside(c):
            return None
    return p, whole, list(zip(d[:-1], d[1:], strict=True))


def _largest(g: np.ndarray) -> float:
    return float(np.linalg.norm(g, axis=1).max())


class Adjacency:
    """The certificates of one face pair; ``edges`` and ``vertices`` are what they share."""

    def __init__(self, handle, i: int, j: int, edges, vertices, tol) -> None:
        self.sides = (_Side(handle, i), _Side(handle, j))
        self.edges = [(e, float(tol(e)), _cut(edge_pieces(handle, e)),
                       *(s.of_edge(e) for s in self.sides)) for e in edges]  # fmt: skip
        self.vertices = [np.asarray(v, float).reshape(3) for v in vertices]

    def certify(self, ra, rb) -> tuple[bool, float]:
        """``(proven, width)``: the faces' parts in the two cells meet only on a shared edge or
        vertex, up to ``width`` (mm) around it: at most ``WIDTH_ETA`` times the boundaries'
        mismatch there (``eta``), else the certificate excludes nothing near the edge and is
        none."""
        for e, tol, c3, ca, cb in self.edges:
            got = self._edge(e, tol, c3, (ca, cb), (ra, rb))
            if got is not None:
                return True, got
        for v in self.vertices if not self.edges else ():
            got = self._vertex(v, (ra, rb))
            if got is not None:
                return True, got
        return False, math.inf

    def _vertex(self, v: np.ndarray, rects) -> float | None:
        """The corner certificate (module notes); the width around the vertex, or ``None``."""
        cones, at, over = [], [], []
        for side, rect in zip(self.sides, rects, strict=True):
            got = _sector(side, v, rect)
            if got is None:
                return None
            p, whole, rays = got
            at.append(side.deriv.value(p))
            over.append(side.deriv.over(whole))
            cones.append([(_along(over[-1], a), _along(over[-1], b)) for a, b in rays])
        eta = float(np.linalg.norm(at[0] - at[1])) + ROUND * float(np.abs(at[0]).max())
        width = 0.0
        for a in cones[0]:
            for b in cones[1]:
                g = [*a, -b[0], -b[1]]
                got = separating(g)
                if got is None or not (got[1] > 0.0).all():
                    return None
                width = max(width, *(eta * _largest(x) / m
                                     for x, m in zip(g, got[1], strict=True)))  # fmt: skip
                if width > max(WIDTH_ETA * eta, WIDTH_MM):
                    return None
        return width

    def _directions(self, side: _Side, curve: list[_Sub], e: int, rect) -> list[np.ndarray]:
        c = np.concatenate([x.q for x in curve])
        mid = np.array([0.5 * (rect[0] + rect[1]), 0.5 * (rect[2] + rect[3])])
        k = int(np.argmin(np.linalg.norm(c - mid, axis=1)))
        t = c[min(k + 1, len(c) - 1)] - c[max(k - 1, 0)]
        size = float(np.linalg.norm(t))
        if size <= 0.0:
            return []
        t = t / size
        normal = np.array([-t[1], t[0]])
        span = max(rect[1] - rect[0], rect[3] - rect[2])
        if not side.inside(c[k] + 1e-3 * span * normal):
            normal = -normal
        out = [normal]
        # towards the face's other edge at either end of the shared one, turned a little out
        for end, along in ((c[0], t), (c[-1], -t)):
            for q in side.others(e, _hull_rect(rect, end[None])):
                for tip, far in ((q[0], q[-1]), (q[-1], q[0])):
                    f = far - tip
                    n = float(np.linalg.norm(f))
                    if n > 0.0 and np.linalg.norm(tip - end) <= 1e-3 * n:
                        f, turn = f / n, math.radians(SPREAD_DEG)
                        away = -along - ((-along) @ f) * f
                        s = float(np.linalg.norm(away))
                        if f @ normal > 0.0 and s > 1e-9:
                            out.append(math.cos(turn) * f + math.sin(turn) * away / s)
        return out

    def _edge(self, e, tol, c3, curves, rects) -> float | None:
        charts = []
        for side, curve, rect in zip(self.sides, curves, rects, strict=True):
            if not curve:
                return None
            got = [x for d in self._directions(side, curve, e, rect)
                   if (x := _chart(side, curve, e, rect, d)) is not None]  # fmt: skip
            if not got:
                return None
            charts.append(got)
        for a in charts[0]:
            for b in charts[1]:
                got = self._cones(tol, c3, a, b)
                if got is not None:
                    return got
        return None

    def _cones(self, tol, c3: list[_Sub], a: _Chart, b: _Chart) -> float | None:
        # the edge's tangent between any two feet, one of each cell: over both stretches of the
        # edge, which must overlap (else the path between the feet is not in them)
        if not any(p[0] <= q[1] and q[0] <= p[1] for p in a.feet for q in b.feet):
            return None
        T = np.concatenate([np.diff(x.q, axis=0) for x in c3
                            if any(x.t[0] <= q[1] and q[0] <= x.t[1]
                                   for q in (*a.feet, *b.feet))])  # fmt: skip
        T = T[np.linalg.norm(T, axis=1) > 0.0]
        over = [s.deriv.over(x.rect) for s, x in zip(self.sides, (a, b), strict=True)]
        U, V = _along(over[0], a.d), _along(over[1], b.d)
        eta = 2.0 * tol + sum(x.slack * (_largest(g[0]) + _largest(g[1]))
                              for x, g in zip((a, b), over, strict=True))  # fmt: skip
        width = 0.0
        for sign in (1.0, -1.0):
            got = separating([sign * T, U, -V])
            if got is None or not (got[1] > 0.0).all():
                return None
            size = (_largest(T), _largest(U), _largest(V))
            width = max(width, *(eta * s / m for s, m in zip(size, got[1], strict=True)))
            if width > max(WIDTH_ETA * eta, WIDTH_MM):
                return None
        return width


def certified_pairs(cert, fa, fb, A, B, ia, ib, open_: np.ndarray,
               info: dict) -> list[int]:  # fmt: skip
    """The open pairs that ``cert`` (``Adjacency.certify``) proves, the largest patches
    first, at most ``CERT_CALLS`` of a face pair."""
    left = CERT_CALLS - info.get("cert_calls", 0)
    if left <= 0 or len(open_) > CERT_OPEN:
        return []
    size = np.maximum(A.diag[ia[open_]], B.diag[ib[open_]])
    out = []
    for n in open_[np.argsort(-size, kind="stable")][:left].tolist():
        a, b = ia[n], ib[n]
        ra, rb = (fp.native(C.rect[[k]])[0] + np.array([-1, 1, -1, 1]) * np.repeat(C.perr[k], 2)
                  for fp, C, k in ((fa, A, a), (fb, B, b)))  # fmt: skip
        info["cert_calls"] = info.get("cert_calls", 0) + 1
        info["work"] += CERT_WORK
        ok, width = cert(ra, rb)
        if ok:
            out.append(n)
            info["certified"] += 1
            info["width_mm"] = max(info["width_mm"], width)
    return out


__all__ = ["Adjacency", "certified_pairs", "separating"]

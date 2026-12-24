"""Edges that leave a corner in one direction stay side by side (report 39).

Such edges bound the tip of a narrow face, or are the only thing between two faces that share
nothing but the corner. The width there grows with the square of the distance: 4e-6 mm at 0.01 mm
from the tip, 3e-4 mm at 0.08. Each edge is solved on its own, on surfaces that are nearly tangent
to each other at a tip, so its direction there is the least certain part of the network: 1e-3 rad
too much on one of them, and the two cross up to 0.03 mm from the corner. Of 153 tips on six SimJEB
cases 32 had less than half of the width asked for below, some of them none.

The material on both sides of a tip moves as one, so the solved edges should open as the
reference's do. How these open is taken from where their distance is more than ``SURE_MM``: at
the tip itself they are no better, and some cross there by 1e-6 mm. A width of ``OPENS`` per r^2 is
enough, or what the reference has where that is less. Where the solved edges have less than
``LEAST`` of it, they are moved apart. Sideways the surfaces leave them free, so that costs nothing:
a move of 4e-4 mm between two surfaces that touch takes neither edge off them by more than 1e-6 mm.
Each of the two moves where its analytic faces let it, and the move ends smoothly at ``FADES`` times
the distance where it was needed last. Edges between faces that cross at a wide angle would leave
them; they are moved by what the least width needs. Where even that is too much, or the edges have
turned to the other side, the tip is left as it is and named."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..geometry.bcurve import Curve, insert_knots
from .clearance import CUSP_SLOPE
from .skeleton import NEAR_MM, Skeleton, Support, _distances, _to_supports

OPENS = 0.04  # 1/mm: the width asked for at the distance r is this times r^2 (a radius of 12.5 mm)
LEAST = 0.5  # nothing is done where at least this share of the width asked for is left
ENOUGH = 1.2  # times the least width is asked for where the whole one is too much
SURE_MM = 1e-5  # widths of the reference that tell how it opens
FIRST_MM, REACH_MM = 5e-4, 1.0  # distances from the corner that are looked at ...
SAMPLES = 80  # ... in a geometric row
SHARE = 0.4  # of an edge's length: no farther along it
SAME_WAY = 0.5  # cosine: the way across a tip turns no faster than that from sample to sample
SHORTEST_MM = 0.005  # edges have to stay side by side for that long to form a tip
FADES = 3.0
ROUND = 0.4  # of the width asked for: how gently the move sets in
STIFF = 1e-4  # a move along a face costs this share of one off it
ROUNDS = 8  # tips beside each other at one corner disturb each other
KNOT_RATIO = 1.25  # of the distances of new knots from the corner


@dataclass(frozen=True, slots=True, eq=False)
class _Side:
    """An edge seen from one of its ends. ``now`` changes in place while the tips are opened."""

    edge: int
    end: int  # 0: from its first parameter, 1: from its last
    s: np.ndarray  # distances along it, on the reference
    t: np.ndarray  # its parameters there
    ref: np.ndarray  # points of the reference ...
    was: np.ndarray  # ... and of the solved curve
    now: np.ndarray  # the solved points, moved
    along: np.ndarray  # unit tangents of the solved curve, away from the corner
    free: np.ndarray  # (n, 3, 3): how a pull at its points moves them


def _side(sk: Skeleton, analytic: Mapping[int, Support], e: int, end: int) -> _Side:
    x, c = sk.clearance.edges[e], sk.edges[e].curve
    at, run = sk.clearance.along(e)
    s = np.geomspace(FIRST_MM, REACH_MM, SAMPLES)
    s = s[s <= SHARE * run[-1]]
    t = np.interp(run[-1] - s if end else s, run, at)
    now = c.evaluate(t)
    d = c.derivative(t) * (-1.0 if end else 1.0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-300)[:, None]
    M = np.tile(STIFF * np.eye(3), (len(s), 1, 1))
    on = [analytic[k] for k in sorted(set(x.faces)) if k in analytic]
    if on and len(s):
        n = _distances(now, on)[1]
        M += np.einsum("nki,nkj->nij", n, n)
    return _Side(e, end, s, t, x.reference.evaluate(t), now, now.copy(), d,
                 np.linalg.inv(M) if len(s) else M)  # fmt: skip


def _row(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", x, y)


@dataclass(frozen=True, slots=True, eq=False)
class _Tip:
    """Two sides that leave their corner in one direction, as far as they stay close."""

    a: _Side
    b: _Side
    n: int  # samples
    width: np.ndarray  # on the reference, carried by the field
    way: np.ndarray  # unit vectors from a to b, across the edges
    asked: np.ndarray

    @classmethod
    def of(cls, a: _Side, b: _Side, carried) -> _Tip | None:
        n = min(len(a.s), len(b.s))
        D = b.ref[:n] - a.ref[:n]
        close = np.linalg.norm(D, axis=1) < CUSP_SLOPE * a.s[:n]
        n = n if close.all() else int(np.argmin(close))
        if not n or a.s[n - 1] < SHORTEST_MM:
            return None
        D = D[:n]
        if carried is not None:
            D = D + carried(b.ref[:n]) - carried(a.ref[:n])
        t, s = a.along[:n] + b.along[:n], a.s[:n]
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-300)[:, None]
        D = D - _row(D, t)[:, None] * t
        way = D / np.maximum(np.linalg.norm(D, axis=1), 1e-300)[:, None]
        for i in range(n - 2, -1, -1):  # from where the way is certain towards the tip
            back = way[i + 1] - (way[i + 1] @ t[i]) * t[i]
            back /= np.linalg.norm(back)
            if way[i] @ back < SAME_WAY:
                way[i] = back
        w = _row(D, way)
        sure = w >= SURE_MM
        if not sure.any():
            return None
        return cls(a, b, n, w, way, min(OPENS, float((w / s**2)[sure].min())) * s**2)

    def left(self) -> np.ndarray:
        """The width the solved edges leave, negative where they have changed sides, as a share
        of the least one asked for."""
        return self.gap() / (LEAST * self.asked)

    def gap(self) -> np.ndarray:
        """The width the solved edges have."""
        return _row(self.b.now[: self.n] - self.a.now[: self.n], self.way)

    def widen(self, off_mm: float) -> bool:
        """Move the two sides apart where they are too close; ``False``: they would leave their
        faces by more than ``off_mm``, or there is no room for the move to end."""
        return self._to(self.asked, off_mm) or self._to(ENOUGH * LEAST * self.asked, off_mm)

    def _to(self, asked: np.ndarray, off_mm: float) -> bool:
        s, n = self.a.s[: self.n], self.n
        last = s[np.flatnonzero(self.left() < 1.0)[-1]]
        ends = min(FADES * last, min(self.a.s[-1], self.b.s[-1]), s[-1])
        if ends < 0.5 * FADES * last:
            return False
        x = np.clip((s - last) / (ends - last), 0.0, 1.0)
        fade = 1.0 - x**3 * (10.0 - 15.0 * x + 6.0 * x**2)
        short = asked - self.gap()
        move = 0.5 * fade * (short + np.hypot(short, ROUND * asked))
        pull = [np.einsum("nij,nj->ni", x.free[:n], self.way) for x in (self.a, self.b)]
        size = move / sum(_row(p, self.way) for p in pull)
        steps = [-size[:, None] * pull[0], size[:, None] * pull[1]]
        # what the pull costs is the square of the way off the faces and STIFF of the way along
        for x, m in zip((self.a, self.b), steps, strict=True):
            hold = np.linalg.solve(x.free[:n], m[..., None])[..., 0] - STIFF * m
            if np.sqrt(np.maximum(_row(hold, m), 0.0)).max() > off_mm:
                return False
        self.a.now[:n] += steps[0]
        self.b.now[:n] += steps[1]
        return True


def _bent(c: Curve, side: _Side) -> Curve:
    """``c`` with the move of ``side``: the curve is kept from where the move ends."""
    m = side.now - side.was
    moved = np.flatnonzero(np.abs(m).max(axis=1) > 0.0)
    if not len(moved):
        return c
    last = min(int(moved[-1]) + 1, len(side.s) - 1)
    s = side.s[: last + 1]
    span = c.t_range[1] - c.t_range[0]
    n = int(np.ceil(np.log(s[-1] / s[0]) / np.log(KNOT_RATIO))) + 1
    new = np.interp(np.geomspace(s[0], s[-1], n), side.s, side.t)
    new = [x for x in new if np.abs(c.knots - x).min() > 1e-9 * span]
    c = insert_knots(c, new)
    k, p, stop = c.knots, c.p, side.t[last]
    i = np.arange(1, c.n - 1)  # the ends stay on their vertices
    i = i[k[i] >= stop - 1e-12 * span] if side.end else i[k[i + p + 1] <= stop + 1e-12 * span]
    at = np.array([k[j + 1 : j + p + 1].mean() for j in i])
    start = c.t_range[side.end]
    t, r = np.r_[start, side.t], np.r_[0.0, side.s]
    order = np.argsort(t)
    r = np.interp(at, t[order], r[order])
    rate = m / side.s[:, None]
    q = r[:, None] * np.stack([np.interp(np.log(r), np.log(side.s), rate[:, x]) for x in range(3)],
                              axis=1)  # fmt: skip
    poles = c.poles.copy()
    poles[i] += np.linalg.solve(c.design(at)[:, i], q)
    return c.with_poles(poles)


def keep_tips(
    sk: Skeleton,
    analytic: Mapping[int, Support],
    carried: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[Skeleton, dict[str, Any]]:
    """``sk`` with its tips opened where they have closed (module docstring), and what was done.
    ``carried``: the displacement of points beside the edges."""
    edges, moved, left, beside = dict(sk.edges), {}, [], {}
    tips = mended = 0
    for v, near in sorted(sk.clearance.of_vertex.items()):
        ends = [(e, end) for e in near if e in edges
                for end, w in enumerate((edges[e].v0, edges[e].v1)) if w == v]  # fmt: skip
        sides = [_side(sk, analytic, e, end) for e, end in ends] if len(ends) > 1 else []
        here = [q for i, a in enumerate(sides) for b in sides[i + 1 :]
                if (q := _Tip.of(a, b, carried)) is not None]  # fmt: skip
        tips += len(here)
        closed, stuck = set(), set()
        for _ in range(ROUNDS):
            bad = [i for i, q in enumerate(here) if i not in stuck and q.left().min() < 1.0]
            if not bad:
                break
            closed |= set(bad)
            stuck |= {i for i in bad if not here[i].widen(NEAR_MM)}
        mended += len(closed - stuck)
        left += [{"vertex": v + 1, "edges": [here[i].a.edge + 1, here[i].b.edge + 1],
                  "left": float(here[i].left().min())} for i in sorted(closed)
                 if here[i].left().min() < 1.0]  # fmt: skip
        for q in here:
            for x, y in ((q.a, q.b), (q.b, q.a)):
                beside.setdefault((x.edge, x.end), []).append((y.edge, x.s[: q.n], q.gap()))
        for x in sides:
            if (size := float(np.linalg.norm(x.now - x.was, axis=1).max(initial=0.0))) > 0.0:
                edges[x.edge] = replace(edges[x.edge], curve=_bent(edges[x.edge].curve, x))
                moved[x.edge] = max(moved.get(x.edge, 0.0), size)
    for e in moved:
        x, at = edges[e], sk.clearance.along(e)[0]
        P = x.curve.evaluate(at)
        far = np.linalg.norm(P - sk.clearance.edges[e].predicted.evaluate(at), axis=1).max()
        edges[e] = replace(x, moved_mm=max(x.moved_mm, float(far)),
                           discrepancy=_to_supports(P, sorted(set(x.faces)), analytic))  # fmt: skip
    info = {"tips": tips, "opened": mended, "edges_moved": len(moved),
            "largest_move_mm": max(moved.values(), default=0.0), "left": left}  # fmt: skip
    return replace(sk, edges=edges, tips={k: tuple(v) for k, v in beside.items()}), info


__all__ = ["keep_tips"]

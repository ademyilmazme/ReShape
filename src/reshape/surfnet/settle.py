"""The edges of a CAD file put where its faces meet (report 39).

A file states how far an edge may lie from its faces, and that is often much: 14 of the 32 SimJEB
parts state up to 0.05 to 0.9 mm, SimJEB 466 at 524 of its 747 edges. A morph takes the faces with
their trimming curves as they are, so the result inherits every gap. Two things hide in it:

1. *Trimming curves out of step.* The point ``S(q(t))`` that belongs to the edge's point ``C(t)``
   lies beside it *along* the edge: 0.190 mm apart at an edge 0.002 mm from its face (SimJEB 248,
   edge 17). No surface is at fault, only the speed at which ``q`` runs. ``q`` is replaced by the
   feet of the edge's points on the surface.
2. *Edges beside the line where their faces meet.* The edge and its vertices are moved there. The
   trimming curves of the two faces often agree with each other and only the edge is off, a
   straight line 0.07 mm beside the bent one on which both faces end (377 of 660 loose edges of
   SimJEB 466): the edge then takes the line they agree on, and they stay as they are. Elsewhere
   it moves to where the surfaces meet, by the least move (``skeleton``). Where two faces are
   tangent and apart there is no such line; the edge then goes to the middle, and what is left is
   reported.

The file says how far: within the tolerance it states for a vertex or an edge it does not say where
that is. Vertices, and edges on their way to the surfaces, move by at most that much. An edge that
takes the line of its trimming curves may move twice as far (``STATED``), for a tolerance is what
the writer of the file found at some points of the edge, and more lies between them. An edge that
states less than ``NEAR_MM`` counts as one that states this, and the ends of every edge go with its
vertices.

What is closer than ``LOOSE_MM`` stays as it is. Vertices on a seam or a pole stay: they are where
their surface closes. An edge that a moved vertex would take farther from its faces takes the
move back."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PPoly
from scipy.spatial import cKDTree

from ..geometry.bcurve import Curve
from ..geometry.bspline import Patch, extend_domain
from ..geometry.nets import clamped, tied_ends
from .skeleton import (
    PatchSupport,
    graded,
    interpolate,
    least_move,
    onto_supports,
    place_vertices,
)

LOOSE_MM = 2.5e-3  # a fifth of what a face may be off its edge at a target of 0.10 mm: half of
# ``plan.EDGE_SHARE`` of the target (``network``: ``budget``)
NEAR_MM = 1e-3  # an edge this close to its faces is where they meet
FIT_MM = 1e-4  # accuracy of the interpolants of moved edges and new trimming curves
GAIN = 0.8  # what is changed has to come 20 % closer
STATED = 2.0  # times what a file states: that is what its writer found at some points of an edge,
# and up to 1.5 times as much lies between them
N_LOOK = 33  # uniform parameters at which an edge is compared with its faces, closer ones at its
# ends, and the knots of its curves: a trimming curve of SimJEB 473 strays by 0.04 mm on 0.35 mm
N_GRID = 32  # starts per direction where a foot is searched for all over a surface
ROUNDS = 10  # of taking moves back; then none is made
PAST_SHARE = 0.1  # of its end span: the most a surface is continued by
PAST = 1e-9  # share of a face's parameter range its trimming curves may pass its end by
OVER = 1e-4  # ... and the largest that is put down to the interpolation between points on the end


@dataclass(frozen=True, slots=True, eq=False)
class FaceUse:
    """An edge on one of its faces."""

    face: int
    patch: Patch
    trim: Callable[[np.ndarray], np.ndarray]  # trimming curve: edge parameters -> (u, v)
    knots: np.ndarray = field(default_factory=lambda: np.empty(0))  # its parameters it bends at


@dataclass(frozen=True, slots=True, eq=False)
class FileEdge:
    """An edge as the file has it, between two different faces."""

    curve: Curve
    a: float
    b: float
    v0: int
    v1: int
    uses: tuple[FaceUse, ...]
    tol_mm: float  # stated by the file


@dataclass(frozen=True, slots=True, eq=False)
class Settled:
    """What was changed; every other vertex, edge and trimming curve is as in the file."""

    vertices: dict[int, np.ndarray] = field(default_factory=dict)
    curves: dict[int, Curve] = field(default_factory=dict)
    trims: dict[tuple[int, int], Curve] = field(default_factory=dict)  # (edge, face) -> (u, v, 0)
    gap_mm: dict[int, tuple[float, float]] = field(default_factory=dict)  # edge -> before, after
    agreed: bool = True  # False: the moves did not come to rest in ``ROUNDS``, and none is made


def continued(patch: Patch, periods: tuple[float | None, float | None], mm: float) -> Patch:
    """The same surface some ``mm`` past its open ends. A surface made for one face ends at its
    edges, and on the other side of them there is as good a place for an edge."""
    base = clamped(patch)
    tied, box = tied_ends(base), []
    for c, (knots, per) in enumerate(((base.uknots, periods[0]), (base.vknots, periods[1]))):
        x = np.unique(knots)
        lo, hi = float(x[0]), float(x[-1])
        across = np.linspace(*(base.v_range, base.u_range)[c], 9)
        for end, side, span, sign in ((0, lo, x[1] - x[0], -1.0), (1, hi, x[-1] - x[-2], 1.0)):
            uv = (np.full(9, side), across)[:: 1 if c == 0 else -1]
            speed = float(np.median(np.linalg.norm(base.derivatives(*uv)[1 + c], axis=1)))
            closed = per or tied[2 * c + end]
            box.append(side + sign * min(mm / max(speed, 1e-9), PAST_SHARE * span) * (not closed))
    try:
        return extend_domain(base, *box)
    except ValueError:  # its weights do not stay positive
        return patch


def _feet(patch: Patch, X: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The parameters of the points of ``patch`` nearest to ``X``, searched for from ``uv``, and the
    distances. The way to a foot on the other side of a pole leaves the parameter box: a point that
    stays off is looked for again from the nearest of a grid (SimJEB 394, edge 21: 0.135 mm)."""
    at = PatchSupport(patch, uv)
    d = at.distance(X)
    lost = np.flatnonzero(d > LOOSE_MM)
    if len(lost):
        s = (np.arange(N_GRID) + 0.5) / N_GRID  # never on a side: a pole has no direction
        (u0, u1), (v0, v1) = patch.u_range, patch.v_range
        g = np.stack(np.meshgrid(u0 + (u1 - u0) * s, v0 + (v1 - v0) * s), axis=2).reshape(-1, 2)
        i = cKDTree(patch.evaluate(g[:, 0], g[:, 1])).query(X[lost])[1]
        again = PatchSupport(patch, g[i])
        e = again.distance(X[lost])
        closer = e < GAIN * d[lost]
        at.uv[lost[closer]], d[lost[closer]] = again.uv[closer], e[closer]
    return at.uv, d


class _Look:
    """An edge at its look-out parameters: how far the points of its faces that belong to it are
    away (``gap``), and the faces themselves (``off``)."""

    __slots__ = ("agreed", "feet", "gap", "gaps", "length", "off", "t", "x")

    def __init__(self, x: FileEdge) -> None:
        P = x.curve.evaluate(np.linspace(x.a, x.b, N_LOOK))
        self.x, self.length = x, float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        own = np.concatenate([x.curve.knots, *(use.knots for use in x.uses)])
        self.t = np.unique(np.r_[graded(x.a, x.b, N_LOOK, self.length),
                                 own[(own > x.a) & (own < x.b)]])  # fmt: skip
        C = x.curve.evaluate(self.t)
        self.off, self.feet, self.gaps = 0.0, [], []  # per face in ``gaps``
        self.agreed: tuple[Curve | None, float] | None = None
        for use in x.uses:
            uv = use.trim(self.t)
            d = np.linalg.norm(use.patch.evaluate(uv[:, 0], uv[:, 1]) - C, axis=1)
            self.gaps.append(float(d.max()))
            if d.max() > LOOSE_MM:
                uv, d = _feet(use.patch, C, uv)
            self.off = max(self.off, float(d.max()))
            self.feet.append(uv)
        self.gap = max(self.gaps)

    def line(self) -> tuple[Curve | None, float]:
        """The line on which both faces end, as their trimming curves have it, and how far these
        are apart; ``None`` where it lies farther from the edge than the file states."""
        x = self.x
        if self.agreed is None:
            C = x.curve.evaluate(self.t)
            ends = [lambda s, u=u: u.patch.evaluate(*u.trim(s).T) for u in x.uses]
            off = [float(np.linalg.norm(f(self.t) - C, axis=1).max()) for f in ends]
            near = int(np.argmin(off))  # this one keeps its parameters
            other, _ = interpolate(ends[1 - near], x.a, x.b, self.length, FIT_MM, over_jumps=True)
            apart: list[float] = []

            def middle(s: np.ndarray) -> np.ndarray:
                P = ends[near](s)
                Q = other.evaluate(other.project(P, s)[0])
                apart.append(float(np.linalg.norm(P - Q, axis=1).max()))
                return 0.5 * (P + Q)

            line, _ = interpolate(middle, x.a, x.b, self.length, FIT_MM, over_jumps=True)
            far = np.linalg.norm(line.evaluate(self.t) - C, axis=1).max()
            allowed = STATED * max(x.tol_mm, NEAR_MM)
            self.agreed = (line if far <= allowed else None), max(apart)
        return self.agreed

    def distance(self, curve: Curve) -> float:
        """Of another curve of the edge from its faces."""
        C = curve.evaluate(self.t)
        return max(float(PatchSupport(u.patch, uv).distance(C).max())
                   for u, uv in zip(self.x.uses, self.feet, strict=True))  # fmt: skip


def measured(x: FileEdge) -> float:
    """How far the points of its faces that belong to an edge lie from it, at most. Of an edge
    ``settle`` does not take, too: a seam is one edge with two trimming curves on one face."""
    return _Look(x).gap


class Memory:
    """What ``settle`` found out about the edges, for the next call with some of them."""

    __slots__ = ("done", "look", "trims")

    def __init__(self) -> None:
        self.look: dict[int, _Look] = {}
        self.done: dict[int, tuple[np.ndarray, Curve, float]] = {}  # for these ends
        self.trims: dict[tuple[int, int], tuple[Curve, np.ndarray, Curve, float]] = {}  # for this
        # curve of the edge and these ends


def settle(
    edges: Mapping[int, FileEdge],
    vertices: np.ndarray,
    vertex_tol_mm: Mapping[int, float],
    fixed: Iterable[int] = (),
    memory: Memory | None = None,
) -> Settled:
    """The changes that put the edges on their faces and the trimming curves in step with them
    (module docstring). ``fixed``: vertices that stay."""
    memory = memory or Memory()
    done = memory.done
    look = memory.look = {e: memory.look.get(e) or _Look(x) for e, x in edges.items()}
    X0 = np.asarray(vertices, float)
    corner = _corners(look, X0, set(fixed))
    loose = {e for e, k in look.items() if k.off > LOOSE_MM}
    free = {v for v, (_, off) in corner.items() if off > LOOSE_MM}
    for _ in range(ROUNDS):
        X = _placed(look, X0, corner, vertex_tol_mm, free)
        moved = {v for v in free if not np.array_equal(X[v], X0[v])}
        todo = sorted(e for e, x in edges.items() if e in loose or {x.v0, x.v1} & moved)
        for e in todo:
            ends = X[[edges[e].v0, edges[e].v1]]
            if e not in done or not np.array_equal(done[e][0], ends):
                done[e] = ends, *_where_they_meet(look[e], ends)
        before = {e: max(look[e].off, *(corner[v][1] for v in (edges[e].v0, edges[e].v1)))
                  for e in todo}  # fmt: skip
        worse = {e for e in todo if done[e][2] > max(GAIN * before[e], LOOSE_MM)}
        if not worse:
            curves = {e: done[e][1] for e in todo}
            trims, left = _in_step(look, curves, X, set(fixed), memory)
            worse = {e for e in todo
                     if left[e] > max(GAIN * max(before[e], look[e].gap), LOOSE_MM)}  # fmt: skip
        if not worse:
            break
        back = {v for e in worse for v in (edges[e].v0, edges[e].v1)} & free
        free -= back
        if not back:
            loose -= worse
    else:
        return Settled(gap_mm={e: (k.gap, k.gap) for e, k in look.items() if k.gap > LOOSE_MM},
                       agreed=False)  # fmt: skip
    gaps = {e: (k.gap, left[e]) for e, k in look.items() if k.gap > LOOSE_MM or e in curves}
    return Settled({v: X[v] for v in sorted(moved)}, curves, trims, gaps)


def in_step(
    edges: Mapping[int, FileEdge], X: np.ndarray, fixed: set[int]
) -> tuple[dict[tuple[int, int], Curve], dict[tuple[int, int], tuple[float, float]]]:
    """New trimming curves, by edge and face, for ``edges`` that stay as they are, and how far
    each edge is from its face at them, before and after. ``X``: the vertices; at those that are
    ``fixed`` the trimming curves go on ending where they do. One may pass the end of its patch by
    as little as an interpolation does (``reach``), but no pole and no closed side."""
    look, memory = {e: _Look(x) for e, x in edges.items()}, Memory()
    trims, _ = _in_step(look, {}, X, fixed, memory, inside=True)
    gaps = {(e, use.face): (gap, gap) for e, k in look.items()
            for use, gap in zip(k.x.uses, k.gaps, strict=True)}  # fmt: skip
    return trims, gaps | {u: (gaps[u][0], memory.trims[u][3]) for u in trims}


def _corners(
    look: Mapping[int, _Look], X: np.ndarray, fixed: set[int]
) -> dict[int, tuple[dict[int, tuple[Patch, np.ndarray]], float]]:
    """Per vertex the faces that meet there, each with the parameters of its nearest point, and the
    distance of the farthest. A fixed vertex has no faces: it stays."""
    at: dict[int, dict[int, tuple[float, Patch, np.ndarray]]] = {}
    for k in look.values():
        ends = [k.x.v0, k.x.v1]
        for use, uv in zip(k.x.uses, k.feet, strict=True):
            uv = uv[[0, -1]]
            d = np.linalg.norm(use.patch.evaluate(uv[:, 0], uv[:, 1]) - X[ends], axis=1)
            if d.max() > LOOSE_MM:
                s = PatchSupport(use.patch, uv)
                d, uv = s.distance(X[ends]), s.uv
            for v, dist, q in zip(ends, d.tolist(), uv, strict=True):
                best = at.setdefault(v, {}).get(use.face)
                if best is None or dist < best[0]:
                    at[v][use.face] = dist, use.patch, q
    return {v: ({} if v in fixed else {k: (p, uv) for k, (_, p, uv) in faces.items()},
                max(d for d, _, _ in faces.values())) for v, faces in at.items()}  # fmt: skip


def _placed(look, X0: np.ndarray, corner, tol_mm: Mapping[int, float], free: set[int]):
    def place(v: int, cap: float) -> np.ndarray:
        on = [PatchSupport(p, uv) for _, (p, uv) in sorted(corner[v][0].items())]
        return onto_supports(X0[v][None], on, cap, NEAR_MM, NEAR_MM)[0]

    cap = {v: tol_mm[v] for v in sorted(free) if corner[v][0]}
    return place_vertices(X0, place, cap,
                          ((k.x.v0, k.x.v1, k.length) for k in look.values()))  # fmt: skip


def _where_they_meet(k: _Look, ends: np.ndarray) -> tuple[Curve, float]:
    """The new curve of an edge, and its distance from its faces."""
    line, apart = k.line()
    if line is not None and apart <= LOOSE_MM:
        c = _ending_at(line, ends)
        if (d := k.distance(c)) <= LOOSE_MM:
            return c, d
    c = _on_faces(k, ends)
    d = k.distance(c)
    if line is not None and 0.5 * apart < GAIN * d:
        other = _ending_at(line, ends)
        if (e := k.distance(other)) < GAIN * d:
            return other, e
    return c, d


def _ending_at(c: Curve, ends: np.ndarray) -> Curve:
    """``c`` with its ends on ``ends``: what they miss fades out linearly along the curve."""
    a, b = c.t_range
    off = ends - c.evaluate(np.array([a, b]))
    p = c.p
    s = (np.array([c.knots[i + 1 : i + p + 1].mean() for i in range(c.n)]) - a) / (b - a)
    return c.with_poles(c.poles + (1.0 - s)[:, None] * off[0] + s[:, None] * off[1])


def _on_faces(k: _Look, ends: np.ndarray) -> Curve:
    x = k.x

    def supports(t: np.ndarray) -> list[PatchSupport]:
        return [PatchSupport(u.patch, u.trim(t)) for u in x.uses]

    cap = max(x.tol_mm, NEAR_MM)
    return least_move(x.curve, x.a, x.b, tuple(ends), supports, lambda t: np.full(len(t), NEAR_MM),
                      cap, FIT_MM, NEAR_MM, N_LOOK)[0]  # fmt: skip


def _in_step(
    look: Mapping[int, _Look], curves: Mapping[int, Curve], X: np.ndarray, fixed: set[int],
    memory: Memory, inside: bool = False,
) -> tuple[dict[tuple[int, int], Curve], dict[int, float]]:  # fmt: skip
    """New trimming curves, by edge and face, where they bring a face closer to the curve of its
    edge (``curves``: those that are new), and how far the edges are from their faces then. The
    trimming curves of a face that end at one vertex go on ending at one point of it: the nearest
    to the vertex where all of them are renewed, else the one they have in the file. A loop that
    does not close there leaves the face a corner it cannot meet, or none at all. ``inside``: a
    curve that passes the end of its patch (``_leaves``) is not taken."""
    uses = {(e, use.face): (k, use, curves.get(e, k.x.curve))
            for e, k in look.items() for use in k.x.uses}  # fmt: skip
    old = {}
    for (e, face), (k, use, c) in uses.items():
        if e in curves:
            old[e, face] = _apart(use, use.trim, c, _between(k.t))
        else:
            old[e, face] = k.gaps[[u.face for u in k.x.uses].index(face)]
    at: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for (e, face), (k, _, _) in uses.items():
        for v in (k.x.v0, k.x.v1):
            at.setdefault((face, v), set()).add((e, face))
    loose = {u for u, d in old.items() if d > LOOSE_MM}
    while True:
        moving = {q for q, on in at.items() if q[1] not in fixed and on <= loose}
        feet: dict[tuple[int, int], list[np.ndarray]] = {}
        for u in sorted(loose):
            k, use, c = uses[u]
            ends = use.trim(np.array([k.x.a, k.x.b]))
            for i, v in enumerate((k.x.v0, k.x.v1)):
                if (use.face, v) in moving:
                    ends[i] = _foot(use.patch, X[v], ends[i], feet.setdefault((use.face, v), []))
            known = memory.trims.get(u)
            if known is None or known[0] is not c or not np.array_equal(known[1], ends):
                memory.trims[u] = c, ends, *_renewed(k, use, c, ends)
        refused = {u for u in loose if memory.trims[u][3] >= GAIN * old[u]
                   or inside and _leaves(uses[u][1].patch, memory.trims[u][2])}  # fmt: skip
        if not refused:
            break
        loose -= refused
    left: dict[int, float] = {}
    for u, d in old.items():
        left[u[0]] = max(left.get(u[0], 0.0), memory.trims[u][3] if u in loose else d)
    return {u: memory.trims[u][2] for u in sorted(loose)}, left


def reach(trim: Curve) -> np.ndarray:
    """The least and the largest parameters, ``(2, 2)``, on a trimming curve without weights."""
    ways = (PPoly.from_spline((trim.knots, x, trim.p)) for x in trim.poles[:, :2].T)
    t = np.concatenate([*(q.derivative().roots(extrapolate=False) for q in ways), trim.spans])
    at = trim.evaluate(t[np.isfinite(t)])[:, :2]
    return np.array([at.min(axis=0), at.max(axis=0)])


def _leaves(patch: Patch, trim: Curve) -> bool:
    """Whether a trimming curve passes an end of ``patch`` that has to stay one, a pole or a closed
    side, or any end by more than an interpolation does."""
    lo, hi = np.array([patch.u_range, patch.v_range]).T
    may = np.where(np.reshape(tied_ends(patch), (2, 2)).T, PAST, OVER) * (hi - lo)
    least, most = reach(trim)
    return bool((least < lo - may[0]).any() or (most > hi + may[1]).any())


def _between(t: np.ndarray) -> np.ndarray:
    return np.sort(np.r_[t, 0.5 * (t[1:] + t[:-1])])


def _apart(use: FaceUse, trim: Callable, c: Curve, t: np.ndarray) -> float:
    """The largest distance of a trimming curve on its face from the curve of its edge."""
    uv = trim(t)
    d = np.linalg.norm(use.patch.evaluate(uv[:, 0], uv[:, 1]) - c.evaluate(t), axis=1)
    return float(d.max())


def _foot(patch: Patch, x: np.ndarray, uv: np.ndarray, found: list[np.ndarray]) -> np.ndarray:
    """The parameters of the point of ``patch`` nearest to ``x``: stays where it is when it is that
    near already; one of ``found`` when it is there, so that a loop closes to the last digit."""
    if np.linalg.norm(patch.evaluate(uv[:1], uv[1:])[0] - x) > NEAR_MM:
        uv = _feet(patch, x[None], uv[None])[0][0]
    close = 1e-3 * np.array([np.ptp(patch.u_range), np.ptp(patch.v_range)])
    for q in found:
        if (np.abs(q - uv) <= close).all():
            return q
    found.append(uv)
    return uv


def _renewed(k: _Look, use: FaceUse, c: Curve, ends: np.ndarray) -> tuple[Curve, float]:
    """A trimming curve in step with ``c`` between two points of the face, and its distance."""
    a, b, patch = k.x.a, k.x.b, use.patch

    off = patch.evaluate(ends[:, 0], ends[:, 1]) - c.evaluate(np.array([a, b]))

    def in_step(s: np.ndarray) -> np.ndarray:
        w = ((s - a) / (b - a))[:, None]  # in space: beside a pole parameters say nothing
        X = c.evaluate(s) + (1.0 - w) * off[0] + w * off[1]
        return np.c_[_feet(patch, X, use.trim(s))[0], np.zeros(len(s))]

    def apart(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        P, Q = patch.evaluate(p[:, 0], p[:, 1]), patch.evaluate(q[:, 0], q[:, 1])
        return np.linalg.norm(P - Q, axis=1)

    q, dev = interpolate(in_step, a, b, k.length, FIT_MM, apart, over_jumps=True)
    poles = q.poles.copy()
    poles[[0, -1], :2] = ends  # to the last digit, whatever feet were asked for together
    q = q.with_poles(poles)
    return q, max(dev, _apart(use, q.evaluate, c, _between(k.t)))


__all__ = [
    "FaceUse",
    "FileEdge",
    "Memory",
    "Settled",
    "continued",
    "in_step",
    "measured",
    "reach",
    "settle",
]

"""Rows of a swept surface that pass for analytic faces (report 36).

A surface swept along a curve (a pipe, a fillet along a free curve, a turned part with a free
profile) is meshed in rows, and each row between two arcs is exactly a cylinder or a cone.
Fusion 116576, a part of 42 faces, was given 215 cylinders this way, and none of its solids
could be assembled. Such a row differs from a face by its **ends**, the two arcs. A face ends
there: at a crease or at another face, or it is far longer than the rows beside it (a straight
fillet is one row however long, the rounded corners beside it are meshed by their angle). A
**slice** carries on over both arcs without a crease, into rows of its own length whose axis has
turned a little; and so is a row that carries on into a slice.

Rows about the same axis are different: a shaft with a slight taper is a cylinder, a cone and a
cylinder. Of those ``CHAIN`` or more of like lengths have to follow each other to be one turned
free profile. Two rows of one are exactly a torus (it passes through any three circles about its
axis), so a torus counts as a row here until it holds ``CIRCLES`` of them. Four are three where
the outer two rows are equal and the middle one is not (a groove or a rim with two equal
chamfers): the corners of a symmetric trapezoid always lie on one circle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .meshgraph import edges_of

CHAIN = 5  # rows about one axis that follow each other
SMOOTH = math.radians(15.0)  # between the facets across an arc, and between the axes
COAXIAL = math.radians(0.1)
LONGER = 4.0  # times the length of the row beside it: a face of its own
CIRCLES = 4  # of a torus about its axis that its three do not already determine
EVEN = 0.1  # steps of a tessellated arc differ by less than this share
ACROSS = 0.5  # |cos| of the angle between an edge of an arc and the axis, at most


def _marked(m: int, ids: np.ndarray) -> np.ndarray:
    out = np.zeros(m, bool)
    out[ids] = True
    return out


def torus_circles(params: dict, P: np.ndarray, tol: float) -> int:
    """How many circles about the axis of a torus its vertices ``P`` lie on (``tol``: apart), as
    evidence for it: a fourth that follows from the other three by symmetry is not counted."""
    a = np.asarray(params["a"], float)
    q = P - np.asarray(params["c"], float)
    z = q @ a
    x = np.linalg.norm(q - np.outer(z, a), axis=1) - float(params["R"])
    t = np.sort(np.arctan2(z, x))
    gaps = np.diff(np.r_[t, t[0] + 2.0 * np.pi]) * float(params["r"])
    steps = np.flatnonzero(gaps > tol)
    if len(steps) == CIRCLES == 4:
        k = int(np.argmax(gaps[steps]))  # the way round outside the region
        one, mid, two = gaps[steps[(k + np.arange(1, 4)) % 4]]
        if abs(one - two) <= tol and abs(mid - one) > EVEN * one:
            return 3
    return max(len(steps), 1)


def arcs(table, tris: np.ndarray, inside: np.ndarray, a: np.ndarray, pairs_of) -> np.ndarray:
    """The rim edges of the triangles ``tris`` (``inside``) that run across the axis ``a``;
    ``pairs_of(triangles)``: their edges (``MeshCtx``)."""
    e = pairs_of(tris)
    i, j = table.tri[e].T
    e = e[inside[i] != inside[j]]
    return np.sort(e[np.abs(table.direction[e] @ a) < ACROSS])


def next_row(table, inside: np.ndarray, rim: np.ndarray, allowed: np.ndarray,
             pairs_of) -> np.ndarray:  # fmt: skip
    """The row of facets beyond the arcs ``rim`` of the triangles ``inside``, of the ``allowed``
    ones: those with an edge on the arcs, and those between two of them."""
    i, j = table.tri[rim].T
    first = np.unique(np.where(inside[i], j, i))
    first = first[allowed[first]]
    near = _marked(len(inside), first)
    e = pairs_of(first)
    i, j = table.tri[e].T
    e = (table.alpha[e] < SMOOTH) & (near[i] != near[j])
    other, n = np.unique(np.where(near[i[e]], j[e], i[e]), return_counts=True)
    other = other[(n > 1) & ~inside[other]]
    return np.unique(np.r_[first, other[allowed[other]]])


@dataclass(frozen=True, slots=True)
class _End:
    """What lies beyond one arc of a row."""

    row: int  # the row there (-1: facets of no known axis)
    turned: bool  # its axis is another one (or it has none)


class _Rows:
    """The rows of a mesh: the found ones, and those beside them that no face holds."""

    def __init__(self, V, T, table, rows: dict, free: np.ndarray, axis_of, pairs_of) -> None:
        self.V, self.T, self.table, self.axis_of = V, T, table, axis_of
        self.pairs_of = pairs_of
        self.free = free.copy()
        self.owner = np.full(len(T), -1)
        self.tris: dict[int, np.ndarray] = {}
        self.axis: dict[int, np.ndarray] = {}
        self.span: dict[int, float] = {}
        for k, (reg, a) in rows.items():
            self.add(k, reg, a)

    def add(self, k: int, reg: np.ndarray, a: np.ndarray) -> None:
        self.owner[reg] = k
        self.free[reg] = False
        self.tris[k], self.axis[k] = reg, a
        self.span[k] = float(np.ptp(self.V[np.unique(self.T[reg])] @ a))

    def end(self, k: int, side: float) -> _End | None:
        """``None``: the row ``k`` ends there (module notes)."""
        a, length, table = self.axis[k], self.span[k], self.table
        inside = _marked(len(self.T), self.tris[k])
        rim = arcs(table, self.tris[k], inside, a, self.pairs_of)
        c = self.V[np.unique(self.T[self.tris[k]])] @ a
        mid = table.midpoint[rim] @ a - 0.5 * (c.min() + c.max())
        rim = rim[side * mid > 0.25 * length]
        if not len(rim) or np.median(table.alpha[rim]) >= SMOOTH:
            return None
        i, j = table.tri[rim].T
        beyond = np.where(inside[i], j, i)
        owners, count = np.unique(self.owner[beyond], return_counts=True)
        n = int(owners[count.argmax()])  # of most of the arc
        if n < 0:
            if np.mean(self.free[beyond]) <= 0.5:
                return None  # a face of another kind
            row = next_row(table, inside, rim, self.free, self.pairs_of)
            b = self.axis_of(row)
            if b is not None and abs(a @ b) >= math.cos(COAXIAL):
                n = max(self.tris) + 1
                self.add(n, row, a)
            else:
                h = float(np.ptp(self.V[np.unique(self.T[row])] @ a))
                sharp = b is not None and abs(a @ b) < math.cos(SMOOTH)
                return None if sharp or length > LONGER * h else _End(-1, True)
        b, h = self.axis[n], self.span[n]
        if length > LONGER * h or abs(a @ b) < math.cos(SMOOTH):
            return None
        turned = abs(a @ b) < math.cos(COAXIAL)
        return None if not turned and h > LONGER * length else _End(n, turned)


def swept_rows(V, T, table, rows: dict[int, tuple[np.ndarray, np.ndarray]], free: np.ndarray,
               axis_of, pairs_of=None) -> set[int]:  # fmt: skip
    """The ``rows`` (``{face: (triangles, axis)}``: cylinders and cones of one row, tori of two)
    that are slices of a swept surface. ``free``: the triangles on no face;
    ``axis_of(triangles)``: the axis of the cylinder or cone through them, or ``None``;
    ``pairs_of(triangles)``: their edges (default: ``meshgraph.edges_of`` the table)."""
    if not rows:
        return set()
    pairs_of = pairs_of or edges_of(table.tri, len(T))
    every = _Rows(V, T, table, rows, free, axis_of, pairs_of)
    ends: dict[int, tuple[_End | None, _End | None]] = {}
    for _ in range(CHAIN):  # so many rows outwards from the found ones
        for k in [k for k in every.tris if k not in ends]:
            ends[k] = every.end(k, -1.0), every.end(k, 1.0)
    out = {k for k, (x, y) in ends.items()
           if x is not None and y is not None and (x.turned or y.turned)}  # fmt: skip
    todo = list(out)
    while todo:  # and the rows that carry on into one of these
        k = todo.pop()
        for n, es in ends.items():
            if n not in out and any(e is not None and e.row == k and e.turned for e in es):
                out.add(n)
                todo.append(n)
    return (out | _turned_profiles(ends)) & set(rows)


def _turned_profiles(ends: dict[int, tuple[_End | None, _End | None]]) -> set[int]:
    """Rows about one axis in chains of ``CHAIN`` or more."""
    out: set[int] = set()
    seen: set[int] = set()
    for k in ends:
        chain, todo = set(), [k]
        while todo:
            n = todo.pop()
            if n in chain or n in seen or n not in ends:
                continue
            chain.add(n)
            todo += [e.row for e in ends[n] if e is not None and e.row >= 0 and not e.turned]
        seen |= chain
        if len(chain) >= CHAIN:
            out |= chain
    return out


__all__ = ["CHAIN", "CIRCLES", "arcs", "next_row", "swept_rows", "torus_circles"]

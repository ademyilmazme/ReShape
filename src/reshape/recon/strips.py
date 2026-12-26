"""Strips: faces whose vertices say nothing about the profile across them (report 38).

The vertices of a flat strip between two rulings lie on two lines, and those of a band between two
rings of a turned part on two circles about one axis. Two lines beside each other are always in one
plane, two such circles always on one cone: however many vertices there are, they show where the
strip begins and where it ends, and not whether the part is straight in between.

One strip between two faces is taken for a chamfer (the mesh of a fillet of one strip is the same:
nothing can tell). Several beside each other are as well the chords of one round face, unless the
mesh speaks against it. It speaks for one, and then they do not vouch for themselves
(``Strips.doubtful``), where strips that turn the same way

* are on one circle, two or more beside each other, each on both of its sides (``_goes_on``). By
  chance one alone may be: a double chamfer of 15 and 45 degrees begins as an arc does;
* are three of one width that turn by the same angle: an even division;
* or are ``ROW`` or more of like width between which the classifier (``edges``) finds no crease: a
  curve that is no circle.

For the first two its word counts only where it had an arc to see (``_denied``): it finds one by
three edges in a row that turn alike between strips of much the same width, and calls every other
edge a crease, those of a short arc and of an uneven one too. Where an arc goes over into one that
turns back, the last chord of the one and the first of the other are one flat strip as wide as both
(``_turning_back``). The sides of an irregular polygon are on no circle.

An octagonal bar is on one, and is not told from a coarse pin. A hexagon's sides meet at corners
(``CORNER_DEG``), also with a draft and on a flat pyramid: the angle that counts is the one about
the axis of the row."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import fits as F
from .edges import SHARP
from .meshctx import COPLANAR_RAD
from .meshgraph import EdgeTable, members

#: From here on two strips meet at a corner. A hexagon's sides turn by 60 degrees, but in a drawing
#: or a mesh seldom exactly; the strips of a pin of seven by 51.
CORNER_DEG = 55.0
TURNED = ("cylinder", "cone")
LIKE = 2.0  # strips of one round face are at most this many times as wide as those beside them
EVEN = 1.03  # ... and this many times where a mesher divided an arc evenly
SAME_TURN = 1.1  # turns that differ by at most this factor are one
FIT = 1.05  # the turns of one circle per width: chords of up to ``CORNER_DEG`` differ by 4 %
ROW = 4  # like strips in a row without a crease that are no chamfers with a land between them
#: The classifier finds an arc by three edges in a row between strips that differ by at most this
#: factor in width (``edges.TAParams.width_ratio``); on one circle they then turn alike as well.
SEEN, ALIKE = 3, 1.5
#: A strip has two sides and two ends, each beside a few faces at most. A face with more neighbours
#: is none: the top of a plate with a thousand pockets is not measured against each of them.
NEIGHBOURS = 64


@dataclass(frozen=True, slots=True)
class Strips:
    """The regions that are ``doubtful``, how many narrow strips are taken for faces of their own,
    chamfers for the most part, and the rows of them that a round face would give as well, each with
    how far that face would be from them (mm)."""

    doubtful: frozenset[int]
    chamfers: int
    rounds: tuple[tuple[frozenset[int], float], ...] = ()


@dataclass(frozen=True, slots=True)
class _Side:
    """A line or circle of a region across which it goes over into the region ``to``."""

    to: int
    turn: float  # the angle between the two (rad), negative on a concave edge
    smooth: bool  # the classifier found no crease there
    off: np.ndarray  # how far each vertex of the region is from it
    width: float  # of the region, when its other vertices are on one line or circle, else inf


class _Regions:
    """What the test asks of the regions, each computed once."""

    def __init__(self, table: EdgeTable, labels: np.ndarray, fits: dict[int, tuple[str, dict]],
                 tol_mm: float) -> None:  # fmt: skip
        self.table, self.labels, self.fits, self.tol_mm = table, labels, fits, tol_mm
        self.tris = members(labels)
        self.points: dict[int, np.ndarray] = {}
        self.normal: dict[int, np.ndarray] = {}
        self.near: dict[int, float] = {}

    def kind(self, r: int) -> str:
        return self.fits[r][0] if r in self.fits else ""

    def vertices(self, r: int) -> np.ndarray:
        """The vertices of a region; also its normal, and how close to a line they are on it: as
        close as they are to its surface, which is exact or within the tolerance."""
        if r not in self.points:
            t = self.tris[r]
            P = self.table.vertices[np.unique(self.table.triangles[t])]
            n = self.table.tri_area[t] @ self.table.tri_normal[t]
            exact = F.EXACT_FRACTION * self.tol_mm
            off = float(np.abs(F.residuals(*self.fits[r], P)).max())
            self.points[r], self.normal[r] = P, n / max(float(np.linalg.norm(n)), 1e-300)
            self.near[r] = exact if off <= exact else self.tol_mm
        return self.points[r]

    def side(self, r: int, q: int, X: np.ndarray, turn: float, smooth: bool) -> _Side | None:
        """The side of ``r`` towards ``q`` with the common vertices ``X``; ``None`` when these are
        on no line (between planes) or circle (about the axis of a turned face)."""
        P = self.vertices(r)
        near, turned = self.near[r], [k for k in (r, q) if self.kind(k) in TURNED]
        if turned:
            g = self.fits[turned[0]][1]
            P, X = _profile(g, P), _profile(g, X)
            off, there = _from_point(P, X), _from_point(X, X)
        else:
            off, there = _from_line(P, X), _from_line(X, X)
        rest = P[off > near]
        if there.max() > near or not len(rest):
            return None
        apart = _from_point(rest, rest) if turned else _from_line(rest, rest)
        wide = float(off.max()) if apart.max() <= near else np.inf
        return _Side(q, turn, smooth, off, wide)


def _profile(g: dict, P: np.ndarray) -> np.ndarray:
    """Distance from the axis of a turned surface and place along it."""
    a = np.asarray(g["a"], float)
    r = P - np.asarray(g["p0"] if "p0" in g else g["apex"], float)
    z = r @ a
    return np.c_[np.linalg.norm(r - z[:, None] * a, axis=1), z]


def _from_point(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Distances of ``P`` from the mean of ``X``."""
    return np.linalg.norm(P - X.mean(axis=0), axis=1)


def _from_line(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Distances of ``P`` from the line through ``X``; from the point, when that is all it is."""
    c = X.mean(axis=0)
    d = X[int(np.argmax(np.linalg.norm(X - c, axis=1)))] - c
    long = float(np.linalg.norm(d))
    return np.linalg.norm(np.cross(P - c, d / long), axis=1) if long > 1e-12 else \
        np.linalg.norm(P - c, axis=1)  # fmt: skip


def _borders(table: EdgeTable, edge_label: np.ndarray, labels: np.ndarray
             ) -> Iterator[tuple[int, int, np.ndarray, bool]]:  # fmt: skip
    """The pairs of regions that meet at an angle below ``CORNER_DEG`` along at least half of their
    border, the edges of that part, and whether the classifier found no crease there. When it did
    so along the other half, only the edges without one count."""
    pair = np.sort(labels[table.tri], axis=1)
    e = np.flatnonzero((pair[:, 0] != pair[:, 1]) & (table.alpha > COPLANAR_RAD))
    if not len(e):
        return
    below = table.alpha[e] < np.radians(CORNER_DEG)
    smooth = below & (edge_label[e] != SHARP)
    both, of = np.unique(pair[e], axis=0, return_inverse=True)
    of = of.reshape(-1)
    long = np.bincount(of, table.length[e], len(both))
    open_, turns = (np.bincount(of, table.length[e] * x, len(both)) >= 0.5 * long
                    for x in (smooth, below))  # fmt: skip
    order = np.argsort(of, kind="stable")
    for k, part in enumerate(np.split(order, np.flatnonzero(np.diff(of[order])) + 1)):
        if turns[k]:
            use = smooth if open_[k] else below
            yield int(both[k, 0]), int(both[k, 1]), e[part[use[part]]], bool(open_[k])


def _about(n: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[float, float]:
    """The turns from one flat strip to the next and the one after about the axis that all three
    go round, by their normals: on a flat pyramid of four sides 90 degrees, whatever its slope."""
    axis = np.cross(n[1] - n[0], n[2] - n[1])
    axis /= max(float(np.linalg.norm(axis)), 1e-300)
    a, b, c = (x - (x @ axis) * axis for x in n)
    return tuple(float(np.arctan2(np.linalg.norm(np.cross(x, y)), x @ y))
                 for x, y in ((a, b), (b, c)))  # fmt: skip


def _bent(of: _Regions, sides: dict[int, list[_Side]]) -> dict[int, list[tuple[_Side, _Side]]]:
    """The strips that turn the same way on both of their sides, by less than a corner."""
    out: dict[int, list[tuple[_Side, _Side]]] = {}
    for r, found in sides.items():
        for i, j in combinations(found, 2):
            if (i.turn * j.turn <= 0.0 or not np.isfinite(i.width)
                    or (np.minimum(i.off, j.off) > of.near[r]).any()):  # fmt: skip
                continue
            if all(of.kind(k) == "plane" for k in (r, i.to, j.to)):
                for k in (i.to, j.to):
                    of.vertices(k)
                about = _about((of.normal[i.to], of.normal[r], of.normal[j.to]))
                if max(about) >= np.radians(CORNER_DEG):
                    continue
            out.setdefault(r, []).append((i, j))
    return out


def _turning_back(sides: dict[int, list[_Side]], wide: dict[tuple[int, int], float]
                  ) -> dict[tuple[int, int], float]:  # fmt: skip
    """The flat strips that are the last chord of one arc and the first of another that turns back:
    as wide as the strips on both sides together, which they meet at the same angle. How wide such
    a strip is as a chord beside each of the two."""
    out: dict[tuple[int, int], float] = {}
    for r, found in sides.items():
        for i, j in combinations(found, 2):
            chords = [wide.get((s.to, r), np.inf) for s in (i, j)]
            if (i.turn * j.turn < 0.0 and _factor(i.turn, j.turn) <= SAME_TURN
                    and _factor(sum(chords), float(i.off.max())) <= EVEN):  # fmt: skip
                out |= {(r, s.to): w for s, w in zip((i, j), chords, strict=True)}
    return out


def _goes_on(i: _Side, j: _Side, x: float, y: float) -> set[int]:
    """The strips beside one, ``x`` and ``y`` wide, into which the circle that it is a chord of goes
    on. A chord turns at its end by half of its own angle and half of the next one's, in proportion
    to both widths; where the arc goes over into a face, by half of its own. Empty when the turns on
    its two sides are not in one proportion."""
    ways: list[list[tuple[float, int | None]]] = []
    for s, beside in ((i, x), (j, y)):
        ways.append([(abs(s.turn) / i.width, None)])
        if _factor(i.width, beside) <= LIKE:
            ways[-1].append((abs(s.turn) / (i.width + beside), s.to))
    found = {r for (a, p), (b, q) in product(*ways) if _factor(a, b) <= FIT for r in (p, q)}
    return {r for r in found if r is not None}


def _denied(inside: list[tuple[int, _Side]]) -> bool:
    """Whether the classifier has seen the arc of the strips with these sides ``inside`` (the strip
    and its side towards another of them) and denied it: three edges or more that turn the same way
    between strips of much the same width, and each of them a crease to it."""
    for way in (1.0, -1.0):
        run = [(r, s) for r, s in inside if s.turn * way > 0.0]
        wide = [s.width for _r, s in run]
        if (len({frozenset((r, s.to)) for r, s in run}) >= SEEN and max(wide) <= ALIKE * min(wide)
                and not any(s.smooth for _r, s in run)):  # fmt: skip
            return True
    return False


def _factor(a: float, b: float) -> float:
    """By what factor the sizes of the two differ."""
    a, b = abs(a), abs(b)
    return max(a, b) / max(min(a, b), 1e-300)


def _sides(of: _Regions, edge_label: np.ndarray) -> dict[int, list[_Side]]:
    """The sides of the regions with a plane, cylinder or cone."""
    table, out = of.table, {}
    borders = list(_borders(table, edge_label, of.labels))
    beside_it = Counter(r for border in borders for r in border[:2])
    for r, q, e, smooth in borders:
        X = table.vertices[np.unique(table.edges[e])]
        w = table.length[e] / table.length[e].sum()
        turn = float((table.alpha[e] * table.sign[e]) @ w)
        for me, other in ((r, q), (q, r)):
            if of.kind(me) in ("plane", *TURNED) and beside_it[me] <= NEIGHBOURS:
                got = of.side(me, other, X, turn, smooth)
                if got is not None:
                    out.setdefault(me, []).append(got)
    return out


def find_strips(table: EdgeTable, edge_label: np.ndarray, labels: np.ndarray,
                fits: dict[int, tuple[str, dict]], tol_mm: float) -> Strips:  # fmt: skip
    """The strips among the regions with a plane, cylinder or cone (module docstring)."""
    of = _Regions(table, labels, fits, tol_mm)
    sides = _sides(of, edge_label)
    bent = _bent(of, sides)
    wide = {(r, s.to): s.width for r, found in sides.items() for s in found}
    back = _turning_back(sides, wide)
    wide |= back
    smooth = {r for r, both in bent.items() if any(i.smooth and j.smooth for i, j in both)}
    on: dict[int, set[int]] = {}  # the strips into which the arc of each goes on
    arcs: list[tuple[int, int]] = []
    row: list[tuple[int, int]] = []
    narrow: set[int] = set()
    for r, both in bent.items():
        for i, j in both:
            x, y = (wide.get((s.to, r), np.inf) for s in (i, j))  # how wide those beside it are
            on.setdefault(r, set()).update(_goes_on(i, j, x, y))
            apart = [_factor(i.width, k) for k in (x, y)]
            if max(apart) <= EVEN and _factor(i.turn, j.turn) <= SAME_TURN:
                arcs += [(r, i.to), (r, j.to)]
            if i.smooth and j.smooth:
                row += [(r, s.to) for s, a in zip((i, j), apart, strict=True)
                        if a <= LIKE and s.to in smooth]  # fmt: skip
            if i.width < max(x, y):
                narrow.add(r)
    arcs += [(r, q) for r, found in on.items() for q in found
             if r in on.get(q, ()) or (q, r) in back]  # fmt: skip
    doubtful: set[int] = set()
    for group in _rows(arcs):
        chords = group.union(*(on.get(r, ()) for r in group))
        if not _denied([(r, s) for r in chords for s in sides[r] if s.to in chords]):
            doubtful |= chords
    for group in _rows(row):
        if len(group) >= ROW:
            doubtful |= group
    return Strips(frozenset(doubtful), len(narrow - doubtful), _or_round(bent, wide, doubtful))


def _or_round(bent: dict[int, list[tuple[_Side, _Side]]], wide: dict[tuple[int, int], float],
              doubtful: set[int]) -> tuple[tuple[frozenset[int], float], ...]:  # fmt: skip
    """The rows of two strips or more beside each other that turn the same way and are taken for
    faces of their own, and how far a round face through their lines would be from them. One more
    than ``LIKE`` times as wide as those on both of its sides is a wall between two rounds.

    Such a face leaves a strip of width ``w`` by ``w tan(p / 4) / 2`` (a circle: its sagitta),
    ``p`` the angles at which it meets the strip at both ends together. At the end of the row it
    may go on into the face there: that is the whole turn. Between two strips it takes a share of
    the turn, half of it or more where the strip is the wider one."""
    beside: dict[int, set[int]] = {}
    off: dict[int, float] = {}
    for r, both in bent.items():
        for i, j in both if r not in doubtful else ():
            within = [s for s in (i, j) if s.to in bent and s.to not in doubtful]
            beyond = [s.width / wide.get((s.to, r), np.inf) for s in within]
            if len(within) == 2 and min(beyond) > LIKE:
                continue
            beside.setdefault(r, set()).update(s.to for s in within)
            share = {s.to: max(0.5, k / (1.0 + k)) for s, k in zip(within, beyond, strict=True)}
            turn = sum(abs(s.turn) * share.get(s.to, 1.0) for s in (i, j))
            off[r] = max(off.get(r, 0.0), 0.5 * i.width * float(np.tan(0.25 * turn)))
    rows = _rows([(r, q) for r, found in beside.items() for q in found if r in beside.get(q, ())])
    return tuple((frozenset(row), max(off[r] for r in row)) for row in rows)


def _rows(pairs: list[tuple[int, int]]) -> list[set[int]]:
    """The connected groups of the pairs."""
    if not pairs:
        return []
    ids, at = np.unique(np.array(pairs), return_inverse=True)
    a, b = at.reshape(-1, 2).T
    g: Any = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(ids), len(ids)))
    n, group = connected_components(g, directed=False)
    return [set(ids[group == k].tolist()) for k in range(n)]


__all__ = ["CORNER_DEG", "Strips", "find_strips"]

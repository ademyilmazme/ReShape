"""Where the closed edges round a closed freeform surface start (report 39), and where the seam of
one goes whose ends have corners (report 42).

The side of a tube is one B-spline surface closed on itself, between two closed edges with one
vertex each. ``ShapeFix_Face`` closes the face with a seam along the parameter line through the
vertex of one edge, and that line meets the other edge wherever it does. Both edges start at the
sharpest corner of the profile (a periodic curve loops there), so it met the other one a fraction of
a micrometre beside its vertex; sewing took the sliver for no edge at all, and with it went the
solid: eight of twelve elliptic cylinders. So the edges round one side start on one parameter line,
and the seam runs from vertex to vertex. A side with a crease along its seam (a sharp trailing edge)
has it there and nowhere else; on a smooth one the line goes through a corner that is there already
(where the side has more than one neighbour at an end), else through the sharpest turn of its
edges, and past the holes of the side: a seam through one cut its edge in three, on this face alone
(ABC 2562: the solid stayed open, and a face of 2483 facets was given up).

Where both ends have several edges each, the kernel takes the corner nearest to the line u = 0,
whatever else is on its line. On a passage wall of a turbine blade seven of thirteen slots were, and
its face had 0.03 mm^2 of 827. And where one end has corners, all of them may be on the lines of
holes: the blade's skin has ten slots along its trailing edge, and its end lay on it in 64 pieces.
The surface then begins somewhere else (``seam_vertices``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .foot import project_point
from .tangency import on_surfaces

Chain = tuple[int, ...]
SECANT_STEPS = 60
AT_POINT = 0.3  # a start closer to a point of the chain than this share of a step replaces it
ON_MM = 1e-6  # a point of a parameter line this close to the other surface is on it
CLEAR = 1e-3  # of the way round: how far a line passes a hole
ONE_LINE = 1e-6  # of the way round: corners of the two ends so close are on one line


def iso_point(fs, u: float, others: list, p0: np.ndarray) -> np.ndarray:
    """Point of the iso-parameter line ``u`` of the freeform surface ``fs`` on the surfaces
    ``others`` (one: the line meets it; none: the nearest line point), from ``p0``."""
    v = float(fs.closest(p0[None])[0][0, 1])
    if not others:
        return fs.evaluate(u, v)[0]

    def f(t):
        x = fs.evaluate(u, t)[0]
        q, n = project_point(others[0], x)
        return float(n @ (x - q)), x

    a, b = v, min(v + 1e-4, 1.0) if v < 1.0 else v - 1e-4
    fa, _x = f(a)
    fb, x = f(b)
    for _ in range(SECANT_STEPS):  # on the signed distance along the line
        if abs(fb) < 1e-12 or fb == fa:
            break
        c = min(max(b - fb * (b - a) / (fb - fa), 0.0), 1.0)
        a, fa = b, fb
        b = c
        fb, x = f(b)
    p = x
    if len(others) > 1:  # more than three faces meet: the corner closest to all of them
        p = on_surfaces(others, p)
    return p


def _turns(P: np.ndarray) -> np.ndarray:
    """Cosine of the turn at every point of a closed chain (its first point not repeated)."""
    t = np.roll(P, -1, axis=0) - P
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
    return (t * np.roll(t, 1, axis=0)).sum(axis=1)


def from_sharpest(q: np.ndarray) -> np.ndarray:
    """A closed chain of points from its sharpest turn."""
    return np.roll(q, -int(np.argmin(_turns(q))), axis=0)


def from_point(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """A closed chain of points from ``x``, a point of its curve that takes the place of the one
    next to it or goes between two of them."""
    ab = np.roll(q, -1, axis=0) - q
    long = np.linalg.norm(ab, axis=1)
    s = np.clip(((x - q) * ab).sum(axis=1) / np.maximum(long, 1e-300) ** 2, 0.0, 1.0)
    i = int(np.linalg.norm(q + s[:, None] * ab - x, axis=1).argmin())
    near = i if s[i] <= 0.5 else (i + 1) % len(q)
    if np.linalg.norm(q[near] - x) < AT_POINT * long.mean():
        return np.r_[x[None], np.roll(q, -near, axis=0)[1:]]
    return np.r_[x[None], np.roll(q, -(i + 1), axis=0)]


def _u(fs, p: np.ndarray) -> float:
    return float(fs.closest(p[None])[0][0, 0])


def _apart(u, v) -> np.ndarray:
    """Distance of parameters round the closed direction (its period is 1)."""
    return np.abs((np.asarray(u) - v + 0.5) % 1.0 - 0.5)


def _round(u: np.ndarray) -> np.ndarray:
    """From each of the parameters of a closed chain to the next: the short way round."""
    return (np.diff(u, append=u[0]) + 0.5) % 1.0 - 0.5


def _clear(u, holes: list[tuple[float, float]]) -> np.ndarray:
    """Which of the parameters ``u`` are in none of the ranges ``holes`` (first, length)."""
    out = np.ones(np.shape(u), bool)
    for first, size in holes:
        out &= (np.asarray(u) - first + CLEAR) % 1.0 > size + 2.0 * CLEAR
    return out


def _around(fs, P: np.ndarray, feet: dict[tuple[int, bytes], np.ndarray]) -> np.ndarray:
    """The parameters of the points ``P`` round ``fs`` (``feet``: those of earlier calls)."""
    key = id(fs), P.tobytes()
    if key not in feet:
        feet[key] = fs.closest(P)[0][:, 0]
    return feet[key]


def _closed_sides(fits: dict[int, tuple[str, dict]]) -> dict[int, Any]:
    return {r: g["surface"] for r, (k, g) in fits.items()
            if k == "bspline" and g["surface"].closed and g.get("u_range") is None}  # fmt: skip


def _ends_and_holes(V: np.ndarray, loops: list, fs, feet: dict) -> tuple[list, list]:
    """The borders of a side that go round it, ``(loop, points, their parameters)``, and the ranges
    ``(first, length)`` that the others take of the way round."""
    ends, holes = [], []
    for loop in loops:
        P = V[[v for chain, _ in loop for v in chain[:-1]]]
        u = _around(fs, P, feet)
        if len(P) > 3 and abs(_round(u).sum()) > 0.5:
            ends.append((loop, P, u))
        else:
            w = u[0] + np.r_[0.0, np.cumsum(_round(u)[:-1])]
            holes.append((float(w.min()), float(np.ptp(w))))
    return ends, holes


def _passed_twice(u: np.ndarray) -> list[tuple[float, float]]:
    """The ranges ``(first, length)`` in which a line meets a closed chain round a side more than
    once: there it goes back on its way (a notch in the end of a wall)."""
    step = _round(u)
    way = np.sign(step.sum())
    w = way * (u[0] + np.r_[0.0, np.cumsum(np.tile(step, 2))])  # (twice: it goes on at its start)
    far, back = np.maximum.accumulate(w), np.minimum.accumulate(w[::-1])[::-1]
    at = np.flatnonzero(far > back)
    out = []
    for run in np.split(at, np.flatnonzero(np.diff(at) > 1) + 1) if len(at) else ():
        lo, hi = float(back[run].min()), float(far[run].max())
        out.append((lo if way > 0 else -hi, hi - lo))
    return out


def _room(u: np.ndarray, ranges: list[tuple[float, float]]) -> np.ndarray:
    """How far each of the parameters ``u`` is from the nearest of ``ranges`` (negative: in it)."""
    out = np.full(np.shape(u), 0.5)
    for first, size in ranges:
        a = (np.asarray(u) - first) % 1.0
        out = np.minimum(out, np.where(a < size, -np.minimum(a, size - a),
                                       np.minimum(a - size, 1.0 - a)))  # fmt: skip
    return out


def seam_vertices(
    V: np.ndarray,
    loops: dict[int, list[list[tuple[list[int], int]]]],
    fits: dict[int, tuple[str, dict]],
    feet: dict[tuple[int, bytes], np.ndarray],
    earlier: dict[int, int],
) -> dict[int, tuple[int, float]]:
    """The smooth closed sides whose seam cannot be where the kernel puts it (module notes): the
    corner nearest to ``u = 0`` is on the line of a hole, or where an end goes back on its way; or
    one end is one closed edge, and every corner of the other is on the line of a hole.
    ``{region: (vertex, parameter)}``: the seam starts at this vertex of an end with corners, the
    one farthest round the side from all of these places and from the other corners; where corners
    of both ends are on one line, at such a pair (the kernel prefers them). None where there is no
    such line. ``loops``: as for ``rim_starts``, which starts the closed edge on this line;
    ``earlier``: the vertices of earlier calls by region, which stay while their line is free."""
    out: dict[int, tuple[int, float]] = {}
    for r, fs in _closed_sides(fits).items():
        if fs.closure != "periodic" or all(len(loop) == 1 for loop in loops[r]):
            continue
        ends, holes = _ends_and_holes(V, loops[r], fs, feet)
        whole = [len(loop) == 1 for loop, _P, _u in ends]  # (one edge: no corner of its own)
        if len(ends) != 2 or all(whole):
            continue
        names, corner, taken = [], [], list(holes)
        for loop, _P, u in ends:
            taken += _passed_twice(u)
            for chain, nb in loop:  # (every vertex is a corner beside facets)
                corner += [nb not in fits or i == 0 and len(loop) > 1
                           for i in range(len(chain) - 1)]  # fmt: skip
                names += chain[:-1]
        u, names = np.concatenate([u for _loop, _P, u in ends]), np.array(names)
        end = np.repeat([0, 1], [len(u) for _loop, _P, u in ends])
        at = np.flatnonzero(corner)
        own = at[_apart(u[at], 0.0).argmin()]
        good = _clear(u[at], holes).any() if any(whole) else _room(u[[own]], taken)[0] >= 0.0
        if good and r not in earlier:
            continue
        apart = _apart(u[at][:, None], u[at])
        pair = at[((apart < ONE_LINE) & (end[at][:, None] != end[at])).any(axis=1)]
        free = pair if len(pair) else np.flatnonzero(~np.array(whole)[end])
        room = _room(u[free], taken)
        for c in at.tolist():
            others = _apart(u[free], u[c]) > ONE_LINE if len(pair) else names[free] != names[c]
            room = np.minimum(room, np.where(others, _apart(u[free], u[c]), 0.5))
        best = int(np.lexsort((names[free], -room))[0])
        if (was := np.flatnonzero(names[free] == earlier.get(r, -1))).size and room[was[0]] > CLEAR:
            best = int(was[0])
        if room[best] > CLEAR:
            earlier[r] = int(names[free[best]])
            out[r] = earlier[r], float(u[free[best]])
    return out


def rim_starts(
    V: np.ndarray,
    loops: dict[int, list[list[tuple[list[int], int]]]],
    fits: dict[int, tuple[str, dict]],
    surf: dict[int, Any],
    corner: dict[int, np.ndarray],
    moved: Callable,
    feet: dict[tuple[int, bytes], np.ndarray] | None = None,
) -> dict[Chain, np.ndarray]:
    """The start points of the closed edges round closed freeform surfaces, by vertex chain
    (from either side). ``loops``: per region its borders as ``(chain, neighbour)`` segments;
    ``corner``: the vertices' places; ``moved(surf, regions, p)``: ``p`` on their surfaces;
    ``feet``: the parameters found by earlier calls (``tangency.Moved``)."""
    feet = {} if feet is None else feet
    sides = _closed_sides(fits)
    rims: dict[Chain, tuple[int, ...]] = {}  # closed edge -> its regions
    of: dict[int, list[Chain]] = {r: [] for r in sides}
    seeds: list[tuple[float, Chain, np.ndarray]] = []  # (sharpness, edge, start)
    line = {r: 0.0 for r, fs in sides.items() if fs.closure == "c0"}
    for r, fs in sides.items():
        ends, holes = _ends_and_holes(V, loops[r], fs, feet)
        sharp = None
        for loop, P, u in ends:
            (chain, nb), *more = loop
            if more or nb not in fits:
                continue
            key = min(tuple(chain), tuple(reversed(chain)))
            turn, past = _turns(P), _clear(u, holes)
            i = int(np.argmin(np.where(past, turn, 2.0) if past.any() else turn))
            seeds.append((float(turn[i]), key, P[i]))
            rims[key] = r, nb
            of[r].append(key)
            sharp = min(sharp or (2.0, 0.0), (float(turn[i]), float(u[i])))
        at = [_u(fs, corner[chain[0]]) for loop, _, _ in ends if len(loop) > 1 for chain, _ in loop]
        at = [u for u in at if _clear(u, holes)] or at
        if at and sharp is not None and r not in line:
            line[r] = min(at, key=lambda u, s=sharp[1]: float(_apart(u, s)))
    starts: dict[Chain, np.ndarray] = {}

    def along(r: int) -> None:
        """Start the edges of side ``r`` on its line, and go on across them."""
        todo = [r]
        while todo:
            r = todo.pop()
            for key in of[r]:
                if key in starts:
                    continue
                nb = next(q for q in rims[key] if q != r)
                P = V[list(key[:-1])]
                p = P[int(_apart(_around(sides[r], P, feet), line[r]).argmin())]
                x = iso_point(sides[r], line[r], [surf[nb]], p)
                step = np.linalg.norm(np.diff(P, axis=0), axis=1).max()
                if (np.linalg.norm(x - p) > 2.0 * step
                        or np.linalg.norm(project_point(surf[nb], x)[0] - x) > ON_MM):  # fmt: skip
                    continue  # the line does not meet the edge here: it starts by itself
                starts[key] = x
                if nb in sides and nb not in line:
                    line[nb] = _u(sides[nb], x)
                    todo.append(nb)

    for r in sorted(line):
        along(r)
    for _, key, p in sorted(seeds, key=lambda s: s[:2]):
        if key in starts:
            continue
        starts[key] = moved(surf, rims[key], p)
        for r in rims[key]:
            if r in sides and r not in line:
                line[r] = _u(sides[r], starts[key])
                along(r)
    return starts


__all__ = ["from_point", "from_sharpest", "iso_point", "rim_starts", "seam_vertices"]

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
(ABC 2562: the solid stayed open, and a face of 2483 facets was given up). The line of a tube that
opens into the side says nothing about that of the side: the skin of a turbine blade had its seam on
the line of such a hole, and with it across nine others, of which one to three stayed open.

Where both ends have several edges each, the kernel takes the corner nearest to the line u = 0,
whatever else is on its line. On a passage wall of a turbine blade seven of thirteen slots were, and
its face had 0.03 mm^2 of 827. And where one end has corners, all of them may be on the lines of
holes: the blade's skin has ten slots along its trailing edge, and its end lay on it in 64 pieces.
The surface then begins somewhere else (``seam_vertices``). So does a wall round an axis whose
corners next to the start are where an end goes back on its way: of a film hole of the blade, a
torus of 2.85 mm^2, the kernel cut off a splinter of 0.0009 mm^2 there and returned that. And so
does a side with a crease none of whose corners is at it: the kernel takes the nearest there too.

Two ends that touch in a vertex are one border (``touching_ends``). The kernel puts no seam between
borders with a common vertex: it made a face inside each of them, for two walls of film holes of
that blade, and 9500 facets were left there.

A wall round an axis, a drilled hole say, has its seam where one of its ends begins. If the other
begins elsewhere it is cut there, and both parts are inexact in small ways (``pieces``,
``buildface.state_gaps``); begun 0.00001 mm beside the line it left a splinter that the kernel took
for the whole rim. Between freeform walls the two ends therefore begin on one line of the hole
(``tube_lines``), as 194 holes and pins of that blade do."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from .foot import project_point
from .seam import half_plane, turns
from .tangency import on_surfaces

Chain = tuple[int, ...]
SECANT_STEPS = 60
AT_POINT = 0.3  # a start closer to a point of the chain than this share of a step replaces it
ON_MM = 1e-6  # a point of a parameter line this close to the other surface is on it
CLEAR = 1e-3  # of the way round: how far a line passes a hole
AT_CORNER = 1e-2  # ... and one from a corner round an axis, taken before one from any other vertex
ONE_LINE = 1e-6  # of the way round: corners of the two ends so close are on one line
TURNED = ("cylinder", "cone", "torus")  # surfaces that go round an axis, and have no pole there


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


def _ends_and_holes(V: np.ndarray, loops: list, around: Callable) -> tuple[list, list]:
    """The borders of a side that go round it, ``(loop, points, their parameters)``, and the ranges
    ``(first, length)`` that the others take of the way round. ``around``: the parameters of points
    round the side."""
    ends, holes = [], []
    for loop in loops:
        P = V[[v for chain, _ in loop for v in chain[:-1]]]
        u = around(P)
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


def _next_to_start(u: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Which of the places ``u`` round an axis the kernel puts the seam at: the nearest to the
    middle of the largest gap between all ``corners`` (``seam.seam_direction``). That is as near to
    the two beside it, and either may be taken."""
    s = np.sort(corners)
    gap = np.diff(s, append=s[0] + 1.0)
    far = _apart(u, s[gap.argmax()] + 0.5 * gap.max())
    return np.flatnonzero(far <= far.min() + CLEAR)


def touching_ends(
    V: np.ndarray,
    loops: dict[int, list[list[tuple[list[int], int]]]],
    fits: dict[int, tuple[str, dict]],
    feet: dict[tuple[int, bytes], np.ndarray],
) -> dict[int, tuple[int, float]]:
    """The walls that go round a closed surface (a freeform one, a cylinder, a cone or a torus) and
    whose two ends touch in a vertex: ``{region: (vertex, its parameter)}``. Round the one end from
    there and back along the other is one border (``one_border``), and where the surface begins at
    the vertex as well, the face has no seam. ``loops`` and ``feet``: as for ``rim_starts``."""
    out, sides = {}, _closed_sides(fits)
    for r, (kind, g) in fits.items():
        n = Counter(v for loop in loops[r] for chain, _nb in loop for v in chain[:-1])
        if len(loops[r]) < 2 or max(n.values()) < 2 or r not in sides and kind not in TURNED:
            continue
        around = partial(_around, sides[r], feet=feet) if r in sides else partial(turns, kind, g)
        ends, _holes = _ends_and_holes(V, loops[r], around)
        if len(ends) == 2:
            a, b = ([v for chain, _nb in loop for v in chain[:-1]] for loop, _P, _u in ends)
            if len(both := set(a) & set(b)) == 1:
                v = both.pop()
                out[r] = v, float(ends[0][2][a.index(v)])
    return out


def one_border(loops: list[list[tuple[list[int], int]]], v: int) -> list:
    """The two borders of ``loops`` that pass the vertex ``v``, where chains of both begin, as one
    from there, then the others."""
    out, others = [], []
    for loop in loops:
        at = next((i for i, (chain, _nb) in enumerate(loop) if chain[0] == v), None)
        if at is None:
            others.append(loop)
        else:
            out += loop[at:] + loop[:at]
    return [out, *others]


def seam_vertices(
    V: np.ndarray,
    loops: dict[int, list[list[tuple[list[int], int]]]],
    fits: dict[int, tuple[str, dict]],
    feet: dict[tuple[int, bytes], np.ndarray],
    earlier: dict[int, int],
) -> dict[int, tuple[int, float]]:
    """The closed sides whose seam cannot be where the kernel puts it (module notes): the corner
    nearest to ``u = 0`` is on the line of a hole, or where an end goes back on its way; or, of a
    smooth one, one end is one closed edge, and every corner of the other is on the line of a hole.
    Of the walls round an axis those with corners at both ends, for the first two reasons.
    ``{region: (vertex, parameter)}``: the seam starts at this vertex of an end with corners, the
    one farthest round the side from all of these places and from the other corners (round an axis a
    corner, if one is far enough); where corners of both ends are on one line, at such a pair (the
    kernel prefers them). None where there is no such line. ``loops``: as for ``rim_starts``, which
    starts the closed edge on this line; ``earlier``: the vertices of earlier calls by region, which
    stay while their line is free."""
    out: dict[int, tuple[int, float]] = {}
    sides = _closed_sides(fits)
    for r, (kind, g) in fits.items():
        if (r not in sides and (kind not in TURNED or len(loops[r]) < 2)
                or all(len(loop) == 1 for loop in loops[r])):  # fmt: skip
            continue
        smooth = r in sides and sides[r].closure == "periodic"
        around = partial(_around, sides[r], feet=feet) if r in sides else partial(turns, kind, g)
        ends, holes = _ends_and_holes(V, loops[r], around)
        whole = [len(loop) == 1 for loop, _P, _u in ends]  # (one edge: no corner of its own)
        if len(ends) != 2 or (all if smooth else any)(whole):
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
        if r in sides:
            own = at[_apart(u[at], 0.0).argmin()]
            good = (_clear(u[at], holes).any() if any(whole)
                    else _room(u[[own]], taken)[0] > ONE_LINE
                    or not smooth and _apart(u[own], 0.0) <= CLEAR)  # fmt: skip
        else:
            first = around(V[[chain[0] for loop in loops[r] for chain, _nb in loop]])
            good = _room(u[at[_next_to_start(u[at], first)]], taken).min() > ONE_LINE
        if good and r not in earlier:
            continue
        apart = _apart(u[at][:, None], u[at])
        pair = at[((apart < ONE_LINE) & (end[at][:, None] != end[at])).any(axis=1)]
        free = pair if len(pair) else np.flatnonzero(~np.array(whole)[end])
        room = _room(u[free], taken)
        for c in at.tolist():
            others = _apart(u[free], u[c]) > ONE_LINE if len(pair) else names[free] != names[c]
            room = np.minimum(room, np.where(others, _apart(u[free], u[c]), 0.5))
        # (an edge is cut for another vertex)
        first = room + (np.array(corner)[free] & (room > AT_CORNER) if r not in sides else 0.0)
        best = int(np.lexsort((names[free], -first))[0])
        if (was := np.flatnonzero(names[free] == earlier.get(r, -1))).size and room[was[0]] > CLEAR:
            best = int(was[0])
        if room[best] > CLEAR:
            earlier[r] = int(names[free[best]])
            out[r] = earlier[r], float(u[free[best]])
    return out


@dataclass(frozen=True, slots=True)
class TubeLine:
    """A line along a wall round an axis: ``at`` is its place round it (``seam.turns``)."""

    kind: str
    g: dict
    at: float

    def start(self, q: np.ndarray, place: list) -> np.ndarray | None:
        """Where the closed chain of points ``q`` crosses the line, on the surfaces ``place`` that
        the chain's own points were moved to; ``None`` where it does not cross it once."""
        d = (turns(self.kind, self.g, q) - self.at + 0.5) % 1.0 - 0.5
        ahead = np.roll(d, -1)
        over = np.flatnonzero((d <= 0.0) != (ahead <= 0.0))
        over = over[np.abs(d - ahead)[over] < 0.5]  # (not on the other side of the axis)
        if len(over) != 1:
            return None
        i, j = int(over[0]), (int(over[0]) + 1) % len(q)
        y = q[i] + d[i] / (d[i] - d[j]) * (q[j] - q[i])
        x = on_surfaces([*place, half_plane(self.kind, self.g, self.at)], y)
        return x if np.linalg.norm(x - y) <= np.linalg.norm(q[j] - q[i]) else None


def tube_lines(
    V: np.ndarray,
    loops: dict[int, list[list[tuple[list[int], int]]]],
    fits: dict[int, tuple[str, dict]],
    corner: dict[int, np.ndarray],
    starts: dict[Chain, np.ndarray],
) -> dict[Chain, TubeLine]:
    """For the walls round an axis that end in one closed edge on both sides: the line on which an
    end at a freeform wall begins. It is that of the other end where this has its start already (one
    of ``starts``; between two other surfaces its first vertex, at ``corner``), else the one through
    the sharpest turn of both ends that passes the holes of the wall."""
    out: dict[Chain, TubeLine] = {}
    for r, (kind, g) in fits.items():
        if kind not in TURNED or len(loops[r]) < 2:
            continue
        ends, holes = _ends_and_holes(V, loops[r], partial(turns, kind, g))
        if len(ends) != 2 or any(len(loop) > 1 or loop[0][1] not in fits for loop, _P, _u in ends):
            continue
        free, given, sharp = [], [], []
        for loop, P, u in ends:
            chain, nb = loop[0]
            key = min(tuple(chain), tuple(reversed(chain)))
            begun = starts.get(key) if fits[nb][0] == "bspline" else corner[key[0]]
            if begun is not None:
                given.append(float(turns(kind, g, begun[None])[0]))
                continue
            free.append(key)
            turn, past = _turns(P), _clear(u, holes)
            i = int(np.argmin(np.where(past, turn, 2.0) if past.any() else turn))
            sharp.append((float(turn[i]), float(u[i])))
        at = given[0] if given else min(sharp)[1]
        if len(given) < 2 and np.isfinite(at):
            out |= {key: TubeLine(kind, g, at) for key in free}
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
        ends, holes = _ends_and_holes(V, loops[r], partial(_around, fs, feet=feet))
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
        """Start the edges of side ``r`` on its line, and go on across them to the sides that end
        there too."""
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
                if nb in sides and nb not in line and key in of[nb]:
                    line[nb] = _u(sides[nb], x)
                    todo.append(nb)

    for r in sorted(line):
        along(r)
    for _, key, p in sorted(seeds, key=lambda s: s[:2]):
        if key in starts:
            continue
        starts[key] = moved(surf, rims[key], p)
        for r in rims[key]:
            if r in sides and r not in line and key in of[r]:
                line[r] = _u(sides[r], starts[key])
                along(r)
    return starts


__all__ = ["TubeLine", "from_point", "from_sharpest", "iso_point", "one_border", "rim_starts",
           "seam_vertices", "touching_ends", "tube_lines"]  # fmt: skip

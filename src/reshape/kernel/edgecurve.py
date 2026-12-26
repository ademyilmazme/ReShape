"""The curve of an edge between two fitted surfaces (report 37).

The curve interpolates points that lie on both surfaces, the vertices of the mesh boundary moved
onto them. It is exact at these points only. Where the mesh is coarse for the radius of the edge
(the trailing edge of a vane, a bore of twelve segments) it leaves the surfaces in between: by up
to 0.031 mm on the NASA vanes, with 0.0016 mm as the edge's tolerance, because OpenCascade measures
that at a few points only. The two faces then cross beside their edge, outside its tolerance.

So the curve is measured between its points, and points are added, each moved onto both surfaces,
until it stays within ``EDGE_FIT_MM`` of them.

Not where the surfaces cross at a small angle ``a`` (a sharp trailing edge): an error ``e`` of a fit
moves their intersection by ``e / sin(a)``, away from the part, and only at the mesh vertices do the
points hold it. Followed exactly, the edges between an aerofoil's two sides (15 to 50 degrees) left
the true shape by 0.19 mm instead of 0.07 mm. An analytic surface has no waves between the
vertices: its limit is lower, and beside a freeform one the edge stays on it (``firm``) while the
freeform face is made to follow the edge (``recon.follow``, report 39).

For that the best curve there is has to be found, wherever the freeform surface lies
(``measured_curve``). The vertices of an exact mesh lie on the part's own edge, so it goes through
them. Between two of them there are two guesses: the interpolation, and the intersection moved
sideways to meet the vertices. Which one is right can be told from the vertices. The first term
that a cubic leaves out is the fourth divided difference of the vertices around it (a lower one
where there are fewer than five) times the distances from the four nearest; the interpolation may
be off by as much (``_doubt``). Where the intersection is farther from it than that, it is the
intersection that is wrong: the edges of an aerofoil's two sides, straight to 1e-5 mm in the mesh,
were 0.13 mm off. And neither may leave the chord by more than the chords of the mesh leave its
surface: with three vertices on 78 mm (ABC 1349) an interpolation is anything (0.79 mm off), the
intersection is not (0.18 mm).

Where two surfaces run beside each other there is no intersection to be found. Two blends 0.01 mm
apart are nearest to each other anywhere in a strip, and every point that is added lies somewhere
else in it: an edge of SimJEB 205 wandered by up to 0.4 mm and crossed itself, and the kernel cut
the loops out of its trimming curve. Points on an intersection that is there come to rest: in 360
segments of 21 parts the fourth round moved none by more than 0.0016 mm. Where they do not, the
edge is the interpolation. Between two analytic surfaces that runs midway between them
(``_Between``): as near to both as it can be, and no point of it moves along them. The same is
done where the vertices are kept but a point between them would go more than a quarter of the
way to the next one: a cylinder and a torus of one radius, parallel to 0.02 degrees, are on one
line anywhere, and where their edge turned a corner the curve had been left 0.043 mm off both.

An analytic surface that only stands in for a face of the part does not hold the vertices either.
The curve through them went to that surface between any two and came back, 0.04 mm each way over
steps of 0.1 mm, and crossed itself (two of three edges of a plane for a piece of a blade's shank).
So it keeps the distance from a firm surface that the vertices have (``_Beside``).

A large mesh has more vertices on its borders than an edge has use for. A cubic through those that
the shape of the chain needs (``borders.needed``) is not the chain: from a dense row of them to a
long straight piece, or round a corner, it swings out, by 0.33 mm on that blade, and a face 0.4 mm
wide between two such edges had not the area of its region. So points of the chain are put back
where the cubic leaves it (``through``)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.TColStd import TColStd_HArray1OfReal

from .borders import needed
from .foot import project_point

EDGE_FIT_MM = 1e-4  # a fifth of the narrowest band beside an edge (``sharedband.TIGHT_MM``)
AT = (0.25, 0.5, 0.75)  # where the curve is measured between two points
ROUNDS = 8
MAX_POINTS = 4000
SHALLOW_DEG = 30.0  # surfaces that cross at less than this keep to the mesh vertices
SHALLOW_FREE_DEG = 60.0  # the same where one of them is a B-spline
PARALLEL_DEG = 1.0  # at a point found as the one where they are tangent
MIN_STEP_MM = 0.005  # points closer than this are not parted any further
SWUNG = 4.0  # a curve this many times farther from the surfaces than its chord says nothing: beside
#              a short step that goes another way a long span swings out
ORDER = 4  # of the first term that a cubic through the vertices leaves out
WANDERS_MM = 2e-3  # points of the fourth and later rounds farther than this from the curve, and
RESTS = 0.5  # than this share of what those of the two rounds before were, are on no intersection


def _interpolated(q: np.ndarray, periodic: bool):
    """Cubic spline through ``q`` by chord length, and the parameters of the points (of a
    periodic curve the end of the period as well); ``None`` when OpenCascade refuses."""
    loop = np.r_[q, q[:1]] if periodic else q
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
    pts, par = TColgp_HArray1OfPnt(1, len(q)), TColStd_HArray1OfReal(1, len(t))
    for i, p in enumerate(q):
        pts.SetValue(i + 1, gp_Pnt(*map(float, p)))
    for i, x in enumerate(t):
        par.SetValue(i + 1, float(x))
    try:
        itp = GeomAPI_Interpolate(pts, par, periodic, 1e-9)
        itp.Perform()
        return (itp.Curve(), t) if itp.IsDone() else None
    except (RuntimeError, IndexError):  # Standard_OutOfRange is an IndexError
        return None


def through(X: np.ndarray, room: float) -> np.ndarray:
    """Points of the chain ``X`` through which the interpolation stays within twice ``room`` of the
    chain (``room``: how far its own segments leave the edge): those that its shape needs, and where
    that is not enough more of them, or points of its long segments (module notes)."""
    if room <= 0.0 or len(X) < 3:
        return X
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]

    def chain(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(x, s, c) for c in X.T])

    at, p, d = s[needed(X, room)], gp_Pnt(), gp_Vec()
    for _ in range(2 * ROUNDS):
        found = _interpolated(chain(at), False)
        if found is None:
            return X
        (c, t), step = found, np.diff(at)
        told = np.unique(np.r_[s, (at[:-1, None] + step[:, None] * AT).ravel()])
        k = np.minimum(np.searchsorted(at, told, side="right") - 1, len(step) - 1)
        off = np.empty(len(told))
        for i, (u, x) in enumerate(zip((t[k] + (told - at[k]) / step[k] * np.diff(t)[k]).tolist(),
                                       chain(told), strict=True)):  # fmt: skip
            c.D1(u, p, d)
            by, way = np.array(p.Coord()) - x, np.array(d.Coord())
            off[i] = np.linalg.norm(by - (by @ way) / max(float(way @ way), 1e-300) * way)
        off[step[k] <= 2.0 * MIN_STEP_MM] = 0.0
        first = np.lexsort((-off, k))  # (of each segment the point that is farthest off)
        first = first[np.diff(k[first], prepend=-1) > 0]
        more = told[first[off[first] > 2.0 * room]]
        if not len(more):
            break
        at = np.union1d(at, more)
    return chain(at)


def _off(surfs, p: np.ndarray) -> float:
    """Distance of ``p`` from the surface that is farther from it."""
    return max(float(np.linalg.norm(project_point(s, p)[0] - p)) for s in surfs)


def _shallow(surfs, p: np.ndarray, limit_deg: float, touch: bool = True) -> bool:
    """Do the surfaces cross at ``p``, a point of both, at less than ``limit_deg``? Not where they
    are tangent (``touch``): that edge is where they are parallel, as well determined as any."""
    n1, n2 = (project_point(s, p)[1] for s in surfs)
    c, along = abs(float(n1 @ n2)), np.cos(np.radians(PARALLEL_DEG))
    return c > np.cos(np.radians(limit_deg)) and not (touch and c >= along)


class _Between:
    """The points midway between two surfaces, or as far beside the middle as the points ``q`` of an
    edge are: ``at(p, x)`` is that near ``p``, at the station ``x`` (``q[i]`` is at ``i``). It is
    found by a move across both surfaces and none along them, also where they say nothing about
    where the edge is."""

    def __init__(self, surfs: tuple, q: np.ndarray) -> None:
        self.surfs = surfs
        n1, n2 = (project_point(s, q[len(q) // 2])[1] for s in surfs)
        self.side = 1.0 if n1 @ n2 >= 0 else -1.0
        self.beside = [self._off(p)[0] for p in q]

    def _off(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        """The sum of the signed distances, zero midway, and its gradient."""
        (f1, n1), (f2, n2) = (project_point(s, p) for s in self.surfs)
        return float((p - f1) @ n1 + self.side * ((p - f2) @ n2)), n1 + self.side * n2

    def at(self, p: np.ndarray, x: float) -> np.ndarray:
        i = min(int(x), len(self.beside) - 2)
        want = (i + 1 - x) * self.beside[i] + (x - i) * self.beside[i + 1]
        for _ in range(3):
            off, across = self._off(p)
            if across @ across < 0.1:  # they face each other the other way round here
                break
            p = p - (off - want) / (across @ across) * across
        return p


class _Beside:
    """The points as far from one surface as the points ``q`` of an edge are, which may not be on
    it: ``at(p, x)`` is that near ``p``, at the station ``x`` (``q[i]`` is at ``i``)."""

    def __init__(self, surf, q: np.ndarray) -> None:
        self.surf = surf
        feet = [project_point(surf, p) for p in q]
        off = np.array([(p - f) @ n for p, (f, n) in zip(q, feet, strict=True)])
        self.beside = np.where(np.abs(off) > EDGE_FIT_MM, off, 0.0)

    def at(self, p: np.ndarray, x: float) -> np.ndarray:
        i = min(int(x), len(self.beside) - 2)
        foot, n = project_point(self.surf, p)
        return foot + ((i + 1 - x) * self.beside[i] + (x - i) * self.beside[i + 1]) * n


def edge_curve(
    q: np.ndarray,
    periodic: bool,
    surfs,
    moved: Callable[[np.ndarray], np.ndarray] | None,
    *,
    free: bool = False,
    firm: tuple = (),
):
    """The curve through ``q`` (points on ``surfs``, in order) that also follows the surfaces
    between them; ``moved(p)``: ``p`` moved onto both (``None``: only ``q`` is asked for). The best
    one found when the limit is not reached, ``None`` when not even ``q`` can be interpolated. An
    end that is not on the surfaces itself (a corner of four faces) allows twice that beside it.
    ``free``: one of the surfaces is a B-spline; ``firm``: the one the edge stays on where they
    cross at a small angle."""
    q = np.asarray(q, float)
    found = _interpolated(q, periodic)
    if found is None or moved is None:
        return found and found[0]

    def off(points) -> np.ndarray:
        """Distances of points from the farther of the surfaces, and from the firm one."""
        return np.array([(_off(surfs, p), _off(firm, p) if firm else 0.0) for p in points])

    best, at = (np.inf, found[0]), off(q)
    between, loop = None, np.r_[q, q[:1]] if periodic else q
    station = np.arange(len(loop), dtype=float)
    for _ in range(ROUNDS):
        c, t = found
        ends = np.r_[at, at[:1]] if periodic else at
        allowed = np.maximum(EDGE_FIT_MM, 2.0 * np.maximum(ends[:-1], ends[1:]))
        n = len(t) - 1
        X = np.array([c.Value(float((1.0 - a) * t[i] + a * t[i + 1])).Coord()
                      for i in range(n) for a in AT])  # fmt: skip
        miss = off(X).reshape(n, len(AT), 2).max(axis=1) / allowed
        X, over, onto = X.reshape(n, len(AT), 3), miss[:, 0], {}
        for i in np.flatnonzero(over > 1.0).tolist():  # where the edge goes between its points
            x, chord = X[i, len(AT) // 2], 0.5 * (q[i] + q[(i + 1) % len(q)])
            if SWUNG * off([chord])[0, 0] < miss[i, 0] * allowed[i, 0]:
                x = chord
            p = moved(x)
            if np.linalg.norm(p - x) >= 0.25 * (t[i + 1] - t[i]):
                if free or not _shallow(surfs, x, PARALLEL_DEG, touch=False):
                    continue
                between = between or _Between(surfs, loop)
                p = between.at(x, 0.5 * (station[i] + station[i + 1]))
            if _shallow(surfs, p, SHALLOW_FREE_DEG if free else SHALLOW_DEG):
                over[i] = miss[i, 1]
                p = project_point(firm[0], x)[0] if firm else p
            onto[i] = p
        if over.max() < best[0]:
            best = (float(over.max()), c)
        near = {i + 1: onto[i] for i in np.flatnonzero(over > 1.0).tolist()
                if i in onto and t[i + 1] - t[i] > 2.0 * MIN_STEP_MM}  # fmt: skip
        if not near or len(q) + len(near) > MAX_POINTS:
            break
        where, new = list(near), np.array(list(near.values()))
        q, at = np.insert(q, where, new, axis=0), np.insert(at, where, off(new), axis=0)
        station = np.insert(station, where, [0.5 * (station[k - 1] + station[k]) for k in where])
        found = _interpolated(q, periodic)
        if found is None:
            break
    return best[1]


def _doubt(q: np.ndarray, sagitta_mm: float) -> np.ndarray:
    """Per segment of the chain ``q``: how far its interpolation may be off (module notes)."""
    n = len(q)
    if n == 2:
        return np.array([sagitta_mm])
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    order, d = min(n - 1, ORDER), q
    for k in range(1, order + 1):  # d[i]: the divided difference of points i to i + k
        d = np.diff(d, axis=0) / (t[k:] - t[:-k])[:, None]
    size, out = np.linalg.norm(d, axis=1), np.empty(n - 1)
    for i in range(n - 1):  # the largest of the windows that hold both ends of the segment
        near = np.sort(np.abs(t - 0.5 * (t[i] + t[i + 1])))[:order]
        out[i] = size[max(0, i + 1 - order) : i + 1].max() * np.prod(near)
    return out


def measured_curve(
    q: np.ndarray,
    surfs,
    moved: Callable[[np.ndarray], np.ndarray],
    firm: tuple,
    sagitta_mm: float,
    alone: frozenset[int] = frozenset(),
):
    """The curve through ``q``, points of the part's own edge between two surfaces that do not
    both say where it is (``tangency.Moved.placing``). ``moved(p)``: ``p`` moved onto both;
    ``firm``: the analytic ones, if there are any: the curve stays on them, or as far from them as
    ``q`` is. ``sagitta_mm``: how far
    the chords of the mesh leave its surface; ``alone``: segments of ``q`` where the surfaces have
    no curve (module notes). ``None`` when ``q`` cannot be interpolated."""
    q = first = np.asarray(q, float)
    found = _interpolated(q, False)
    if found is None:
        return None
    n, best = len(q), found[0]
    wide: list[np.ndarray] = []  # per round: how far the points of each segment were from the curve
    miss = q - np.array([moved(p) for p in q])
    doubt, station = _doubt(q, sagitta_mm), np.arange(n, dtype=float)
    cross, limit = np.zeros(n - 1, bool), 2.0 * sagitta_mm
    beside = _Between(firm, q) if len(firm) > 1 else _Beside(firm[0], q) if firm else None

    def on_firm(p: np.ndarray, x: float) -> np.ndarray:
        return beside.at(p, x) if beside else p

    for round_ in range(ROUNDS):
        c, t = found
        wide.append(np.zeros(n - 1))
        new: dict[int, tuple[np.ndarray, float]] = {}
        for k in range(len(t) - 1):
            i, at = min(int(station[k]), n - 2), 0.5 * (station[k] + station[k + 1])
            step = t[k + 1] - t[k]
            if step <= 2.0 * MIN_STEP_MM or (round_ and not cross[i] and not firm):
                continue
            x = np.array(c.Value(float(0.5 * (t[k] + t[k + 1]))).Coord())
            if round_ == 0 or cross[i]:  # from the chord: it is as near the edge as the mesh is
                chord = 0.5 * (q[k] + q[k + 1])
                on = moved(chord)
                p = on_firm(on + (i + 1 - at) * miss[i] + (at - i) * miss[i + 1], at)
                along = (q[k + 1] - q[k]) / max(np.linalg.norm(q[k + 1] - q[k]), 1e-300)
                off = (p - x) - ((p - x) @ along) * along
                far = float(np.linalg.norm(off))
            if round_ == 0:
                bent = np.linalg.norm(x - chord) > limit >= np.linalg.norm(p - chord)
                cross[i] = (i not in alone and (bent or far <= doubt[i])
                            and np.linalg.norm(p - chord) < 0.25 * step
                            and not _shallow(surfs, on, SHALLOW_DEG, len(firm) < 2))  # fmt: skip
            if not cross[i]:
                p = on_firm(x, at)
                far = float(np.linalg.norm(p - x))
            else:
                wide[-1][i] = max(wide[-1][i], far)
            if far > EDGE_FIT_MM:
                new[k + 1] = p, at
        if len(wide) > 3:
            most = np.maximum(WANDERS_MM, RESTS * np.maximum(wide[-2], wide[-3]))
            if (restless := np.flatnonzero(wide[-1] > most)).size:
                return measured_curve(first, surfs, moved, firm, sagitta_mm,
                                      alone | set(restless.tolist()))  # fmt: skip
        if not new or len(q) + len(new) > MAX_POINTS:
            break
        where = list(new)
        q = np.insert(q, where, np.array([p for p, _ in new.values()]), axis=0)
        station = np.insert(station, where, [at for _, at in new.values()])
        found = _interpolated(q, False)
        if found is None:
            break
        best = found[0]
    return best


__all__ = ["EDGE_FIT_MM", "edge_curve", "measured_curve", "through"]

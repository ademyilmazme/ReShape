"""Turned and extruded freeform faces (report 39, priority 4).

Most freeform faces of a mechanical part are no free surfaces: a profile curve was turned about an
axis or moved along a line (counted: 203 of 225 B-spline faces of 300 Fusion parts, two in five of
those of 300 ABC parts). A B-spline fitted to the vertices of such a face is free between them,
whatever its net: over the long triangles between the letters on a turned body it lay up to 1.05 mm
beside it (ABC 2562, coarse), and folded there so that no trimming curve could follow its edges.

A mesh shows that a face is swept. The normals of a turned one all meet its axis, those of an
extruded one are all perpendicular to its direction, and all of its vertices are on one plane
curve, as closely as they are on any face of the part. Then only the profile is fitted:

1. **Axis or direction** from the facets' normals (linear least squares), improved with the
   profile by Gauss-Newton on the vertices' distances from it: a change of the axis that the
   profile can take up itself is none.
2. **Order** of the vertices along the profile: how far an edge of the mesh leads along it is known
   from the triangle's own normal; the sums over the mesh are fitted by least squares, and are a
   multiple of the perimeter round a closed one. Feet on the fitted curve take their place.
3. **Profile**: a smoothing cubic spline (as few knots as hold the vertices, ``profiles``),
   continued straight beyond its ends (not beyond one on the axis: the pole of a nose or a
   dome), closed at a corner or smoothly.
4. **Surface**: profile times line, or profile times a circle that a cubic spline follows to
   1e-6 of its radius: a bicubic B-spline as any other here, exact along its rulings.

It is taken only where the vertices are on it within ``BAND`` of the tolerance and there are more of
them than it needs (``SPARE``): on a mesh with noise none is found, and the free fit stands. A wall
that misses a swept one by about as much gives a profile with loops (``profiles.wavy``; three walls
of a turbine blade, one of them with 300 knots); it is fitted ``LOOSER`` once, and that profile is
taken if it has none (report 42)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import BSpline, make_interp_spline
from scipy.sparse.csgraph import breadth_first_order

from . import profiles, workclock
from .bsurface import C0, DEGREE, EXTRUDED, PERIODIC, TURNED, FreeformSurface
from .freeform import MARGIN, FreeformResult
from .meshctx import middles

BAND = 0.02  # of the fit tolerance: how close the vertices of a swept face are to it,
LOOSER = 5.0  # and how many times that where the profile is wavy,
WAVE = 10.0  # over this many times that
SPARE = 8  # vertices more than the profile and its axis need
SLACK = 0.2  # a normal may be this far (sine, or share of the region's size) from fitting in,
MOST = 0.9  # and this share of them (by area) must fit
REWEIGHTED = 6
ROUGH = 3e-3  # of the size: what the first round's profile may be off,
FINER = 1.0 / 3.0  # and of what it was off, the next one's: the order of the vertices along it is
ROUNDS = 14  # as good as the profile of the round before
CORNER_AT = 1e-4  # of the size: how good the profile is before it is asked for a corner
FINE = 0.3  # of the band: what the last rounds' profiles may be off, at first
SAME = 4.0  # times what the profile may be off: vertices this close on it are one point of it
MERGED = 1e-6  # of the size: vertices this close on the profile are one point of it
UNITS = 5.0  # of work (``workclock``)
ARCS = 64  # spans of a full circle (off by 2.4e-7 of its radius)
MOST_TURN = 0.98  # of a full turn: more is a closed face, and then all of it
POLE_VIEW, POLE_SLOPE = 200, 0.05  # places seen of a profile that ends on the axis; its slope there


@dataclass(frozen=True, slots=True)
class Sweep:
    """A direction ``d`` (extruded) or an axis through ``q`` (turned), and a unit vector ``e``
    across it, which goes with it when it moves: a profile keeps its coordinates."""

    turned: bool
    d: np.ndarray
    q: np.ndarray
    e: np.ndarray

    @classmethod
    def along(cls, turned: bool, d: np.ndarray, q: np.ndarray) -> Sweep:
        e = np.cross(d, np.eye(3)[int(np.argmin(np.abs(d)))])
        return cls(turned, d, q, e / np.linalg.norm(e))

    def frame(self) -> tuple[np.ndarray, np.ndarray]:
        return self.e, np.cross(self.d, self.e)

    def split(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of each point: its place ``(m, 2)`` in the profile's plane, its place along the sweep
        (an angle in turns, or mm), and the plane's first direction there ``(m, 3)``."""
        e1, e2 = self.frame()
        r = X - self.q
        a, b, c = r @ e1, r @ e2, r @ self.d
        if not self.turned:
            return np.c_[a, b], c, np.broadcast_to(e1, X.shape)
        rho = np.hypot(a, b)
        out = (a[:, None] * e1 + b[:, None] * e2) / np.maximum(rho, 1e-300)[:, None]
        return np.c_[rho, c], np.arctan2(b, a) / (2.0 * np.pi), out

    def second(self) -> np.ndarray:
        """The second direction of the profile's plane."""
        return self.d if self.turned else self.frame()[1]

    def moved(self, x: np.ndarray, size: float) -> Sweep:
        """The sweep after the small motion ``x`` (two rotations, and for an axis two shifts in
        units of ``size``)."""
        e1, e2 = self.frame()
        d = self.d + np.cross(x[0] * e1 + x[1] * e2, self.d)
        q = self.q + size * (x[2] * e1 + x[3] * e2) if self.turned else self.q
        d /= np.linalg.norm(d)
        e = self.e - (self.e @ d) * d
        return Sweep(self.turned, d, q, e / np.linalg.norm(e))

    def motions(self, X: np.ndarray, N: np.ndarray, size: float) -> np.ndarray:
        """How the distances of points ``X`` along ``N`` change with each motion of ``moved``."""
        e1, e2 = self.frame()
        r = X - self.q
        cols = [-(np.cross(e, r) * N).sum(axis=1) for e in (e1, e2)]
        return np.stack(cols + [-size * (N @ e) for e in (e1, e2)] * self.turned, axis=1)


def _normals(P: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The unit normals of the triangles and their weights: the area, and less for a sliver, whose
    normal may be any (between vertices that go round holes some stand upright on the face)."""
    C = P[tri]
    n = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
    twice = np.linalg.norm(n, axis=1)
    long2 = ((C - np.roll(C, 1, axis=1)) ** 2).sum(axis=2).max(axis=1)
    return (n / np.maximum(twice, 1e-300)[:, None],
            twice * (twice / np.maximum(long2, 1e-300)) ** 2)  # fmt: skip


def _least(A: np.ndarray, w: np.ndarray) -> np.ndarray | None:
    """The unit vector that the rows ``A`` with the weights ``w`` are perpendicular to, all but a
    few (reweighted least squares); ``None`` when too many are not."""
    v, scale = w, 0.0
    for _ in range(REWEIGHTED):
        x = np.linalg.svd(np.sqrt(v)[:, None] * A, full_matrices=False)[2][-1]
        r = np.abs(A @ x)
        o = np.argsort(r)
        scale = float(r[o][np.searchsorted(np.cumsum(w[o]), 0.5 * w.sum())])  # weighted median
        v = w / (1.0 + (r / max(3.0 * scale, 1e-9)) ** 2)
    return x if w[r <= SLACK].sum() >= MOST * w.sum() else None


def _candidates(P: np.ndarray, tri: np.ndarray) -> list[Sweep]:
    """What the facets' normals say: the direction they are all perpendicular to, the axis they
    all meet."""
    n, w = _normals(P, tri)
    keep = w > 1e-12 * w.max(initial=0.0)
    n, w = n[keep], w[keep]
    c0 = P.mean(axis=0)
    size = float(np.abs(P - c0).max())
    if size <= 0.0 or len(n) < 6:
        return []
    out = []
    d = _least(n, w)
    if d is not None:
        out.append(Sweep.along(False, d, c0))
    x = (middles(P[tri[keep]]) - c0) / size
    v = _least(np.c_[np.cross(x, n), n], w)
    if v is not None and (long := float(np.linalg.norm(v[:3]))) > 1e-6:
        q = c0 + size * np.cross(v[:3], v[3:]) / long**2
        out.append(Sweep.along(True, v[:3] / long, q))
    return out


def _along(sweep: Sweep, P: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Per vertex its way along the profile (mm), and the perimeter of a closed one (else 0)."""
    n, w = _normals(P, tri)
    n = np.stack([np.bincount(tri.ravel(), np.repeat(w * c, 3), len(P)) for c in n.T], axis=1)
    t = np.c_[-(n @ sweep.second()), (n * sweep.split(P)[2]).sum(axis=1)]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
    y = sweep.split(P)[0]
    i, j = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
    way_ij = t[i] + t[j]
    way_ij /= np.maximum(np.linalg.norm(way_ij, axis=1, keepdims=True), 1e-300)
    step = ((y[j] - y[i]) * way_ij).sum(axis=1)
    m, e = len(P), len(i)
    g = sp.csr_matrix((np.ones(e), (i, j)), shape=(m, m))
    order, before = breadth_first_order(g, 0, directed=False)
    if len(order) < m:
        return None
    way: dict[tuple[int, int], float] = {}
    for a, b, x in zip(i.tolist(), j.tolist(), step.tolist(), strict=True):
        way[a, b], way[b, a] = x, way.get((b, a), -x)
    s = np.zeros(m)
    for v in order[1:].tolist():
        s[v] = s[before[v]] + way[int(before[v]), v]
    off = s[j] - s[i] - step
    size, round_ = float(np.ptp(y, axis=0).max()), 0.0
    far = np.abs(off) > 0.5 * float(np.abs(off).max())
    if np.abs(off).max() > size:  # round a closed profile the ways add up to its perimeter
        round_ = float(np.median(np.abs(off[far])))
        turns = np.round(off / round_)
        if np.abs(off - turns * round_).max() > 0.25 * round_:
            return None
        step = step + turns * round_
    D = sp.csr_matrix((np.repeat([1.0, -1.0], e), (np.tile(np.arange(e), 2), np.r_[j, i])),
                      shape=(e, m))  # fmt: skip
    A = (D.T @ D + 1e-12 * sp.identity(m)).tocsc()
    s = spla.spsolve(A, D.T @ step)
    return (s, round_) if np.all(np.isfinite(s)) else None


def _improved(sweep: Sweep, P, y, out, curve: BSpline, t, size: float) -> Sweep:
    """The axis or direction moved to where the vertices are closest to the profile, which may
    change with it."""
    T = curve.derivative(1)(t)
    nu = np.c_[-T[:, 1], T[:, 0]]
    nu /= np.maximum(np.linalg.norm(nu, axis=1, keepdims=True), 1e-300)
    N = nu[:, :1] * out + nu[:, 1:] * sweep.second()
    r = ((y - curve(t)) * nu).sum(axis=1)
    lo, hi = curve.t[DEGREE], curve.t[-DEGREE - 1]
    B = BSpline.design_matrix(np.clip(t, lo, hi), curve.t, DEGREE).tocsc()
    A = np.c_[sweep.motions(P, N, size), -r]
    G = (B.T @ B).tocsc()  # what a change of the profile can take up is no motion of the axis
    G = G + 1e-12 * float(G.diagonal().max()) * sp.identity(G.shape[0], format="csc")
    A -= B @ spla.splu(G).solve(B.T @ A)
    x = np.linalg.lstsq(A[:, :-1], A[:, -1], rcond=1e-10)[0]
    return sweep.moved(x, size) if np.abs(x).max() < 0.2 else sweep


def _behind(place: np.ndarray, pin: int, long: float) -> np.ndarray:
    """How far each vertex is behind the vertex ``pin`` on a closed profile, the short way."""
    return np.mod(place - place[pin] + 0.5 * long, long) - 0.5 * long


def _fitted(sweep: Sweep, P, tri, band: float, steady: bool):
    """``(sweep, profile, its length, the vertices' parameters, closure)`` or ``None``."""
    size = float(np.abs(P - P.mean(axis=0)).max())
    one = max(MERGED * size, band)
    got = _along(sweep, P, tri)
    if got is None:
        return None
    way, round_ = got
    place = way
    pin = profiles.sharpest(sweep.split(P)[0], place, round_) if round_ else None
    best, long, asked = None, round_, not round_
    if pin is not None:
        place = np.mod(place - place[pin], round_)
    rough, fine = max(ROUGH * size, FINE * band), FINE * band

    def near(pin: int, near_mm: float) -> np.ndarray:  # none on the other side of a thin wall
        far = np.abs(_behind(way, pin, round_)) > 2.0 * near_mm + round_ / profiles.VIEW
        return (np.linalg.norm(y - y[pin], axis=1) <= near_mm) & ~far

    for _ in range(ROUNDS):
        y, _place, out = sweep.split(P)
        last = rough <= fine
        same = max(one, SAME * rough)
        corner = None if pin is None else near(pin, same)
        if not asked and rough <= max(CORNER_AT * size, fine):  # good enough to see a corner
            asked = True
            Y, _n, _u, group = profiles.polygon(place, y, long, corner, same)
            k = profiles.corner(Y[:-1])
            if k is None:
                pin = corner = None
            elif k > 0:
                pin = int(np.flatnonzero(group == k)[0])
                place = np.mod(place - place[pin], long)
                corner = near(pin, same)
        closed = round_ > 0.0 and pin is None
        fit = profiles.smoothed(place, y, rough, long if round_ else 0.0, corner, same,
                      0.5 * band if last else 0.0)  # fmt: skip
        if fit is None:
            break
        curve, long, s, polygon = fit
        if corner is not None:  # the profile's end each of them is at
            s = np.where(corner & (_behind(way, pin, round_) < 0.0), long, s)
        s = profiles.feet(curve, long, y, s, closed)
        d = np.linalg.norm(curve(s) - y, axis=1)
        if corner is not None:
            d[corner] = np.linalg.norm(curve([0.0, long])[:, None] - y[corner], axis=2).max(axis=0)
        off = float(d.max())
        if last and steady and not profiles.steady(*polygon, closed, 2.0 * band):
            break
        better = last and (best is None or off < best[0])
        if better and (profiles.sound(curve, *polygon, closed, 2.0 * band)
                       and profiles.alike(curve, y, s, tri, long if round_ else 0.0,
                                          band / BAND)):  # fmt: skip
            best = off, (sweep, curve, long, s, PERIODIC if closed else C0 if round_ else "")
        if last:  # (the spline is told its rms, not its largest distance)
            if off <= 0.5 * band:
                break
            rough = fine = fine * max(0.5 * band / off, 0.1)
        else:  # the order of the vertices is as good as this profile
            rough = max(FINER * rough, FINER * float(np.sqrt(np.mean(d * d))), fine)
        sweep = _improved(sweep, P, y, out, curve, s, size)
        y = sweep.split(P)[0]  # (the order as the moved axis has it)
        place = profiles.feet(curve, long, y, s, closed)
        if not closed:
            place = profiles.places(curve, long, y, place)
    if best is None or best[0] > band:
        return None
    return best[1]


def _continued(curve: BSpline, long: float, m0: float, m1: float) -> tuple[np.ndarray, np.ndarray]:
    """``(poles, knots)`` of the open curve on ``[0, long]`` going on straight for ``m0`` and
    ``m1`` beyond its ends (0: it ends there)."""
    inner = curve.t[DEGREE + 1 : -DEGREE - 1]
    k = np.r_[[-m0] * 4, [0.0] * 2 * (m0 > 0.0), inner, [long] * 2 * (m1 > 0.0), [long + m1] * 4]
    x = np.array([k[i + 1 : i + 1 + DEGREE].mean() for i in range(len(k) - DEGREE - 1)])
    x[0], x[-1] = k[0], k[-1]
    at = np.clip(x, 0.0, long)
    y = curve(at) + (x - at)[:, None] * curve.derivative(1)(at)
    return np.asarray(make_interp_spline(x, y, k=DEGREE, t=k).c), k


def _circle(a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """``(poles, knots on [0, 1])`` of the unit circle from ``a`` to ``b`` turns; all round when
    that is one turn."""
    if b - a >= 1.0:
        h = 2.0 * np.pi / ARCS
        x = 2.0 * np.pi * a + h * (np.arange(ARCS + DEGREE) - 1.0)
        f = 3.0 / (2.0 + np.cos(h))
        return f * np.c_[np.cos(x), np.sin(x)], (np.arange(ARCS + 2 * DEGREE + 1) - DEGREE) / ARCS
    n = max(4, int(np.ceil(ARCS * (b - a))))
    x, long = np.linspace(0.0, 1.0, n + 1), 2.0 * np.pi * (b - a)
    w = 2.0 * np.pi * a + long * x
    d = long * np.c_[-np.sin(w), np.cos(w)]
    s = make_interp_spline(x, np.c_[np.cos(w), np.sin(w)], k=DEGREE,
                           bc_type=([(1, d[0])], [(1, d[-1])]))  # fmt: skip
    return np.asarray(s.c), np.asarray(s.t)


def _turns(theta: np.ndarray, tri: np.ndarray) -> tuple[float, float]:
    """The range of the angles (in turns) a region covers: ``(0, 1)`` all round."""
    x = np.sort(np.mod(theta, 1.0))
    gap = np.diff(np.r_[x, x[0] + 1.0])
    k = int(np.argmax(gap))
    a, b = float(x[(k + 1) % len(x)]), float(x[k])
    b += b < a
    mid = 0.5 * (b + a + 1.0)  # a line no triangle crosses, unless the region goes all round
    rel = np.mod(theta[tri] - mid, 1.0)
    crossed = np.ptp(rel, axis=1) > 0.5
    return (0.0, 1.0) if crossed.any() or b - a > MOST_TURN else (a, b)


def _poles(curve: BSpline, long: float, band: float) -> np.ndarray | None:
    """Per end of an open profile: does it end on the axis (within ``band``), in a pole of the
    turned face? ``None`` when it reaches the axis elsewhere, or runs into it along it."""
    rho = curve(np.linspace(0.0, long, POLE_VIEW + 1))[:, 0]
    at = rho[[0, -1]] <= band
    slope = curve.derivative(1)([0.0, long])[:, 0] * [1.0, -1.0]
    if rho[1:-1].min() <= 0.0 or at.all() or (at & (slope < POLE_SLOPE)).any():
        return None
    return at


def _surface(sweep: Sweep, P, tri, curve, long, t, closure, band) -> FreeformSurface | None:
    """The swept surface with the vertices' parameters on it. A turned profile that ends on the
    axis (within ``band``) gives a dome, with a pole there."""
    e1, e2 = sweep.frame()
    y, along, _out = sweep.split(P)
    m0 = m1 = MARGIN * long
    pole = np.zeros(2, bool)
    if not closure:
        apart = 0.45 * float(np.linalg.norm(curve(0.0) - curve(long)))
        m0, m1 = min(m0, apart), min(m1, apart)
        if sweep.turned:  # not as far as the axis
            pole = _poles(curve, long, band)
            if pole is None:
                return None
            slope = curve.derivative(1)([0.0, long])[:, 0] * [-1.0, 1.0]
            room = 0.5 * curve([0.0, long])[:, 0] / np.maximum(-slope, 1e-9)
            m0, m1 = np.where(pole, 0.0, np.minimum([m0, m1], room)).tolist()
        c, k = _continued(curve, long, m0, m1)
        c[[0, -1], 0] = np.where(pole, 0.0, c[[0, -1], 0])
        k = (k + m0) / (long + m0 + m1)
        at = (t + m0) / (long + m0 + m1)
    else:
        c, k, at = np.asarray(curve.c), curve.t / long, t / long
        c = c[: len(k) - DEGREE - 1]
        if closure == C0:
            c = c.copy()
            c[-1] = c[0]
    if not sweep.turned:
        lo, hi = float(along.min()), float(along.max())
        more = MARGIN * (hi - lo)
        v = np.linspace(lo - more, hi + more, DEGREE + 1)
        poles = sweep.q + c[:, None, :1] * e1 + c[:, None, 1:] * e2 + v[None, :, None] * sweep.d
        uv = np.c_[at, (along - v[0]) / (v[-1] - v[0])]
        return FreeformSurface(poles, k, np.r_[[0.0] * 4, [1.0] * 4], P, uv, EXTRUDED,
                               closure=closure)  # fmt: skip
    on = y[:, 0] <= (band if pole.any() else 0.0)  # (these have no angle)
    if closure or (on.any() and not pole.any()):  # (closed on itself: a ring, no face's tube)
        return None
    a, b = _turns(along[~on], (np.cumsum(~on) - 1)[tri[~on[tri].any(axis=1)]])
    if pole.any() and b - a < 1.0:  # a sector: its pole is a corner of it
        return None
    if b - a < 1.0:
        more = min(MARGIN * (b - a), 0.25 * (1.0 - (b - a)))
        u = (np.mod(along - a + 0.5 * (1.0 - (b - a)), 1.0) - 0.5 * (1.0 - (b - a)) + more) \
            / (b - a + 2.0 * more)  # fmt: skip
        a, b = a - more, b + more
    else:
        u = np.mod(along, 1.0)
    w, ku = _circle(a, b)
    ring = w[:, :1] * e1 + w[:, 1:] * e2
    poles = sweep.q + c[None, :, :1] * ring[:, None, :] + c[None, :, 1:] * sweep.d
    return FreeformSurface(poles, ku, k, P, np.c_[u, at], TURNED,
                           closure=PERIODIC if b - a >= 1.0 else "")  # fmt: skip


def fit_swept(P: np.ndarray, tri: np.ndarray, tol: float, *,
              steady: bool = False) -> FreeformResult | None:  # fmt: skip
    """The turned or extruded surface of a region (``P`` its vertices, ``tri`` its triangles,
    indices into ``P``), or ``None`` when its vertices show none (module docstring). ``steady``:
    they also have to show its profile smooth (``profiles.steady``), of facets that need not be
    one face."""
    if len(P) < SPARE + DEGREE + 3 or len(tri) < 6:
        return None
    workclock.spend(UNITS)
    for sweep in _candidates(P, tri):  # (a narrow strip is both: extruded is the simpler one)
        for band in (BAND * tol, LOOSER * BAND * tol):
            got = _fitted(sweep, P, tri, band, steady)
            if got is None or not profiles.wavy(got[1], got[2], got[4] == PERIODIC,
                                                WAVE * BAND * tol):  # fmt: skip
                break
            got = None
        if got is None:
            continue
        sweep, curve, long, t, closure = got
        need = len(curve.t) - DEGREE - 1 + (4 if sweep.turned else 2)
        if len(P) - need < SPARE:
            continue
        fs = _surface(sweep, P, tri, curve, long, t, closure, band)
        if fs is None:
            continue
        uv, d = fs.newton(P, fs.seed_uv)
        fs = replace(fs, seed_uv=uv, cache={})
        ad = np.abs(d)
        if ad.max() <= band:
            return FreeformResult(fs, float(ad.max()), float(np.sqrt(np.mean(ad * ad))),
                                  (fs.shape[0] - DEGREE, fs.shape[1] - DEGREE), None,
                                  uv[tri].mean(axis=1), float(np.median(ad)))  # fmt: skip
    return None


__all__ = ["fit_swept"]

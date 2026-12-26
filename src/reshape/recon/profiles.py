"""Plane profile curves through the vertices of a swept face (``swept``, report 39).

The vertices of a turned or extruded face lie on one curve of a plane. Their order along it is
known roughly at first and later as well as the last curve fitted to them, so a profile is fitted
in rounds: ``polygon`` makes one point of the vertices that are one, ``smoothed`` puts a smoothing
cubic spline through the points, ``feet`` and ``places`` give the vertices their places on it.

Between vertices far apart a spline is free: through a fillet and the straight wall behind it it
swings into the wall. Where five vertices beside each other are on one line or circle, two more
than it needs, the profile is on it between them as well (``_shown``); one that still bulges more
than the turns of its polygon explain, or has a corner, is no smooth profile (``sound``). A flat
wall beside the face adds only one point, and the kink before it looks like one more turn of the
curve, which then bulges over the wall, far more than over any facet of its own (``alike``).

Vertices close to each other on a wall that is only nearly swept are scattered across the profile
as far as it may be off, and a spline that is held to that follows them in loops, 0.001 mm large.
They are on the profile, but its direction is any there (``wavy``, report 42).

A closed profile is cut open where it turns most as long as its plane is not good enough to say
whether that is a corner (``sharpest``, ``corner``): round a thin end the nearest point of a rough
curve is on either side."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline, splprep

from .bsurface import DEGREE

VIEW = 100  # places round a closed profile from which its sharpest turn is seen
KNOTS = 300  # at most, of a profile
GAP = 2.0  # times as far as from the facet next to it in this a profile may bulge from a facet
SCATTERED = 5.0  # times what a profile may be off: points that far from it are on no profile
WINDOW = 5  # vertices beside each other that show a line or circle
SHARES = (0.25, 0.5, 0.75)  # of a segment: the points on it
BULGE = 0.25  # of a segment's length times its ends' turn: twice what a circle has
SLOWEST = 0.2  # the way from point to point, at least this share of their distance
CORNER_DEG, CORNER_TURNS = 45.0, 3.0  # a closed profile has a corner where it turns by this and
# this many times what it turns at the vertices beside
POINTS = 8  # of a profile that show it smooth,
STEADY = 0.4  # by how close they are to the cubics through those beside them, times how close to
NEARLY_ALL = 0.9  # the lines (corners of a polygon: about as close; a line and an arc: 0.33)
STEPS = 8  # of the search for a foot
WAVY_DEG = 20.0  # a profile's direction at a place may be so far from the way past it


def _shown(Y: np.ndarray, closed: bool, near_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Points between the vertices ``Y`` of a profile that these show: ``(points, segment +
    share)``. Three in a segment of a ``WINDOW`` of vertices on one line or circle, if what they
    are off it says that the profile between them is not farther off than ``near_mm``: a third
    derivative that three of them close together hardly show may be large between the others."""
    n = len(Y)
    m = n - 1 if closed else n  # (the last point of a closed profile is the first again)
    if m < WINDOW + closed:
        return np.empty((0, 2)), np.empty(0)
    at = np.arange(m if closed else m - WINDOW + 1)[:, None] + np.arange(WINDOW)
    X = Y[at % m]
    c = X.mean(axis=1, keepdims=True)
    size = np.maximum(np.abs(X - c).max(axis=(1, 2)), 1e-300)
    x = (X - c) / size[:, None, None]

    def rows(q):  # of a (x^2 + y^2) + b x + c y + d
        return np.concatenate(
            [(q * q).sum(axis=-1, keepdims=True), q, np.ones_like(q[..., :1])], -1
        )

    k = np.linalg.svd(rows(x))[2][:, -1]
    f = np.einsum("nij,nj->ni", rows(x), k)
    grad = 2.0 * k[:, None, :1] * x + k[:, None, 1:3]
    off = (np.abs(f) / np.maximum(np.linalg.norm(grad, axis=2), 1e-300)).max(axis=1) * size
    long = np.cumsum(np.linalg.norm(np.diff(x, axis=1), axis=2), axis=1)
    t = np.c_[np.zeros(len(x)), long] / np.maximum(long[:, -1:], 1e-300)
    V = t[..., None] ** np.arange(3)
    q3 = np.einsum("nij,nj->ni", np.linalg.pinv(V), t**3)  # the parabola nearest to t^3 there
    seen = np.maximum(np.abs(t**3 - np.einsum("nij,nj->ni", V, q3)).max(axis=1), 1e-300)
    b = t[:, :-1, None] + np.array(SHARES) * np.diff(t, axis=1)[..., None]
    between = np.abs(b**3 - np.einsum("nijk,nk->nij", b[..., None] ** np.arange(3), q3)).max(axis=2)
    doubt = off[:, None] * np.maximum(between / seen[:, None], 1.0)  # (windows, segments)
    seg = at[:, :-1] % m
    best, least = np.zeros(n - 1, int), np.full(n - 1, np.inf)
    for w, i in zip(*np.nonzero(doubt <= near_mm), strict=True):
        if doubt[w, i] < least[seg[w, i]]:
            best[seg[w, i]], least[seg[w, i]] = w, doubt[w, i]
    seg = np.flatnonzero(least <= near_mm)
    w = best[seg]
    a, b = (Y[seg] - c[w, 0]) / size[w, None], (Y[seg + 1] - c[w, 0]) / size[w, None]
    nu = np.c_[a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]]
    nu /= np.maximum(np.linalg.norm(nu, axis=1, keepdims=True), 1e-300)
    pts = []
    for share in SHARES:
        q = a + share * (b - a)
        q2, q1 = k[w, 0], ((2.0 * k[w, :1] * q + k[w, 1:3]) * nu).sum(axis=1)
        q0 = (rows(q) * k[w]).sum(axis=1)
        root = np.sqrt(np.maximum(q1 * q1 - 4.0 * q2 * q0, 0.0))
        down = q1 + np.where(q1 >= 0.0, root, -root)
        up = np.where(np.abs(down) > 1e-300, -2.0 * q0 / np.where(down == 0.0, 1.0, down), 0.0)
        pts.append((q + up[:, None] * nu) * size[w, None] + c[w, 0])
    return np.concatenate(pts), np.concatenate([seg + share for share in SHARES])


def polygon(t: np.ndarray, y: np.ndarray, period: float, corner: np.ndarray | None, one_mm: float):
    """``(points, vertices of each, their places, point of each vertex)`` along the profile: the
    vertices ``y`` at the places ``t``, those within ``one_mm`` of each other one point. A profile
    closed after ``period`` has its first point again at its end: the one of the vertices
    ``corner``, if it has a corner."""
    rest = np.arange(len(y)) if corner is None else np.flatnonzero(~corner)
    o = rest[np.argsort(t[rest], kind="stable")]
    start, first = [0], y[o[0]]
    for k, v in enumerate(o.tolist()):
        if np.abs(y[v] - first).max() > one_mm:
            start.append(k)
            first = y[v]
    n = np.diff(np.r_[start, len(o)])
    Y = np.add.reduceat(y[o], start, axis=0) / n[:, None]
    u = np.add.reduceat(t[o], start) / n
    group = np.empty(len(y), int)
    group[o] = np.repeat(np.arange(len(n)), n)
    if corner is not None:
        Y, n = np.vstack([y[corner].mean(axis=0), Y]), np.r_[corner.sum(), n]
        u = np.r_[0.0, np.clip(u, 0.0, period)]
        group += 1
        group[corner] = 0
    elif period and len(n) > 1 and np.abs(Y[-1] - Y[0]).max() <= one_mm:
        Y[0] = (n[0] * Y[0] + n[-1] * Y[-1]) / (n[0] + n[-1])
        n[0] += n[-1]
        Y, n, u = Y[:-1], n[:-1], u[:-1]
        group[group == len(n)] = 0
    if period:
        Y, n, u = np.vstack([Y, Y[:1]]), np.r_[n, n[0]], np.r_[u, u[0] + period]
    return Y, n, u, group


def smoothed(t: np.ndarray, y: np.ndarray, off_mm: float, period: float, corner: np.ndarray | None,
            one_mm: float, shown_mm: float):  # fmt: skip
    """The smoothing spline of the points ``y`` at their places ``t`` on the way along the profile:
    ``(curve, its length, their places on it, the polygon of its points)``; ``None`` without
    enough of them (``polygon``) or where ``KNOTS`` do not hold them: they are on no one curve.
    With ``shown_mm`` also through what they show between them."""
    Y, n, u, group = polygon(t, y, period, corner, one_mm)
    smooth = period > 0.0 and corner is None
    if len(Y) < DEGREE + 2:
        return None
    # (two points in the wrong order are a small error of the way, no loop of the curve)
    du = np.maximum(np.diff(u), SLOWEST * np.linalg.norm(np.diff(Y, axis=0), axis=1))
    u = np.r_[0.0, np.cumsum(np.maximum(du, 1e-3 * one_mm))]
    X, at, w = Y, u, np.sqrt(n)
    if shown_mm:
        more, place = _shown(Y, smooth, shown_mm)
        o = np.argsort(np.r_[np.arange(len(Y)), place], kind="stable")
        X = np.vstack([Y, more])[o]
        at = np.r_[u, np.interp(place, np.arange(len(Y)), u)][o]
        w = np.r_[w, np.ones(len(more))][o]
    s = max(off_mm, 1e-9) ** 2 * float((w * w).sum())
    try:
        ((tk, c, _k), _u), left, wrong, _msg = splprep(
            X.T, w=w, u=at, k=DEGREE, s=s, per=int(smooth), quiet=1, full_output=1,
            nest=min(KNOTS, len(X)) + 2 * (DEGREE + 1))  # fmt: skip
    except ValueError, TypeError:
        return None
    if wrong > 3 or left > SCATTERED**2 * s:
        return None
    return BSpline(tk, np.asarray(c).T, DEGREE), float(u[-1]), u[group], (Y, u)


def sound(curve: BSpline, Y: np.ndarray, u: np.ndarray, closed: bool, near_mm: float) -> bool:
    """Whether the profile goes between its vertices as the turns of their polygon say: no corner,
    and no farther from a segment than ``BULGE`` of its length times the larger turn at its ends."""
    d = np.diff(Y, axis=0)
    h = np.linalg.norm(d, axis=1)
    e = d / np.maximum(h, 1e-300)[:, None]
    turn = np.arccos(np.clip((e[1:] * e[:-1]).sum(axis=1), -1.0, 1.0))
    if closed:
        around = float(np.arccos(np.clip(e[0] @ e[-1], -1.0, 1.0)))
        turn = np.r_[around, turn, around]
    else:
        turn = np.r_[turn[0], turn, turn[-1]]
        turn[0], turn[-1] = turn[1], turn[-2]
    beside = np.maximum(np.r_[0.0, turn[:-1]], np.r_[turn[1:], 0.0])
    if closed:
        beside[0] = beside[-1] = max(turn[1], turn[-2])
    if (np.degrees(turn) > np.maximum(CORNER_DEG, CORNER_TURNS * np.degrees(beside))).any():
        return False
    most = BULGE * h * np.tan(np.minimum(np.maximum(turn[:-1], turn[1:]), 1.3)) + near_mm
    return bool((_bulges(curve, u[:-1], u[1:], Y[:-1], Y[1:]) <= most).all())


def _bulges(curve: BSpline, a: np.ndarray, b: np.ndarray, P: np.ndarray, Q: np.ndarray,
            round_: float = 0.0) -> np.ndarray:  # fmt: skip
    """How far the curve is, between its places ``a`` and ``b``, from the chords ``P`` to ``Q``;
    ``round_``: the length of a closed one, whose places go on past its end."""
    e = Q - P
    e = e / np.maximum(np.linalg.norm(e, axis=1), 1e-300)[:, None]
    t = (a[:, None] + np.linspace(0.0, 1.0, 11)[1:-1] * (b - a)[:, None]).ravel()
    r = curve(np.mod(t, round_) if round_ else t).reshape(len(a), -1, 2) - P[:, None]
    return np.abs(r[..., 1] * e[:, None, 0] - r[..., 0] * e[:, None, 1]).max(axis=1)


def steady(Y: np.ndarray, u: np.ndarray, closed: bool, near_mm: float) -> bool:
    """Whether the points ``Y`` (at the places ``u``) show a smooth profile: nearly every one is
    much closer to the cubic through the two before and the two behind it than it, or one beside
    it, is to the line from the one before to the one behind."""
    if closed:
        n, once = len(Y) - 1, u[-1] - u[0]
        Y = np.vstack([Y[n - 2 : n], Y[:n], Y[:2]])
        u = np.r_[u[n - 2 : n] - once, u[:n], u[:2] + once]
    if len(Y) < POINTS:
        return False
    i = np.arange(2, len(Y) - 2)
    d = Y[2:] - Y[:-2]
    nu = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1), 1e-300)[:, None]
    line = np.abs(((Y[1:-1] - Y[:-2]) * nu).sum(axis=1))  # of the points 1, 2, ...
    beside = i[:, None] + np.array([-2, -1, 1, 2])
    x = u[beside] - u[i, None]
    w = np.ones_like(x)  # Lagrange's weights
    for a in range(4):
        for b in range(4):
            if a != b:
                w[:, a] *= -x[:, b] / (x[:, a] - x[:, b])
    cubic = np.abs((((w[..., None] * Y[beside]).sum(axis=1) - Y[i]) * nu[i - 1]).sum(axis=1))
    most = np.maximum(np.maximum(line[i - 2], line[i - 1]), line[i])
    return bool(np.mean(cubic <= STEADY * most + near_mm) >= NEARLY_ALL)


def alike(curve: BSpline, y: np.ndarray, s: np.ndarray, tri: np.ndarray, round_: float,
          tol_mm: float) -> bool:  # fmt: skip
    """Whether the bulges of the profile over the triangles ``tri`` are the chord errors of one
    curve: whatever a mesher goes by, they range from small to large without a ``GAP``, counted
    from ``tol_mm`` on: below it they do no harm. ``y`` and ``s``: the vertices in its plane and
    their places on it, ``round_`` the length of a closed one."""
    t = s[tri]
    if round_:  # the short way across the place where it closes
        t = t[:, :1] + np.mod(t - t[:, :1] + 0.5 * round_, round_) - 0.5 * round_
    o = np.argsort(t, axis=1)[:, [0, 2]]
    a, b = np.take_along_axis(t, o, axis=1).T
    p, q = np.take_along_axis(tri, o, axis=1).T
    off = np.sort(_bulges(curve, a, b, y[p], y[q], round_))
    return bool((off[1:] <= GAP * np.maximum(off[:-1], tol_mm)).all())


def wavy(curve: BSpline, long: float, closed: bool, near_mm: float) -> bool:
    """Whether the profile turns back and forth: whether its direction is anywhere farther than
    ``WAVY_DEG`` from the way that it goes there, from ``near_mm`` before to ``near_mm`` behind (at
    an end from there or to there: the surface goes on beyond it in that direction)."""
    k = np.unique(np.clip(curve.t, 0.0, long))
    s = np.r_[k, (k[:-1, None] + np.diff(k)[:, None] * np.array(SHARES)).ravel()]
    ends = np.stack([s - near_mm, s + near_mm])
    a, b = np.mod(ends, long) if closed else np.clip(ends, 0.0, long)
    way, d = curve(b) - curve(a), curve.derivative(1)(s)
    size = np.linalg.norm(way, axis=1) * np.linalg.norm(d, axis=1)
    return bool(((way * d).sum(axis=1) < np.cos(np.radians(WAVY_DEG)) * size).any())


def feet(curve: BSpline, long: float, y: np.ndarray, t: np.ndarray, closed: bool) -> np.ndarray:
    """The parameters of the curve's points nearest to ``y`` about ``t``: at the thin end of a
    section the other side is as near."""
    d1, d2 = curve.derivative(1), curve.derivative(2)
    t = np.mod(t, long) if closed else np.clip(t, 0.0, long)
    r = curve(t) - y
    for _ in range(STEPS):
        a, b = d1(t), d2(t)
        g, h = (a * a).sum(axis=1), (r * b).sum(axis=1)
        dt = (r * a).sum(axis=1) / np.maximum(np.where(h > -0.5 * g, g + h, g), 1e-300)
        far = (r * r).sum(axis=1)
        for _half in range(4):
            q = np.mod(t - dt, long) if closed else np.clip(t - dt, 0.0, long)
            rq = curve(q) - y
            worse = (rq * rq).sum(axis=1) > far
            if not worse.any():
                break
            dt = np.where(worse, 0.25 * dt, dt)
        t, r = np.where(worse, t, q), np.where(worse[:, None], r, rq)
    return t


def places(curve: BSpline, long: float, y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The feet ``t`` on an open curve, going on past its ends: a profile that is not yet as long as
    it will be tells the order of the vertices beyond it as well."""
    at = t.copy()
    for end in (0.0, long):
        m = t == end
        d = curve.derivative(1)(end)
        at[m] += (y[m] - curve(end)) @ d / max(float(np.linalg.norm(d)), 1e-300)
    return at


def sharpest(y: np.ndarray, t: np.ndarray, round_: float) -> int:
    """The outermost vertex where a closed profile turns most, seen from ``1 / VIEW`` of its length
    away: there its ends are put as long as the axis is not good enough to see a corner. Round a
    thin end the feet on a rough profile are on either side."""
    k = np.floor(np.mod(t / round_, 1.0) * VIEW).astype(int) % VIEW
    used, k, n = np.unique(k, return_inverse=True, return_counts=True)
    Y = np.stack([np.bincount(k, c) for c in y.T], axis=1) / n[:, None]
    before, after = np.roll(Y, 1, axis=0) - Y, np.roll(Y, -1, axis=0) - Y
    long = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    b = int(np.argmax((before * after).sum(axis=1) / np.maximum(long, 1e-300)))
    beside = np.flatnonzero(np.isin(k, [b - 1 if b else len(used) - 1, b, (b + 1) % len(used)]))
    outwards = -(before[b] + after[b])
    return int(beside[np.argmax(y[beside] @ outwards)])


def corner(Y: np.ndarray) -> int | None:
    """The point at the sharpest turn of the closed polygon ``Y``, if it is a corner."""
    d = np.roll(Y, -1, axis=0) - Y
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
    turn = np.degrees(np.arccos(np.clip((d * np.roll(d, 1, axis=0)).sum(axis=1), -1.0, 1.0)))
    k = int(np.argmax(turn))
    beside = max(turn[k - 1], turn[(k + 1) % len(turn)])
    return k if turn[k] > max(CORNER_DEG, CORNER_TURNS * beside) else None


__all__ = [
    "alike", "corner", "feet", "places", "polygon", "sharpest", "smoothed", "sound", "steady",
]  # fmt: skip

"""Planar sections of a wall that goes round (a blade, a duct, a cooling passage), for ``sections``.

1. **Closed body** (``tube_body``): every opening of the wall is closed with a fan of virtual
   triangles from its centre, so that a plane across the wall cuts one closed loop also where it
   meets openings: slots, film holes, the feet of ribs, the window where a passage turns into the
   next one. The fans tell only which side of an opening is joined to which.
2. **Span axis** (``spanaxis``): the direction in which both end loops are flattest; where an end is
   not flat, the one all of the wall runs along; or the one across which planes hold most of it.
3. **Section** (``slice_loops``): the exact intersection of a station plane with the triangles.
   Across the last of these axes a plane may cut the closed body in several loops (two notches in
   an end, openings beside each other). What it cuts of the wall itself is then put in the order in
   which the section beside it passes these pieces (``_joined``).
4. **Bridges** (``bridged``): where a section runs over a fan it is replaced by a cubic between the
   two rims, tangent to the wall on both sides; over a wide opening, or one with a corner in it, by
   what the next section has there. It gives the section its length and the points behind it their
   parameters, and is hardly data. (The fan of a rib's foot 16 mm long lies 0.6 mm inside a wall of
   10 mm radius, and its points used to be data like any other: no passage wall of a cooled turbine
   blade was within 0.15 mm.) No data either is what lies on triangles that may be another face's.
5. **Anchors and corners** (``cut_sections``, ``anchors``): u starts at the sharpest end, and the
   corners that the sections share have one u in all of them."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .anchors import (
    ANCHOR_SHARE,
    CORNER_TURN,
    ENDS,
    anchor,
    apart,
    arc,
    at,
    candidates,
    followed,
    shared,
)
from .bsurface import DEGREE
from .meshctx import LOCAL_SAG_DEG
from .spanaxis import round_axis, ruled_axis, span_axis

FLAT_END = 0.1  # of its diameter: an end loop that leaves its plane by more is not flat
WALL_SHARE = 0.5  # of a section across an end that is not flat: on the wall, not on bridges
STRAY = 0.05  # of a plane's length on the wall: loops beside the main one that are left out
BRIDGE = 6  # steps of a bridge
RUN_UP = 0.15  # of a bridge's chord: over this length the wall beside it gives its tangent
MOST_BEND = np.radians(150.0)  # between the tangents at the two ends of a bridge
ALONG = 0.5  # cosine between a section at the end of a bridge and the next one beside it, at least
SAME_MM = 1e-9  # two points of a section nearer than this are one
SPAN, RULED, ROUND = "span", "ruled", "round"  # the axes a wall is cut across (``tube_body``)
LIKE = 1.25  # times: how much the lengths of a section and of the next one may differ
BRIDGED, DOUBTFUL, SURE = 0, 1, 2  # where a point of a section lies: on no triangle of the wall, on
# one that may be another face's (``tube_body``), on one that is the wall's


@dataclass(frozen=True, slots=True)
class Section:
    h: float  # station along the span axis (mm)
    xyz: np.ndarray  # (k, 3) closed polyline from the anchor on, oriented (see notes)
    u: np.ndarray  # (k,) the points' parameters, from 0 at the anchor, below 1
    corner: bool  # a corner at the anchor beyond the section's own noise
    length: float  # mm
    sag: float  # the largest sag of the facets it crosses (mm): how far its points may lie in
    on: np.ndarray  # (k,) ``BRIDGED``, ``DOUBTFUL``, ``SURE``: only the last are data


@dataclass(frozen=True, slots=True)
class Body:
    """A wall closed with fans."""

    P: np.ndarray  # vertices, then one virtual centre per opening
    E: np.ndarray
    TE: np.ndarray
    en: np.ndarray  # per edge: area normal of its triangles
    noise: np.ndarray  # per edge: the facets' sag
    on: np.ndarray  # per edge: as for the points of a ``Section``
    n: int  # vertices of the wall itself
    axis: np.ndarray
    frame: np.ndarray  # (2, 3): e1, e2 with e1 x e2 = axis
    lo: float  # stations strictly between lo and hi (mm along the axis)
    hi: float
    pieces: bool = False  # a section may be of several pieces


# -- triangles and planes ---------------------------------------------------------------------


def edge_table(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique edges ``(k, 2)`` of the triangles and, per triangle, its three edge ids (edges
    ``(0, 1)``, ``(1, 2)``, ``(2, 0)``)."""
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
    E, inv = np.unique(e, axis=0, return_inverse=True)
    return E, inv.reshape(3, -1).T


def _edge_data(P: np.ndarray, tri: np.ndarray, E: np.ndarray, TE: np.ndarray):
    """Per edge: the sum of its triangles' area normals, and how far the surface the two
    facets stand for may bulge from them (their dihedral angle times the distance between
    their centroids across the edge, over 8, up to ``LOCAL_SAG_DEG``: ``meshctx``'s
    estimate), the larger of the two facets' worst edges."""
    t = P[tri]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    en = np.zeros((len(E), 3))
    np.add.at(en, TE.T.ravel(), np.tile(fn, (3, 1)))
    order = np.argsort(TE.T.ravel(), kind="stable")  # the edge's triangles, side by side
    flat = TE.T.ravel()[order]
    pair = np.flatnonzero(flat[1:] == flat[:-1])
    inner = flat[pair]
    a, b = order[pair] % len(tri), order[pair + 1] % len(tri)
    un = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
    alpha = np.arccos(np.clip((un[a] * un[b]).sum(axis=1), -1.0, 1.0))
    d = t[b].mean(axis=1) - t[a].mean(axis=1)
    u = P[E[inner, 1]] - P[E[inner, 0]]
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
    sag = np.linalg.norm(d - (d * u).sum(axis=1, keepdims=True) * u, axis=1) * alpha / 8.0
    sag[alpha > np.radians(LOCAL_SAG_DEG)] = 0.0  # a crease, not the chord of a smooth bend
    per_tri = np.zeros(len(tri))
    np.maximum.at(per_tri, a, sag)
    np.maximum.at(per_tri, b, sag)
    noise = np.zeros(len(E))
    noise[inner] = np.maximum(per_tri[a], per_tri[b])
    return en, noise


def slice_loops(P: np.ndarray, E: np.ndarray, TE: np.ndarray, axis: np.ndarray, h: float
                ) -> list[tuple[np.ndarray, np.ndarray]] | None:  # fmt: skip
    """The section of the triangles by the plane ``x . axis = h`` as closed polylines, each
    ``(points (k, 3), edge ids (k,))``: each point the exact intersection of a mesh edge, in the
    order of the chain (its direction not yet fixed). ``None`` where the plane leaves the
    triangles over an open edge."""
    s = P @ axis - h
    pos = s > 0.0
    cross = pos[E[:, 0]] != pos[E[:, 1]]
    ct = TE[cross[TE].sum(axis=1) == 2]
    if not len(ct):
        return []
    pairs = ct[cross[ct]].reshape(-1, 2)
    ids, counts = np.unique(pairs, return_counts=True)
    if np.any(counts != 2):  # an edge on the region's boundary: the plane leaves the region
        return None
    # the two neighbours of each crossing edge (row k: edge ids[k]) along the section
    nb = pairs[:, ::-1].ravel()[np.argsort(pairs.ravel(), kind="stable")].reshape(-1, 2)
    nb = np.searchsorted(ids, nb).tolist()
    out, seen = [], [False] * len(ids)
    for start in range(len(ids)):
        if seen[start]:
            continue
        loop, prev = [start], -1
        seen[start] = True
        while True:
            a, b = nb[loop[-1]]
            nxt = a if a != prev else b
            if seen[nxt]:  # back at the start
                break
            prev = loop[-1]
            loop.append(nxt)
            seen[nxt] = True
        le = ids[np.asarray(loop, np.int64)]
        a, b = E[le, 0], E[le, 1]
        t = s[a] / (s[a] - s[b])
        out.append((P[a] + t[:, None] * (P[b] - P[a]), le))
    return out


def slice_loop(P: np.ndarray, E: np.ndarray, TE: np.ndarray, axis: np.ndarray, h: float):
    """The section by the plane ``x . axis = h`` if it is one closed loop, else ``None``."""
    loops = slice_loops(P, E, TE, axis, h)
    return loops[0] if loops is not None and len(loops) == 1 else None


# -- the closed body --------------------------------------------------------------------------


def _off_plane(X: np.ndarray, axis: np.ndarray) -> float:
    """How far a closed loop of points leaves the plane across ``axis``, by its diameter."""
    return float(np.ptp(X @ axis)) / max(float(np.linalg.norm(np.ptp(X, axis=0))), 1e-300)


def tube_body(P: np.ndarray, tri: np.ndarray, end_a: np.ndarray, end_b: np.ndarray,
              holes: list[np.ndarray], along: str = SPAN, sure: np.ndarray | None = None
              ) -> Body | None:  # fmt: skip
    """The wall ``tri`` between its two ends, closed, with the range of its stations: across the
    span axis, between the two end loops (``along`` ``SPAN``); across the axis that the wall runs
    along (``RULED``) or the one whose sections hold most of it (``ROUND``), and on beside an end
    that is not flat. ``None`` when there is no such axis, for the second one also when both ends
    are flat across the first. ``sure``: per triangle, it is no other face's (default: all)."""
    ends = (end_a, end_b)
    if along == ROUND:
        axis = round_axis(P, tri, *ends)
    else:
        axis = span_axis(P, *ends)
        if along == RULED:
            flat = axis is not None and max(_off_plane(P[e], axis) for e in ends) <= FLAT_END
            axis = None if flat else ruled_axis(P, tri, *ends)
    if axis is None:
        return None
    n = len(P)
    pts, fans = [P], []
    for k, loop in enumerate((*holes, *ends)):  # fans (b, a, centre)
        pts.append(P[loop].mean(axis=0)[None])
        fans.append(np.c_[np.roll(loop, -1), loop, np.full(len(loop), n + k)])
    Pa = np.concatenate(pts)
    allt = np.concatenate([tri, *fans])
    E, TE = edge_table(allt)
    en, noise = _edge_data(Pa, allt, E, TE)
    on = np.full(len(E), BRIDGED, np.int8)
    on[TE[: len(tri)]] = DOUBTFUL
    on[TE[: len(tri)] if sure is None else TE[: len(tri)][sure]] = SURE
    e1 = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    e1 /= np.linalg.norm(e1)
    body = Body(Pa, E, TE, en, noise, on, n, axis, np.stack([e1, np.cross(axis, e1)]), -np.inf,
                np.inf, along == ROUND)
    ha, hb = P[end_a] @ axis, P[end_b] @ axis
    inset = 1e-6 * float(hb.min() - ha.max())
    # from the first plane past each end loop to the plane through its bulk, as far as planes
    # still cut the wall all round; across an end that is not flat, as far as most of it is wall
    lo = _reach(body, float(ha.max()) + inset, float(np.median(ha)) + inset, 1.0)
    hi = _reach(body, float(hb.min()) - inset, float(np.median(hb)) - inset, 1.0)
    if along != SPAN and _off_plane(P[end_a], axis) > FLAT_END:
        lo = _reach(body, lo, float(ha.min()) + inset, WALL_SHARE)
    if along != SPAN and _off_plane(P[end_b], axis) > FLAT_END:
        hi = _reach(body, hi, float(hb.max()) - inset, WALL_SHARE)
    return replace(body, lo=lo, hi=hi)


def _reach(body: Body, inner: float, outer: float, least: float, steps: int = 20) -> float:
    """The station nearest ``outer`` whose section is on the wall (or over a hole inside it) by the
    share ``least``, from ``inner`` (bisection). Where that is less than all of it, by this share of
    the section at ``inner`` too: the tip of a slanted end is all wall, and no section."""

    def on_wall(h: float) -> tuple[float, float]:  # its length there, and the whole one
        got = _main_loop(body, h)
        if got is None:
            some = _pieces(body, h) if least < 1.0 else None
            if some is None:
                return 0.0, np.inf
            long = sum(float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()) for Q in some.Q)
            return long, long
        X, le = got
        end = (body.E[le] >= len(body.P) - 2).any(axis=1)  # on the fan of one of the two ends
        step = np.linalg.norm(np.roll(X, -1, axis=0) - X, axis=1)
        return float(step[~(end | np.roll(end, -1))].sum()), float(step.sum())

    full = on_wall(inner)[0] if least < 1.0 else 0.0

    def good(h: float) -> bool:
        on, long = on_wall(h)
        return on >= least * max(long, full)

    if good(outer):
        return outer
    for _ in range(steps):
        mid = 0.5 * (inner + outer)
        inner, outer = (mid, outer) if good(mid) else (inner, mid)
    return inner


def _main_loop(body: Body, h: float):
    """The loop that goes round the wall at the station ``h``: the only one, or the one with all
    but ``STRAY`` of what the plane cuts of the wall (beside a boss or a pocket)."""
    loops = slice_loops(body.P, body.E, body.TE, body.axis, h)
    if not loops:
        return None
    if len(loops) == 1:
        return loops[0]
    on = []
    for X, le in loops:
        real = (body.E[le] < body.n).all(axis=1)
        step = np.linalg.norm(np.roll(X, -1, axis=0) - X, axis=1)
        on.append(float(step[real & np.roll(real, -1)].sum()))
    k = int(np.argmax(on))
    return loops[k] if on[k] >= (1.0 - STRAY) * sum(on) else None


# -- one station ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Station:
    h: float
    Q: np.ndarray  # (k, 2), counter-clockwise about the axis
    on: np.ndarray  # (k,) as in ``Section``
    noise: np.ndarray
    side: float = 0.0  # positive: the facets face away from the axis

    @property
    def real(self) -> np.ndarray:
        """Per point: on a triangle of the wall."""
        return self.on != BRIDGED


@dataclass(frozen=True, slots=True)
class _Pieces:
    """What a plane cuts of the wall where openings part it: each piece with the outer side of the
    wall on its right, as a section round a wall whose facets face away from the axis."""

    h: float
    Q: list[np.ndarray]  # (k, 2) each
    on: list[np.ndarray]
    noise: list[np.ndarray]


def _pieces(body: Body, h: float) -> _Pieces | None:
    """The pieces of the wall itself at the station ``h``; ``None`` for a body whose sections are to
    be one loop (``Body.pieces``), or with a whole loop beside other pieces (a boss)."""
    parts, on, sag = [], [], []
    for X, le in (slice_loops(body.P, body.E, body.TE, body.axis, h) or []) if body.pieces else []:
        real = (body.E[le] < body.n).all(axis=1)
        if real.all():
            return None
        k0 = int(np.flatnonzero(~real)[0])
        X, le, real = (np.roll(x, -k0, axis=0) for x in (X, le, real))
        rim = np.flatnonzero(np.diff(np.r_[False, real, False].astype(np.int8)))
        for i, j in rim.reshape(-1, 2).tolist():
            Q, lk = X[i:j] @ body.frame.T, le[i:j]
            keep = np.r_[True, np.linalg.norm(np.diff(Q, axis=0), axis=1) > SAME_MM]
            Q, lk = Q[keep], lk[keep]
            if len(Q) < 2:
                continue
            t, nrm = np.diff(Q, axis=0), body.en[lk[1:]] @ body.frame.T
            way = 1 if float(np.sum(t[:, 1] * nrm[:, 0] - t[:, 0] * nrm[:, 1])) > 0.0 else -1
            parts.append(Q[::way])
            on.append(body.on[lk[::way]])
            sag.append(body.noise[lk[::way]])
    return _Pieces(h, parts, on, sag) if parts else None


def _joined(st: _Pieces, near: _Station) -> _Station | None:
    """The pieces in the order in which the section ``near`` passes them, one point that is not
    ``real`` between each and the next. ``None`` unless it passes them one after the other, all but
    ``STRAY`` of them (the tip of an end, which the next section does not reach)."""
    way = 1 if near.side > 0.0 else -1
    s, L = arc(near.Q)
    long = np.array([np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() for Q in st.Q])
    found, left = [], 0.0
    for k in np.argsort(-long, kind="stable").tolist():
        Q, on, noise = st.Q[k][::way], st.on[k][::way], st.noise[k][::way]
        a = _beside(near.Q, s, Q[0], Q[1] - Q[0])
        b = _beside(near.Q, s, Q[-1], Q[-1] - Q[-2])
        more = found if a is None or b is None else [*found, (a, b, Q, on, noise)]
        more = sorted(more, key=lambda f: (f[0] - more[0][0]) % L)
        places = np.array([(x - more[0][0]) % L for f in more for x in f[:2]])
        if len(more) == len(found) or (np.diff(places) <= 0.0).any():
            left += float(long[k])
        else:
            found = more
    if left > STRAY * float(long.sum()):
        return None
    after = [f[2][0] for f in (*found[1:], found[0])]
    pts = [X for f, b in zip(found, after, strict=True) for X in (f[2], 0.5 * (f[2][-1:] + b))]
    on = [x for f in found for x in (f[3], np.array([BRIDGED], np.int8))]
    sag = [x for f in found for x in (f[4], f[4][-1:])]
    return _Station(st.h, np.concatenate(pts), np.concatenate(on), np.concatenate(sag), near.side)


def _cubic(a: np.ndarray, b: np.ndarray, ta: np.ndarray, tb: np.ndarray, bend: float):
    """Points between ``a`` and ``b`` on the cubic with the unit tangents ``ta`` and ``tb`` there,
    of the speed at which it is nearly the arc between them."""
    t = np.arange(1, BRIDGE)[:, None] / BRIDGE
    m = float(np.linalg.norm(b - a))
    if bend > 1e-6:
        m *= 2.0 * np.tan(0.25 * min(bend, MOST_BEND)) / np.sin(0.5 * min(bend, MOST_BEND))
    return ((2 * t**3 - 3 * t**2 + 1) * a + (t**3 - 2 * t**2 + t) * m * ta
            + (3 * t**2 - 2 * t**3) * b + (t**3 - t**2) * m * tb)  # fmt: skip


def _beside(near: np.ndarray, s: np.ndarray, p: np.ndarray, way: np.ndarray) -> float | None:
    """The place on the closed polyline ``near`` (arc lengths ``s``) beside the point ``p``: the
    nearest where it runs the same ``way`` (the two sides of a thin tail run against each other);
    ``None`` when it does nowhere."""
    d = np.roll(near, -1, axis=0) - near
    size = np.maximum(np.linalg.norm(d, axis=1), 1e-300)
    t = np.clip(((p - near) * d).sum(axis=1) / size**2, 0.0, 1.0)
    off = np.linalg.norm(near + t[:, None] * d - p, axis=1)
    off[d @ way < ALONG * size * float(np.linalg.norm(way))] = np.inf
    i = int(np.argmin(off))
    return float(s[i] + t[i] * size[i]) if np.isfinite(off[i]) else None


def _as_beside(near: np.ndarray, a: np.ndarray, b: np.ndarray, ta: np.ndarray, tb: np.ndarray):
    """The points of the closed polyline ``near`` from its place beside ``a`` on to that beside
    ``b``, moved so that they lead from the one to the other; ``None`` without such places."""
    s, L = arc(near)
    places = [_beside(near, s, a, ta), _beside(near, s, b, tb)]
    if places[0] is None or places[1] is None:
        return None
    far = (places[1] - places[0]) % L
    x = (s - places[0]) % L
    on = np.argsort(x, kind="stable")
    on = on[(x[on] > 0.0) & (x[on] < far)]
    t = (x[on] / max(far, 1e-300))[:, None]
    a0, b0 = at(near, s, L, np.array(places))
    return near[on] + (1.0 - t) * (a - a0) + t * (b - b0)


def bridged(st: _Station, near: _Station | None = None) -> _Station | None:
    """The section ``st`` with each run of points that are not ``real`` replaced: by a cubic between
    the points beside it, tangent to the section there; where the run is longer than a corner's
    scale or turns like one, by what the bridged section ``near`` has there (when the whole is
    then about as long as that one). ``None`` when less than two points are real."""
    if st.real.all():
        return st
    if st.real.sum() < 2:
        return None
    k0 = int(np.flatnonzero(st.real & ~np.roll(st.real, 1))[0])  # start where a bridge ends
    Q, on, noise = (np.roll(x, -k0, axis=0) for x in (st.Q, st.on, st.noise))
    real = on != BRIDGED
    s, L = arc(Q)
    rim = np.flatnonzero(np.diff(np.r_[False, real, False].astype(np.int8)))
    runs = rim.reshape(-1, 2).tolist()  # the real ones: from, to (not included)

    def tangent(end: int, room: float, side: float, chord: np.ndarray) -> np.ndarray:
        """Of the wall at the point ``end``, along the section, from ``room`` mm of it at most."""
        c = float(np.linalg.norm(chord))
        d = min(RUN_UP * c, room)
        v = side * (at(Q, s, L, np.array([s[end] + side * d]))[0] - Q[end])
        size = float(np.linalg.norm(v))
        return v / size if size > 0.0 else chord / max(c, 1e-300)

    def closed(near: _Station | None) -> _Station:
        pts, told, sag = [], [], []
        for k, (i, j) in enumerate(runs):
            i2, j2 = runs[(k + 1) % len(runs)]
            a, b = Q[j - 1], Q[i2]
            ta = tangent(j - 1, float(s[j - 1] - s[i]), -1.0, b - a)
            tb = tangent(i2, float(s[j2 - 1] - s[i2]), 1.0, b - a)
            bend = float(np.arccos(np.clip(ta @ tb, -1.0, 1.0)))
            wide = np.linalg.norm(b - a) > ANCHOR_SHARE * L or bend > CORNER_TURN
            X = _as_beside(near.Q, a, b, ta, tb) if wide and near is not None else None
            X = _cubic(a, b, ta, tb, bend) if X is None else X
            pts += [Q[i:j], X]
            told += [on[i:j], np.full(len(X), BRIDGED, np.int8)]
            sag += [noise[i:j], np.full(len(X), max(noise[j - 1], noise[i2]))]
        return replace(st, Q=np.concatenate(pts), on=np.concatenate(told),
                       noise=np.concatenate(sag))  # fmt: skip

    if near is not None:
        out, long = closed(near), arc(near.Q)[1]
        if long <= LIKE * arc(out.Q)[1] <= LIKE**2 * long:
            return out
    return closed(None)


def _bridged_all(raw: list[_Station | _Pieces], spare: list[bool]) -> list[_Station] | None:
    """The stations with their holes bridged, from the one with the most wall on it outwards, each
    with the help of the one before; ``None`` without one that is a loop, or where another cannot be
    bridged or its pieces not joined (the one before it is too far off), unless it is ``spare``."""
    share = []
    for r in raw:
        if isinstance(r, _Pieces):
            share.append(-1.0)
            continue
        step = np.linalg.norm(np.roll(r.Q, -1, axis=0) - r.Q, axis=1)
        share.append(float(step[r.real & np.roll(r.real, -1)].sum()) / float(step.sum()))
    k0 = int(np.argmax(share))
    if share[k0] < 0.0:
        return None
    out: list[_Station | None] = [None] * len(raw)
    out[k0] = bridged(raw[k0])
    for order in (range(k0 + 1, len(raw)), range(k0 - 1, -1, -1)):
        near = out[k0]
        for k in order:
            r = raw[k]
            if near is not None and isinstance(r, _Pieces):
                r = _joined(r, near)
            out[k] = None if near is None or r is None else bridged(r, near)
            near = near if out[k] is None and spare[k] else out[k]
    out = [r for r, s in zip(out, spare, strict=True) if r is not None or not s]
    return None if any(r is None for r in out) else out


def _station(body: Body, h: float, room: float = 0.0) -> _Station | _Pieces | None:
    """The section at ``h``, or where the plane cuts one loop within a third of ``room`` of it,
    repeated points dropped, its holes not yet bridged; else its pieces. ``None`` when there is no
    such plane, and the sections of ``body`` are to be one loop."""
    got = None
    for x in h + room * np.array([0.0, 0.01, -0.01, 0.1, -0.1, 0.3, -0.3]):
        got = _main_loop(body, float(x)) if body.lo <= x <= body.hi else None
        if got is not None:
            h = float(x)
            break
    if got is None:
        return _pieces(body, h)
    X, le = got
    Q = X @ body.frame.T
    step = np.linalg.norm(np.roll(Q, -1, axis=0) - Q, axis=1)
    keep = step > 1e-12 * max(float(step.sum()), 1e-300)
    Q, le = Q[keep], le[keep]
    if len(Q) < DEGREE + 2:
        return None
    area = 0.5 * float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))
    if area < 0.0:
        Q, le = Q[::-1], le[::-1]
    real = body.on[le] != BRIDGED
    t = np.roll(Q, -1, axis=0) - np.roll(Q, 1, axis=0)
    nrm = body.en[le] @ body.frame.T
    side = float(np.sum((t[:, 1] * nrm[:, 0] - t[:, 0] * nrm[:, 1])[real]))
    return _Station(h, Q, body.on[le], body.noise[le], side)


def cut_sections(body: Body, heights: np.ndarray, target: float,
                 outward: bool | None = None, spare: np.ndarray | None = None):  # fmt: skip
    """The sections at the stations ``heights`` (sorted), anchored consistently: the section
    whose largest end turns the most fixes the anchor; each neighbour, outwards from it,
    takes its candidate end nearest the previous anchor. u is the arc length from the anchor by the
    section's length, but the corners that the sections share are at one u (``anchors.followed``).
    ``(sections, outward)``: ``outward`` whether the facets face away from the axis (the sections
    run counter-clockwise about it; else clockwise). ``None`` when a station does not cut one
    loop, unless it is ``spare`` (per station): it is then left out."""
    gap = np.diff(np.r_[body.lo, heights, body.hi]).clip(0.0)
    room = np.minimum(gap[:-1], gap[1:])
    raw = [_station(body, float(h), float(r)) for h, r in zip(heights, room, strict=True)]
    left = [False] * len(raw) if spare is None else spare.tolist()
    raw, left = map(list, zip(*[(r, s) for r, s in zip(raw, left, strict=True)
                                if r is not None or not s], strict=True))  # fmt: skip
    raw = None if any(r is None for r in raw) else _bridged_all(raw, left)
    if raw is None:
        return None
    if outward is None:  # the facets' normals against the outer side of the loops
        outward = sum(r.side for r in raw) > 0.0
    cand = [candidates(r.Q) for r in raw]
    k0 = int(np.argmax([c[1][0] if len(c[0]) else -np.inf for c in cand]))
    if not len(cand[k0][0]):
        return None
    pick = {k0: int(cand[k0][0][0])}
    for step in (1, -1):
        k = k0 + step
        while 0 <= k < len(raw):
            prev = raw[k - step].Q[pick[k - step]]
            idx = cand[k][0][:ENDS]
            if not len(idx):
                return None
            pick[k] = int(idx[np.argmin(np.linalg.norm(raw[k].Q[idx] - prev, axis=1))])
            k += step
    out, places, turns = [], [], []
    for k, r in enumerate(raw):
        i, corner = anchor(r.Q, pick[k], cand[k][2], r.noise, target)
        s, L = arc(r.Q)
        ends = cand[k][0]
        other = apart(s[ends], s[i], L) > 0.5 * cand[k][2]
        way = np.mod(s[ends][other] - s[i], L) / L
        X, on = r.Q @ body.frame + r.h * body.axis, r.on
        if not outward:  # clockwise: u runs the other way, from the same anchor
            X, on, i, way = X[::-1], on[::-1], len(X) - 1 - i, 1.0 - way
        X, on = np.roll(X, -i, axis=0), np.roll(on, -i)
        s, L = arc(X)
        out.append(Section(r.h, X, s / L, corner, L, float(r.noise[r.real].max()), on))
        places.append(way)
        turns.append(cand[k][1][other])
    corners = followed(places, turns, k0)
    if corners.shape[1]:
        same = np.median(corners, axis=0)
        out = [replace(sc, u=shared(sc.u, c, same)) for sc, c in zip(out, corners, strict=True)]
    return out, outward


__all__ = ["BRIDGED", "DOUBTFUL", "ROUND", "RULED", "SPAN", "SURE", "Body", "Section", "bridged",
           "cut_sections", "edge_table", "slice_loop", "tube_body"]  # fmt: skip

"""S4 for pairs of planar polygonal faces, decided exactly (report 35, roadmap item 2).

Mode 1's faceted and mixed solids carry hundreds to tens of thousands of planar faces with
straight edges (mesh triangles, merged coplanar regions). The sampled frozen rule
(``selfint``) is built for curved faces; on these it reached its time cap, its sample cap, left
near-contact pairs open, or was not run above 2000 faces. A planar polygonal face is tiled
exactly by its triangles (``kernel.polyfaces``), so each pair of triangles of two different
faces is decided in closed form, by how many nodes the two share (nodes are topological:
a vertex, or a point of a shared edge):

- **none**: the exact distance ``d`` between the triangles (the minimum over edge-triangle
  distances, which includes the plane crossing of each edge). ``d >= clear_margin`` plus both
  faces' tolerances: clear with margin ``d``; ``d <= touch``: a contact (a witness, verified on
  the faces by the kernel); in between: a near-contact, inconclusive;
- **an edge** (two nodes): the triangles lie in half-planes bounded by the edge's line, at the
  fold angle ``theta`` between them. For ``x`` in one triangle at distance ``r`` from the line,
  ``dist(x, other) >= r sin(min(theta, 90 deg))``, so they meet only on the edge when
  ``theta > 0``, and beyond the band ``(clear_margin + both tolerances) / sin theta`` they are
  ``clear_margin`` apart. Clear when that band is at most ``band_cap`` (the frozen rule's own
  near band at level 0, ``rho_h h_rel diag``: what lies within it is attributed to the shared
  boundary, as there); a fold closed to within ``touch``: a contact; else inconclusive;
- **a vertex** (one node): each triangle is a planar sector at the vertex, a great-circle arc
  of directions. With ``alpha`` the angular distance between the two arcs,
  ``dist(x, other) >= |x - v| sin(min(alpha, 90 deg))``: clear on the same band rule;
  arcs that cross: the triangles overlap along the common direction (a contact); else
  inconclusive.

The frozen rule's ``wedge_min_deg`` limits what sampling resolves; the angles here are exact
(floating-point evaluation of the vertex coordinates), so only the band limits them.

Every contact is verified on the B-Rep faces (exact point-to-face distance of the witness to
both faces ``<= touch``); an unverified one is inconclusive, never clear. A planar face cannot
fold onto itself: its own wires are BRepCheck's (S1). Pairs of non-polygonal faces, or of a
polygonal and a non-polygonal face, stay with the frozen rule.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ..core.errors import KernelError
from ..kernel import ShapeHandle
from ..kernel.polyfaces import PolygonFaces
from ..kernel.selfint import SIGeometry
from .selfint import CLEAR, INCONCLUSIVE, INTERSECTING, SIParams

MAX_CANDIDATES = 40_000_000  # triangle pairs after the box test (memory: chunks of CHUNK)
CHUNK = 200_000


# -- vectorised closest distances (rows: one triangle pair each) -------------------------------


def _seg_seg(p1, q1, p2, q2, points: bool = False):
    """Distance between segments [p1, q1] and [p2, q2] (Ericson 5.1.9, vectorised); with
    ``points`` also the closest points on each."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    den = a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(den > 1e-30 * np.maximum(a * e, 1e-300), np.clip((b * f - c * e) / den, 0, 1),
                     0.0)  # fmt: skip
        t = np.where(e > 0, (b * s + f) / e, 0.0)
        s = np.where(t < 0, np.where(a > 0, np.clip(-c / a, 0, 1), 0.0), s)
        s = np.where(t > 1, np.where(a > 0, np.clip((b - c) / a, 0, 1), 0.0), s)
    t = np.clip(t, 0, 1)
    c1, c2 = p1 + d1 * s[:, None], p2 + d2 * t[:, None]
    d = np.linalg.norm(c1 - c2, axis=1)
    return (d, c1, c2) if points else d


def _pt_tri(p, a, b, c) -> np.ndarray:
    """Distance from points ``p`` to triangles ``(a, b, c)``."""
    n = np.cross(b - a, c - a)
    nn = np.einsum("ij,ij->i", n, n)
    ok = nn > 1e-300
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.einsum("ij,ij->i", p - a, n) / np.sqrt(np.where(ok, nn, 1.0))
    q = p - h[:, None] * n / np.sqrt(np.where(ok, nn, 1.0))[:, None]
    inside = ok.copy()
    for u, v in ((a, b), (b, c), (c, a)):
        inside &= np.einsum("ij,ij->i", np.cross(v - u, q - u), n) >= 0
    edge = np.minimum.reduce([_seg_seg(p, p, u, v) for u, v in ((a, b), (b, c), (c, a))])
    return np.where(inside, np.abs(h), edge)


def _seg_tri(s0, s1, a, b, c) -> np.ndarray:
    """Distance from segments to triangles: endpoints, the three sides and the plane crossing."""
    n = np.cross(b - a, c - a)
    o0 = np.einsum("ij,ij->i", s0 - a, n)
    o1 = np.einsum("ij,ij->i", s1 - a, n)
    sides = [_seg_seg(s0, s1, u, v) for u, v in ((a, b), (b, c), (c, a))]
    out = np.minimum.reduce([_pt_tri(s0, a, b, c), _pt_tri(s1, a, b, c), *sides])
    cross = (o0 * o1 <= 0) & (o0 != o1)
    if cross.any():
        t = np.where(cross, o0 / np.where(cross, o0 - o1, 1.0), 0.0)
        x = s0 + (s1 - s0) * t[:, None]
        out = np.where(cross, np.minimum(out, _pt_tri(x, a, b, c)), out)
    return out


def tri_tri_distance(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Exact distance between triangles ``X[k]`` and ``Y[k]`` (``(k, 3, 3)``), 0 if they meet."""
    out = np.full(len(X), np.inf)
    for P, Q in ((X, Y), (Y, X)):
        for i in range(3):
            s0, s1 = P[:, i], P[:, (i + 1) % 3]
            out = np.minimum(out, _seg_tri(s0, s1, Q[:, 0], Q[:, 1], Q[:, 2]))
    return out


# -- candidate pairs ----------------------------------------------------------------------------


def candidate_pairs(A: np.ndarray, face: np.ndarray, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangle pairs of different faces whose boxes, grown by ``gap``, overlap (sweep and
    prune along the widest axis). Every pair closer than ``gap`` is among them (exact boxes)."""
    lo, hi = A.min(axis=1), A.max(axis=1)
    ax = int(np.argmax(hi.max(axis=0) - lo.min(axis=0)))
    o = np.argsort(lo[:, ax], kind="stable")
    los, his, fo = lo[o], hi[o], face[o]
    ends = np.searchsorted(los[:, ax], his[:, ax] + gap, side="right")
    n = len(o)
    cnt = np.maximum(ends - np.arange(n) - 1, 0)
    if int(cnt.sum()) > MAX_CANDIDATES:
        raise OverflowError(f"{int(cnt.sum())} candidate triangle pairs > {MAX_CANDIDATES}")
    ia_out, ja_out = [], []
    start = 0
    while start < n:
        stop, tot = start, 0
        while stop < n and (tot == 0 or tot + cnt[stop] <= CHUNK):
            tot += cnt[stop]
            stop += 1
        rows = np.arange(start, stop)
        c = cnt[rows]
        ia = np.repeat(rows, c)
        off = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        ja = ia + 1 + off
        keep = fo[ia] != fo[ja]
        for k in range(3):
            keep &= (los[ja, k] <= his[ia, k] + gap) & (los[ia, k] <= his[ja, k] + gap)
        ia_out.append(o[ia[keep]])
        ja_out.append(o[ja[keep]])
        start = stop
    if not ia_out:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(ia_out), np.concatenate(ja_out)


# -- pairs sharing nodes -------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def fold_angle(p, q, a, b) -> np.ndarray:
    """Angle (rad) between triangles (p, q, a) and (p, q, b) along their shared edge pq:
    0 when folded onto each other, pi when coplanar on opposite sides."""
    e = _unit(q - p)

    def side(x):
        w = x - p
        return _unit(w - np.einsum("ij,ij->i", w, e)[:, None] * e)

    cosang = np.clip(np.einsum("ij,ij->i", side(a), side(b)), -1.0, 1.0)
    return np.arccos(cosang)


def _arc_contains(x, u0, u1) -> bool:
    """Is unit direction ``x`` on the short great-circle arc from ``u0`` to ``u1``?"""
    n = np.cross(u0, u1)
    if np.linalg.norm(n) <= 1e-15:
        return bool(np.dot(x, u0) >= 1 - 1e-15)
    return (np.dot(np.cross(u0, x), n) >= -1e-15 and np.dot(np.cross(x, u1), n) >= -1e-15
            and np.dot(x, u0 + u1) > 0)  # fmt: skip


def _point_arc_angle(x, u0, u1) -> float:
    n = np.cross(u0, u1)
    nn = np.linalg.norm(n)
    best = min(math.acos(np.clip(np.dot(x, u0), -1, 1)), math.acos(np.clip(np.dot(x, u1), -1, 1)))
    if nn > 1e-15:
        n = n / nn
        f = x - np.dot(x, n) * n
        if np.linalg.norm(f) > 1e-15:
            f = f / np.linalg.norm(f)
            if _arc_contains(f, u0, u1):
                best = min(best, math.asin(np.clip(abs(np.dot(x, n)), 0, 1)))
    return best


def sector_gap(v, a1, a2, b1, b2) -> tuple[float, np.ndarray | None]:
    """Angular distance between the sectors of triangles (v, a1, a2) and (v, b1, b2) at their
    shared vertex ``v``; 0 and a common direction when the sectors overlap."""
    ua = [_unit(a1 - v), _unit(a2 - v)]
    ub = [_unit(b1 - v), _unit(b2 - v)]
    na, nb = np.cross(*ua), np.cross(*ub)
    m = np.cross(na, nb)
    cands = []
    if np.linalg.norm(m) > 1e-12 * max(np.linalg.norm(na) * np.linalg.norm(nb), 1e-300):
        x = m / np.linalg.norm(m)
        cands = [x, -x]
    else:  # coplanar sectors: an end direction of one inside the other
        cands = [*ua, *ub]
    for x in cands:
        if _arc_contains(x, *ua) and _arc_contains(x, *ub):
            return 0.0, x
    gap = min([_point_arc_angle(u, *ub) for u in ua] + [_point_arc_angle(u, *ua) for u in ub])
    return gap, None


def _contains_v(x, u0, u1, n) -> np.ndarray:
    eps = -1e-15
    return ((np.einsum("ij,ij->i", np.cross(u0, x), n) >= eps)
            & (np.einsum("ij,ij->i", np.cross(x, u1), n) >= eps)
            & (np.einsum("ij,ij->i", x, u0 + u1) > 0))  # fmt: skip


def _arc_angle_v(x, u0, u1) -> np.ndarray:
    """Angle from unit directions ``x`` to the short arcs ``u0``-``u1`` (vectorised)."""
    best = np.minimum(np.arccos(np.clip(np.einsum("ij,ij->i", x, u0), -1, 1)),
                      np.arccos(np.clip(np.einsum("ij,ij->i", x, u1), -1, 1)))  # fmt: skip
    n = np.cross(u0, u1)
    nn = np.linalg.norm(n, axis=1)
    nh = n / np.maximum(nn, 1e-300)[:, None]
    h = np.einsum("ij,ij->i", x, nh)
    f = x - h[:, None] * nh
    fn = np.linalg.norm(f, axis=1)
    fh = f / np.maximum(fn, 1e-300)[:, None]
    foot = (nn > 1e-15) & (fn > 1e-15) & _contains_v(fh, u0, u1, n)
    return np.where(foot, np.minimum(best, np.arcsin(np.clip(np.abs(h), 0, 1))), best)


def sector_gaps(v, a1, a2, b1, b2) -> np.ndarray:
    """``sector_gap`` vectorised (the angle only): 0 where the sectors overlap."""
    ua1, ua2, ub1, ub2 = (_unit(x - v) for x in (a1, a2, b1, b2))
    na, nb = np.cross(ua1, ua2), np.cross(ub1, ub2)
    m = np.cross(na, nb)
    mn = np.linalg.norm(m, axis=1)
    noncop = mn > 1e-12 * np.maximum(np.linalg.norm(na, axis=1) * np.linalg.norm(nb, axis=1),
                                     1e-300)  # fmt: skip
    x = m / np.maximum(mn, 1e-300)[:, None]
    ov = np.where(
        noncop,
        (_contains_v(x, ua1, ua2, na) & _contains_v(x, ub1, ub2, nb))
        | (_contains_v(-x, ua1, ua2, na) & _contains_v(-x, ub1, ub2, nb)),
        _contains_v(ub1, ua1, ua2, na) | _contains_v(ub2, ua1, ua2, na)
        | _contains_v(ua1, ub1, ub2, nb) | _contains_v(ua2, ub1, ub2, nb),
    )
    gap = np.minimum.reduce([_arc_angle_v(ua1, ub1, ub2), _arc_angle_v(ua2, ub1, ub2),
                             _arc_angle_v(ub1, ua1, ua2), _arc_angle_v(ub2, ua1, ua2)])  # fmt: skip
    return np.where(ov, 0.0, gap)


def _ray_exit(v, x, tri) -> float:
    """Length of the ray ``v + t x`` (``t >= 0``) inside triangle ``tri`` (``v`` a vertex)."""
    others = [p for p in tri if np.linalg.norm(p - v) > 0]
    if len(others) != 2:
        return 0.0
    p, q = others
    d1, d2 = q - p, v - p
    M = np.column_stack([x, -d1])
    sol, *_ = np.linalg.lstsq(M, -d2, rcond=None)
    t, s = sol
    return float(t) if t > 0 and -1e-12 <= s <= 1 + 1e-12 else 0.0


# -- the check ------------------------------------------------------------------------------------


def planar_check(handle: ShapeHandle, pf: PolygonFaces, params: SIParams | None = None,
                 *, cancel_check=None) -> dict[str, Any]:  # fmt: skip
    """S4 over every pair of polygonal faces of ``handle`` (``pf``): ``verdict``, ``witnesses``,
    ``reasons``, ``margin_mm``, ``basis_counts`` and the undecided face pairs."""
    p = params or SIParams()
    cancel = cancel_check or (lambda: None)
    t0 = time.perf_counter()
    out: dict[str, Any] = {"verdict": CLEAR, "witnesses": [], "reasons": [], "margin_mm": None,
                           "n_faces": int(pf.polygonal.sum()),
                           "n_triangles": int(len(pf.tris))}  # fmt: skip
    if len(pf.tris) == 0:
        out.update(n_pairs=0, basis_counts={}, open_pairs=[], seconds=time.perf_counter() - t0)
        return out
    A = pf.points[pf.tris]
    tol = pf.tol
    gap = p.clear_margin + 2.0 * float(tol[pf.polygonal].max(initial=0.0))
    try:
        ia, ja = candidate_pairs(A, pf.face, gap)
    except OverflowError as exc:
        out.update(verdict=INCONCLUSIVE, reasons=[{"how": f"pair cap: {exc}"}], n_pairs=None,
                   basis_counts={}, open_pairs=[], seconds=time.perf_counter() - t0)  # fmt: skip
        return out
    cancel()
    S = pf.tris[ia][:, :, None] == pf.tris[ja][:, None, :]
    ns = S.sum(axis=(1, 2))
    counts = {"pairs_box": 0, "exact_distance": 0, "exact_edge_fold": 0, "exact_vertex_sector": 0}
    cand: list[tuple] = []  # (kind, i, j, detail) contacts to verify
    undecided: list[tuple] = []  # (fi, fj, how)
    margins: list[float] = []
    fi, fj = pf.face[ia], pf.face[ja]
    pair_tol = tol[fi] + tol[fj]
    # no shared node: exact distance
    z = np.flatnonzero(ns == 0)
    for s in range(0, len(z), CHUNK):
        cancel()
        k = z[s:s + CHUNK]
        d = tri_tri_distance(A[ia[k]], A[ja[k]])
        need = p.clear_margin + pair_tol[k]
        clear = d >= need
        counts["exact_distance"] += int(clear.sum())
        if clear.any():
            margins.append(float(d[clear].min()))
        for r in np.flatnonzero(~clear):
            kk = int(k[r])
            if d[r] <= p.touch:
                cand.append(("distance", kk, float(d[r])))
            else:
                why = (f"triangles {d[r]:.3g} mm apart, below the clear margin plus the faces' "
                       f"tolerances ({need[r]:.3g} mm)")
                undecided.append((int(fi[kk]), int(fj[kk]), why))
    # pairs sharing nodes: clear when the band where they may be closer than the clear margin
    # (plus tolerances) is within the frozen rule's own near band (attributed to the boundary)
    diag = float(np.linalg.norm(pf.points.max(axis=0) - pf.points.min(axis=0)))
    band_cap = p.rho_h * p.h_rel * diag
    out["band_cap_mm"] = band_cap

    def banded(angle, tol_pair):
        sn = np.sin(np.minimum(angle, 0.5 * math.pi))
        return (sn > 1e-12) & ((p.clear_margin + tol_pair) <= band_cap * sn)

    # a shared edge: the fold angle
    e2 = np.flatnonzero(ns == 2)
    if len(e2):
        Ti, Tj = pf.tris[ia[e2]], pf.tris[ja[e2]]
        Si = S[e2].any(axis=2)  # nodes of triangle i that are shared
        Sj = S[e2].any(axis=1)
        P_ = pf.points
        sh = np.array([Ti[r][Si[r]] for r in range(len(e2))])
        ai = Ti[~Si].reshape(-1)
        bj = Tj[~Sj].reshape(-1)
        th = fold_angle(P_[sh[:, 0]], P_[sh[:, 1]], P_[ai], P_[bj])
        ok = banded(th, pair_tol[e2])
        counts["exact_edge_fold"] += int(ok.sum())
        for r in np.flatnonzero(~ok):
            kk = int(e2[r])
            pq = P_[sh[r]]
            ra = _dist_line(P_[ai[r]], pq)
            rb = _dist_line(P_[bj[r]], pq)
            if math.sin(th[r]) * min(ra, rb) <= p.touch:
                cand.append(("fold", kk, (sh[r], int(ai[r]), int(bj[r]))))
            else:
                why = (f"fold angle {math.degrees(th[r]):.3g} deg at a shared edge: within the "
                       f"clear margin beyond the band cap {band_cap:.3g} mm")
                undecided.append((int(fi[kk]), int(fj[kk]), why))
    # a shared vertex: the sectors
    v1 = np.flatnonzero(ns == 1)
    P_ = pf.points
    if len(v1):
        Ti, Tj = pf.tris[ia[v1]], pf.tris[ja[v1]]
        Si, Sj = S[v1].any(axis=2), S[v1].any(axis=1)
        vv = Ti[Si]
        oa, ob = Ti[~Si].reshape(-1, 2), Tj[~Sj].reshape(-1, 2)
        g_all = sector_gaps(P_[vv], P_[oa[:, 0]], P_[oa[:, 1]], P_[ob[:, 0]], P_[ob[:, 1]])
        ok = banded(g_all, pair_tol[v1])
        counts["exact_vertex_sector"] += int(ok.sum())
        v1 = v1[~ok]
    for r in v1:  # what the vectorised test leaves: overlap or a narrow gap
        Ti, Tj = pf.tris[ia[r]], pf.tris[ja[r]]
        v = int(np.intersect1d(Ti, Tj)[0])
        a = [int(x) for x in Ti if x != v]
        b = [int(x) for x in Tj if x != v]
        g, x = sector_gap(P_[v], P_[a[0]], P_[a[1]], P_[b[0]], P_[b[1]])
        if banded(np.array([g]), pair_tol[[r]])[0]:  # the scalar test decides it after all
            counts["exact_vertex_sector"] += 1
            continue
        if x is not None:
            lam = min(_ray_exit(P_[v], x, P_[Ti]), _ray_exit(P_[v], x, P_[Tj]))
            if lam > p.touch:
                cand.append(("sector", int(r), (v, x, lam)))
                continue
        why = (f"sectors {math.degrees(g):.3g} deg apart at a shared vertex: within the clear "
               f"margin beyond the band cap {band_cap:.3g} mm")
        undecided.append((int(fi[r]), int(fj[r]), why))
    for r in np.flatnonzero(ns == 3):  # the same triangle in two faces
        cand.append(("same", int(r), None))
    counts["pairs_box"] = int(len(ia))
    wit, unverified = _verify(handle, pf, ia, ja, cand, p)
    undecided += unverified
    open_pairs = sorted({(a, b) for a, b, _ in undecided})
    out["witnesses"] = wit[:5]
    out["reasons"] = [{"pair": [a + 1, b + 1], "how": how} for a, b, how in undecided[:8]]
    out["verdict"] = INTERSECTING if wit else (INCONCLUSIVE if undecided else CLEAR)
    out["margin_mm"] = min(margins) if margins and out["verdict"] == CLEAR else None
    out.update(n_pairs=int(len(ia)), basis_counts=counts, open_pairs=open_pairs,
               seconds=time.perf_counter() - t0)  # fmt: skip
    return out


MAX_SAMPLED_FACES = 2000  # non-polygonal faces the frozen rule takes within its cap


def box_pairs(boxes: np.ndarray, faces, gap: float) -> list[tuple[int, int]]:
    """Pairs ``i < j`` with ``i`` or ``j`` in ``faces`` whose boxes are closer than ``gap``
    (boxes that contain the faces: a pair left out is at least ``gap`` apart)."""
    lo, hi = boxes[:, 0], boxes[:, 1]
    out = set()
    for i in faces:
        sep = np.maximum(lo - hi[i], lo[i] - hi).max(axis=1)
        for j in np.flatnonzero(sep < gap):
            if j != i:
                out.add((min(i, int(j)), max(i, int(j))))
    return sorted(out)


def absolute_s4(handle: ShapeHandle, *, time_cap_s: float = 90.0, params: SIParams | None = None,
                cancel_check=None) -> dict[str, Any]:  # fmt: skip
    """S4 without a reference (Mode 1): pairs of polygonal faces exactly (``planar_check``); the
    faces that are not polygonal and every pair with one of them, after an exact box test, by
    the exact stages of the other modes (``exact.settle``, report 37). So are the planar pairs
    whose triangles are closer than the margin and the tolerances of their edges together: these
    stages know where the faces end. The frozen sampled rule
    (``restricted_check``), until then the only one here, is asked when everything these leave
    open is a single face or a pair without a shared boundary and without a near-contact found:
    ``sampled`` in the result, an estimate. Not evaluated (inconclusive) when more than
    ``MAX_SAMPLED_FACES`` faces are not polygonal."""
    from ..kernel.facegeom import face_boxes
    from ..kernel.polyfaces import polygon_faces
    from .exact import settle
    from .selfint import restricted_check

    p = params or SIParams()
    t0 = time.perf_counter()
    n, settled, sampled = len(handle.index.faces), None, None
    try:
        pf = polygon_faces(handle)
    except KernelError:
        pf = None
    poly = pf.polygonal if pf is not None else np.zeros(n, bool)
    exact = (planar_check(handle, pf, p, cancel_check=cancel_check) if pf is not None and poly.any()
             else None)  # fmt: skip
    planar = exact  # what the triangles say, as long as it counts
    close = [tuple(sorted(ij)) for ij in exact["open_pairs"]] if exact else []
    rest = [int(k) for k in np.flatnonzero(~poly)]
    if len(rest) > MAX_SAMPLED_FACES:
        sampled = {"verdict": INCONCLUSIVE, "witnesses": [], "level": None, "seconds": 0.0,
                   "reasons": [f"not evaluated: {len(rest)} non-planar faces > "
                               f"{MAX_SAMPLED_FACES}"]}  # fmt: skip
    elif rest or close:
        pairs = box_pairs(face_boxes(handle), rest, p.clear_margin) if rest else []
        pairs = sorted({tuple(ij) for ij in pairs} | set(close))
        try:
            settled = settle(handle, rest, pairs, p, cancel_check or (lambda: None))
            left, undecided = settled.pop("left"), settled.pop("undecided")
        except KernelError as exc:
            left, undecided = [("face", k) for k in rest] + [("pair", *ij) for ij in pairs], pairs
            settled = {"verdict": INCONCLUSIVE, "witnesses": [], "open": len(left),
                       "reasons": [{"how": f"kernel failure: {exc.issue.message}"}]}  # fmt: skip
        close = [ij for ij in close if ij in undecided]
        if settled["verdict"] == INCONCLUSIVE and len(left) == settled["open"] and not close:
            sampled = restricted_check(
                handle, [c[1] for c in left if c[0] == "face"],
                [c[1:] for c in left if c[0] == "pair"], p, cancel_check=cancel_check,
                time_cap_s=time_cap_s)  # fmt: skip
        if exact and exact["open_pairs"] and exact["verdict"] == INCONCLUSIVE and not close:
            planar = None  # decided since
    parts = [r for r in (planar, sampled or settled) if r is not None]
    verdicts = {r["verdict"] for r in parts}
    verdict = (INTERSECTING if INTERSECTING in verdicts
               else INCONCLUSIVE if INCONCLUSIVE in verdicts else CLEAR)  # fmt: skip
    keys = ("verdict", "level", "seconds", "reasons", "witnesses")
    return {
        "verdict": verdict,
        "witnesses": [w for r in parts for w in r.get("witnesses", [])][:5],
        "reasons": [x for r in parts for x in r.get("reasons", [])][:8],
        "seconds": time.perf_counter() - t0,
        "planar_faces": int(poly.sum()),
        "planar": ({k: v for k, v in exact.items() if k != "open_pairs"} if exact else None),
        "sampled": ({k: sampled.get(k) for k in keys}
                    | {k: sampled.get(k, 0) for k in ("n_faces_checked", "n_pairs_checked")}
                    if sampled else None),
        "exact_stages": settled,
    }


def _dist_line(x, pq) -> float:
    e = pq[1] - pq[0]
    w = x - pq[0]
    return float(np.linalg.norm(w - np.dot(w, e) / max(np.dot(e, e), 1e-300) * e))


def _witness(pf: PolygonFaces, ia, ja, kind, r, det) -> np.ndarray | None:
    P_ = pf.points
    Ti, Tj = P_[pf.tris[ia[r]]], P_[pf.tris[ja[r]]]
    if kind == "same":
        return Ti.mean(axis=0)
    if kind == "sector":
        v, x, lam = det
        return P_[v] + 0.5 * lam * x
    if kind == "fold":
        sh, a, b = det
        m = P_[sh].mean(axis=0)
        e = P_[sh[1]] - P_[sh[0]]
        w = P_[a] - m
        n_in = w - np.dot(w, e) / np.dot(e, e) * e
        n_in /= max(np.linalg.norm(n_in), 1e-300)
        rho = min(_dist_line(m, P_[[sh[0], a]]), _dist_line(m, P_[[sh[1], a]]),
                  _dist_line(m, P_[[sh[0], b]]), _dist_line(m, P_[[sh[1], b]]))  # fmt: skip
        return m + 0.5 * rho * n_in
    return contact_point(Ti, Tj)


def contact_point(Ti: np.ndarray, Tj: np.ndarray) -> np.ndarray:
    """The point closest to both triangles among the features where their distance is
    attained: vertices, plane crossings of the sides, closest points of side pairs."""
    cands = [*Ti, *Tj]
    for P, Q in ((Ti, Tj), (Tj, Ti)):
        n = np.cross(Q[1] - Q[0], Q[2] - Q[0])
        for i in range(3):
            s0, s1 = P[i], P[(i + 1) % 3]
            o0, o1 = float(np.dot(s0 - Q[0], n)), float(np.dot(s1 - Q[0], n))
            if o0 * o1 <= 0 and o0 != o1:
                cands.append(s0 + (s1 - s0) * (o0 / (o0 - o1)))
    E = [(Ti[i], Ti[(i + 1) % 3]) for i in range(3)]
    F = [(Tj[i], Tj[(i + 1) % 3]) for i in range(3)]
    p1 = np.array([e[0] for e in E for _ in F])
    q1 = np.array([e[1] for e in E for _ in F])
    p2 = np.array([f[0] for _ in E for f in F])
    q2 = np.array([f[1] for _ in E for f in F])
    _, c1, c2 = _seg_seg(p1, q1, p2, q2, points=True)
    C = np.vstack([np.array(cands), c1, c2])

    def to(T):
        return _pt_tri(C, *(np.repeat(T[None, k], len(C), axis=0) for k in range(3)))

    return C[int(np.argmin(np.maximum(to(Ti), to(Tj))))]


def _verify(handle, pf, ia, ja, cand, p) -> tuple[list[dict], list[tuple]]:
    """Contacts confirmed on the B-Rep faces (exact point-to-face distance of the witness to
    both faces ``<= touch``, the witness away from every node both triangles share)."""
    if not cand:
        return [], []
    try:
        geo = SIGeometry(handle)
    except KernelError as exc:
        return [], [(int(pf.face[ia[r]]), int(pf.face[ja[r]]), f"kernel failure: {exc}")
                    for _, r, _ in cand]  # fmt: skip
    wit, bad = [], []
    for kind, r, det in cand:
        fi, fj = int(pf.face[ia[r]]), int(pf.face[ja[r]])
        x = _witness(pf, ia, ja, kind, r, det)
        shared = np.intersect1d(pf.tris[ia[r]], pf.tris[ja[r]])
        far = (x is not None and all(np.linalg.norm(x - pf.points[s]) > 10.0 * p.touch
                                     for s in shared))  # fmt: skip
        ok = False
        if x is not None and far:
            a, b = geo.foot(fi, x), geo.foot(fj, x)
            ok = a is not None and b is not None and max(a[0], b[0]) <= p.touch
        if ok:
            wit.append({"pair": [fi + 1, fj + 1], "witness": [float(c) for c in x],
                        "how": {"distance": "planar triangles meet (exact distance 0)",
                                "fold": "planar faces folded onto each other at a shared edge",
                                "sector": "planar faces overlap beyond a shared vertex",
                                "same": "the same triangle in two faces"}[kind]})  # fmt: skip
        else:
            bad.append((fi, fj, f"{kind} contact not verified on the faces"))
    return wit, bad


__all__ = ["MAX_SAMPLED_FACES", "absolute_s4", "box_pairs", "candidate_pairs", "contact_point",
           "fold_angle", "planar_check", "sector_gap", "sector_gaps", "tri_tri_distance"]

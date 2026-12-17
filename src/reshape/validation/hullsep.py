"""S4: exact hull separation of face pairs by Bezier subdivision (1.1).

The relative S4 check (``selfint_rel``) decides most components from base samples and motion
bounds; what it leaves undecided used to go to the sampled frozen rule, which cannot resolve gaps
below its sample spacing (thin walls of real parts). This module decides those pairs on the
**result geometry itself**:

- every face is split into its rational Bezier patches (``kernel.bezier``); a patch lies in the
  convex hull of its control points when all weights are positive (checked);
- two patches are **separated** when the boxes of their control points, or their projections on
  the line through their control-point centroids, are at least ``clear_margin`` apart (a
  separating axis of the two convex hulls: exact up to floating point);
- otherwise the larger patch is halved in u and v (de Casteljau in homogeneous coordinates) and the
  children are tested (the larger patch of each open pair is halved in u and v), up to
  ``MAX_ROUNDS`` rounds or ``MAX_ACTIVE`` open patch pairs;
- patches outside the face's trimmed (u, v) domain are dropped: a patch is kept when a corner or
  the centre of its (u, v) rectangle, grown by the bound of its position error, is inside the
  sampled pcurve polygon (even-odd rule) or a polygon segment, grown by its measured sag
  (twice the midpoint deviation from the pcurve), meets that rectangle (Liang-Barsky);
- for **adjacent** faces, a pair of patches that both lie within ``band`` of the shared edges or
  vertices is attributed to the shared boundary (``band`` at least ``(eps + clear_margin) /
  BAND_SAG_ROOM``, so that a patch beyond it is separable: 1.2): for each such patch, the
  distance of its closest control point to the boundary polyline plus its control-point box
  diagonal is at most ``band - sag``, so all its points are within ``band`` of the boundary
  (triangle inequality).

A pair is ``clear`` when every open patch pair is separated or attributed to the shared boundary
(basis ``exact_hull``: the convex hull property and separating axes; the boundary attribution
is the band rule of the relative check, with a band of at most ``band``). Anything else is
``undecided`` and goes on to the sampled fallback as before. Nothing here ever declares an
intersection.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..core.errors import KernelError
from ..kernel import ShapeHandle
from ..kernel.bezier import (
    FacePatches,
    edge_polyline,
    edge_wedge_deg,
    face_patches,
    shared_vertex_points,
)

CLEAR, UNDECIDED = "clear", "undecided"
MAX_ROUNDS = 60  # subdivision rounds per pair (one side of each open pair per round)
MIN_PATCH_MM = 1e-5  # no subdivision below this control-point box diagonal
MAX_ACTIVE = 1_000_000  # open patch pairs at one round
BAND_MIN_MM = 0.05  # smallest band attributed to a shared boundary
# a patch is attributed within ``band - sag`` of the polyline (sag = band / 10), and one beyond
# it must be ``clear_margin`` from the other face: from a nearly flat edge (sin(alpha / 2) ~ 1)
# that leaves an annulus that is neither, where subdivision never ends. The band is at least
# (eps + clear_margin) / 0.75, so that band - 2 sag exceeds the margin
BAND_SAG_ROOM = 0.75
CHUNK = 4_000_000  # pair-matrix entries per broadcast
PAIR_CHUNK = 100_000  # patch pairs per separation test
# R7: the stage and each pair are held to deterministic work budgets (patch-pair separation
# tests plus four per child patch made); the wall-clock caps of 1.1/1.2 (60 s per check, 4 s
# per pair) decided verdicts by machine load (SimJEB 479: three pairs at their time cap). The
# wall clock stays as a backstop of the stage only, far above what the work budget takes.
HULL_WORK = 15_000_000  # work units of the S4 stage: all undecided pairs of one check
HULL_PAIR_WORK = 3_000_000  # ... and per pair
HULL_BACKSTOP_S = 300.0  # wall-clock guard of the stage (reported as such, not a budget)
HULL_BUDGET_S = HULL_BACKSTOP_S  # 1.2 name, kept for callers
HULL_PAIR_S = 60.0  # wall-clock guard per pair
VERTEX_BAND_MM = 0.1  # band of a pair that shares only vertices (no wedge to measure)
HULL_REF_PATCH_MM = 0.01  # base patches refined below this and still open: a reference contact


@dataclass(frozen=True, slots=True)
class _Cells:
    P: np.ndarray  # (n, a, b, 4) homogeneous control points
    rect: np.ndarray  # (n, 4) u0, u1, v0, v1
    perr: np.ndarray  # (n, 2) bound of the rectangle's (u, v) position error
    X: np.ndarray  # (n, a * b, 3) Euclidean control points
    lo: np.ndarray
    hi: np.ndarray
    ctr: np.ndarray
    diag: np.ndarray

    @classmethod
    def of(cls, P: np.ndarray, rect: np.ndarray, perr: np.ndarray) -> _Cells:
        w = P[..., 3]
        if not (w > 0).all():
            raise ValueError("non-positive weight")
        X = (P[..., :3] / w[..., None]).reshape(len(P), -1, 3)
        lo, hi = X.min(1), X.max(1)
        return cls(P, rect, perr, X, lo, hi, X.mean(1), np.linalg.norm(hi - lo, axis=1))

    def __len__(self) -> int:
        return len(self.P)


def _split_axis(P: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """de Casteljau at 0.5 along ``axis`` (1: u, 2: v) of ``(n, a, b, 4)`` homogeneous nets."""
    Q = np.moveaxis(P, axis, 1)
    d = Q.shape[1] - 1
    left, right, cur = [Q[:, 0]], [Q[:, d]], Q
    for _ in range(d):
        cur = 0.5 * (cur[:, :-1] + cur[:, 1:])
        left.append(cur[:, 0])
        right.append(cur[:, -1])
    L, R = np.stack(left, axis=1), np.stack(right[::-1], axis=1)
    return np.moveaxis(L, 1, axis), np.moveaxis(R, 1, axis)


def _children(P: np.ndarray, rect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Four children per patch, ordered (parent, child): arrays of ``4 n`` patches."""
    L, R = _split_axis(P, 1)
    LL, LR = _split_axis(L, 2)
    RL, RR = _split_axis(R, 2)
    kids = np.stack([LL, LR, RL, RR], axis=1).reshape(-1, *P.shape[1:])
    u0, u1, v0, v1 = rect.T
    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    r = np.stack(
        [
            np.stack([u0, um, v0, vm], 1),
            np.stack([u0, um, vm, v1], 1),
            np.stack([um, u1, v0, vm], 1),
            np.stack([um, u1, vm, v1], 1),
        ],
        axis=1,
    )
    return kids, r.reshape(-1, 4)


def _crossings(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per point of ``p``: how many segments ``a -> b`` its ray towards +u crosses."""
    out = np.zeros(len(p), int)
    step = max(1, CHUNK // max(len(a), 1))
    for s in range(0, len(p), step):
        q = p[s : s + step, None, :]
        ya, yb = a[None, :, 1], b[None, :, 1]
        crosses = (ya <= q[..., 1]) != (yb <= q[..., 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (q[..., 1] - ya) / (yb - ya)
            x = a[None, :, 0] + t * (b[None, :, 0] - a[None, :, 0])
        out[s : s + step] = (crosses & (x > q[..., 0])).sum(1)
    return out


def _inside(pts: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Even-odd rule: is each (u, v) point inside the closed boundary given as segments?

    R7 (speed only, the same arithmetic): a segment can be crossed only by a point whose v lies
    in its v-span, so the segments are binned by v and each point is tested against its bin
    (bins from the same monotone formula for points and span ends, so no segment is missed).
    The brute-force test of every point against every segment was most of the hull stage's
    time (SimJEB 446: 7 of 11 s)."""
    out = np.zeros(len(pts), bool)
    if not len(segs):
        return ~out
    if not len(pts):
        return out
    a, b = segs[:, 0], segs[:, 1]
    lo, hi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    v0, v1 = float(lo.min()), float(hi.max())
    nb = int(np.clip(len(segs) // 4, 1, 4096))
    w = (v1 - v0) / nb
    if not w > 0.0 or nb == 1:
        return _crossings(pts, a, b) % 2 == 1

    def bin_of(v: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((v - v0) / w), 0, nb - 1).astype(np.int64)

    s0, s1 = bin_of(lo), bin_of(hi)
    cnt = s1 - s0 + 1
    seg_ids = np.repeat(np.arange(len(segs)), cnt)
    bins = np.repeat(s0, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    order = np.argsort(bins, kind="stable")
    seg_ids, bins = seg_ids[order], bins[order]
    start = np.searchsorted(bins, np.arange(nb + 1))
    py = pts[:, 1]
    live = np.flatnonzero((py >= v0) & (py <= v1))  # outside the v-span: no crossing at all
    pb = bin_of(py[live])
    for k in np.unique(pb):
        sel = live[pb == k]
        ids = seg_ids[start[k] : start[k + 1]]
        if len(ids):
            out[sel] = _crossings(pts[sel], a[ids], b[ids]) % 2 == 1
    return out


def _segments_hit(r: np.ndarray, seg: np.ndarray, grow: np.ndarray) -> np.ndarray:
    """Per rectangle: does any segment, grown by its ``grow``, meet it (Liang-Barsky on the
    rectangle inflated by the segment's ``grow``)?"""
    out = np.zeros(len(r), bool)
    lo, hi = seg.min(1) - grow[:, None], seg.max(1) + grow[:, None]
    step = max(1, CHUNK // max(len(seg), 1))
    for s0 in range(0, len(r), step):
        rr = r[s0 : s0 + step]
        ci, si = np.nonzero(
            (lo[None, :, 0] <= rr[:, None, 1])
            & (hi[None, :, 0] >= rr[:, None, 0])
            & (lo[None, :, 1] <= rr[:, None, 3])
            & (hi[None, :, 1] >= rr[:, None, 2])
        )
        if not len(ci):
            continue
        g = grow[si]
        x0, x1 = rr[ci, 0] - g, rr[ci, 1] + g
        y0, y1 = rr[ci, 2] - g, rr[ci, 3] + g
        ax, ay = seg[si, 0, 0], seg[si, 0, 1]
        dx, dy = seg[si, 1, 0] - ax, seg[si, 1, 1] - ay
        t0, t1 = np.zeros(len(ci)), np.ones(len(ci))
        ok = np.ones(len(ci), bool)
        for pk, qk in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
            zero = pk == 0
            ok &= ~(zero & (qk < 0))
            with np.errstate(divide="ignore", invalid="ignore"):
                rk = np.where(zero, 0.0, qk / np.where(zero, 1.0, pk))
            t0 = np.where(~zero & (pk < 0), np.maximum(t0, rk), t0)
            t1 = np.where(~zero & (pk > 0), np.minimum(t1, rk), t1)
        hit = ok & (t0 <= t1)
        np.logical_or.at(out, s0 + ci[hit], True)
    return out


def _in_domain(rect: np.ndarray, perr: np.ndarray, fp: FacePatches) -> np.ndarray:
    """Conservative: False only when the rectangle, grown by its position error, has no point
    inside the sampled trimming boundary and no boundary segment (grown by its sag) meets it."""
    if not len(fp.trim) or not len(rect):
        return np.ones(len(rect), bool)
    r = rect + np.stack([-perr[:, 0], perr[:, 0], -perr[:, 1], perr[:, 1]], 1)
    um, vm = 0.5 * (r[:, 0] + r[:, 1]), 0.5 * (r[:, 2] + r[:, 3])
    pts = np.concatenate(
        [
            np.stack(c, 1)
            for c in (
                (r[:, 0], r[:, 2]),
                (r[:, 0], r[:, 3]),
                (r[:, 1], r[:, 2]),
                (r[:, 1], r[:, 3]),
                (um, vm),
            )
        ]
    )
    keep = _inside(pts, fp.trim).reshape(5, -1).any(0)
    rest = np.flatnonzero(~keep)
    if len(rest):
        keep[rest] = _segments_hit(r[rest], fp.trim, fp.tsag + 1e-12)
    return keep


class _Boundary:
    """Shared edges and vertices of an adjacent pair as a dense point set (kd-tree)."""

    def __init__(self, pts: np.ndarray, sag: float, band: float) -> None:
        spacing = band / 8.0
        dense = [pts[:1]]
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
            dense.append(a + np.linspace(0.0, 1.0, n + 1)[1:, None] * (b - a))
        self.tree = cKDTree(np.vstack(dense))
        self.sag, self.band = sag, band

    def in_band(self, c: _Cells, idx: np.ndarray) -> np.ndarray:
        """Per entry of ``idx``: every point of that patch within ``band`` of the boundary (see
        the module doc)."""
        room = self.band - self.sag
        u, inv = np.unique(idx, return_inverse=True)
        small = c.diag[u] <= room
        out = np.zeros(len(u), bool)
        if small.any():
            X = c.X[u[small]]
            d = self.tree.query(X.reshape(-1, 3))[0].reshape(len(X), -1)
            out[small] = d.min(1) + c.diag[u[small]] <= room
        return out[inv]


def _separated(A: _Cells, B: _Cells, ia: np.ndarray, ib: np.ndarray, cm: float) -> np.ndarray:
    """Per patch pair: are the control-point hulls at least ``cm`` apart along a coordinate
    axis or along the line through the control-point centroids? (in chunks)"""
    out = np.empty(len(ia), bool)
    for s0 in range(0, len(ia), PAIR_CHUNK):
        a, b = ia[s0 : s0 + PAIR_CHUNK], ib[s0 : s0 + PAIR_CHUNK]
        gap = np.maximum(A.lo[a] - B.hi[b], B.lo[b] - A.hi[a]).max(1)
        sep = gap >= cm
        rest = np.flatnonzero(~sep)
        if len(rest):
            ra, rb = a[rest], b[rest]
            d = B.ctr[rb] - A.ctr[ra]
            n = np.linalg.norm(d, axis=1)
            ok = n > 0
            d[ok] /= n[ok, None]
            pa = np.einsum("nkj,nj->nk", A.X[ra], d).max(1)
            pb = np.einsum("nkj,nj->nk", B.X[rb], d).min(1)
            sep[rest] = ok & (pb - pa >= cm)
        out[s0 : s0 + PAIR_CHUNK] = sep
    return out


def _candidates(A: _Cells, B: _Cells, cm: float) -> tuple[np.ndarray, np.ndarray]:
    a_lo, a_hi = A.lo.min(0), A.hi.max(0)
    b_lo, b_hi = B.lo.min(0), B.hi.max(0)
    ka = np.flatnonzero(((A.lo <= b_hi + cm) & (A.hi >= b_lo - cm)).all(1))
    kb = np.flatnonzero(((B.lo <= a_hi + cm) & (B.hi >= a_lo - cm)).all(1))
    out_a, out_b = [], []
    step = max(1, CHUNK // max(len(kb), 1))
    for s in range(0, len(ka), step):
        a = ka[s : s + step]
        gap = np.maximum(A.lo[a, None] - B.hi[None, kb], B.lo[None, kb] - A.hi[a, None]).max(2)
        x, y = np.nonzero(gap < cm)
        out_a.append(a[x])
        out_b.append(kb[y])
    if not out_a:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(out_a), np.concatenate(out_b)


def _refine(
    A: _Cells,
    B: _Cells,
    fa: FacePatches,
    fb: FacePatches,
    cm: float,
    boundary: _Boundary | None,
    deadline: float,
    work_cap: float = math.inf,
) -> tuple[str, dict]:
    """Subdivide the larger patch of every open pair until all pairs are decided, within
    ``work_cap`` work units (separation tests + 4 per child patch; ``info["work"]``)."""
    ia, ib = _candidates(A, B, cm)
    info: dict = {"rounds": 0, "pairs_tested": 0, "work": 0}
    for rnd in range(MAX_ROUNDS + 1):
        if len(ia):
            sep = _separated(A, B, ia, ib, cm)
            info["pairs_tested"] += len(ia)
            info["work"] += len(ia)
            keep = ~sep
            if boundary is not None and keep.any():
                keep &= ~(boundary.in_band(A, ia) & boundary.in_band(B, ib))
            ia, ib = ia[keep], ib[keep]
        info["rounds"] = rnd
        if not len(ia):
            return CLEAR, info
        tiny = max(A.diag[ia].max(), B.diag[ib].max()) < MIN_PATCH_MM
        over = info["work"] + len(ia) * 8 > work_cap  # the next round's splits and tests
        late = time.perf_counter() > deadline
        if rnd == MAX_ROUNDS or len(ia) * 4 > MAX_ACTIVE or tiny or over or late:
            info.update(
                open_pairs=int(len(ia)),
                largest_open_patch_mm=float(max(A.diag[ia].max(), B.diag[ib].max())),
                why=(
                    "round cap"
                    if rnd == MAX_ROUNDS
                    else "pair cap"
                    if len(ia) * 4 > MAX_ACTIVE
                    else "patches below the size floor"
                    if tiny
                    else "work cap"
                    if over
                    else "time backstop"
                ),
            )
            pts = np.concatenate([A.ctr[ia], B.ctr[ib]])
            info["open_box_mm"] = [pts.min(0).round(4).tolist(), pts.max(0).round(4).tolist()]
            if boundary is not None:
                d = boundary.tree.query(pts)[0]
                info["open_distance_to_boundary_mm"] = [float(d.min()), float(d.max())]
            return UNDECIDED, info
        sa = A.diag[ia] >= B.diag[ib]  # split the larger patch of each pair
        info["work"] += 4 * (len(np.unique(ia[sa])) + len(np.unique(ib[~sa])))
        A, kids_a = _split_side(A, fa, ia[sa])
        B, kids_b = _split_side(B, fb, ib[~sa])
        ia = np.concatenate([kids_a.ravel(), np.repeat(ia[~sa], 4)])
        ib = np.concatenate([np.repeat(ib[sa], 4), kids_b.ravel()])
        ok = (ia >= 0) & (ib >= 0)
        ia, ib = ia[ok], ib[ok]
    return UNDECIDED, info


def _split_side(C: _Cells, fp: FacePatches, idx: np.ndarray) -> tuple[_Cells, np.ndarray]:
    """Split the patches ``idx``: the cells (the old ones followed by the children) and, per
    entry of ``idx``, the indices of its four children (``-1``: outside the trimmed domain)."""
    if not len(idx):
        return C, np.zeros((0, 4), int)
    used, inv = np.unique(idx, return_inverse=True)
    P, rect = _children(C.P[used], C.rect[used])
    perr = np.repeat(C.perr[used], 4, axis=0)
    keep = _in_domain(rect, perr, fp)
    child = np.full(len(P), -1)
    child[keep] = len(C) + np.arange(int(keep.sum()))
    if not keep.any():
        return C, child.reshape(len(used), 4)[inv]
    new = _Cells.of(P[keep], rect[keep], perr[keep])
    merged = _Cells(
        *(
            np.concatenate([getattr(C, f), getattr(new, f)])
            for f in ("P", "rect", "perr", "X", "lo", "hi", "ctr", "diag")
        )
    )
    return merged, child.reshape(len(used), 4)[inv]


class HullSeparation:
    """Bezier patches of the result's faces, built on demand and cached."""

    def __init__(self, result: ShapeHandle) -> None:
        self.result = result
        self._faces: dict[int, tuple[FacePatches, _Cells] | None] = {}
        self._edges: dict[tuple[int, float], np.ndarray] = {}

    def _face(self, k: int):
        if k not in self._faces:
            try:
                fp = face_patches(self.result, k)
                keep = _in_domain(fp.rect, fp.perr, fp)
                self._faces[k] = (fp, _Cells.of(fp.ctrl[keep], fp.rect[keep], fp.perr[keep]))
            except KernelError, ValueError:
                self._faces[k] = None
        return self._faces[k]

    def _edge(self, e: int, sag: float) -> np.ndarray:
        key = (e, sag)
        if key not in self._edges:
            self._edges[key] = edge_polyline(self.result, e, sag)
        return self._edges[key]

    def pair(
        self,
        i: int,
        j: int,
        cm: float,
        *,
        edges=(),
        vertices=(),
        band: float | None = None,
        time_cap_s: float = 5.0,
        work_cap: float = math.inf,
    ) -> tuple[str, dict]:
        """``clear`` or ``undecided`` for faces ``i`` and ``j`` of the result. Adjacent pairs
        pass their shared edge indices and vertex points and the band width. ``work_cap``:
        deterministic budget of the subdivision; ``time_cap_s``: wall-clock guard."""
        fi, fj = self._face(i), self._face(j)
        if fi is None or fj is None:
            return UNDECIDED, {"why": "no Bezier form (conversion failed or weight <= 0)"}
        boundary = None
        if band is not None:
            sag = band / 10.0
            pts = [self._edge(e, sag) for e in edges]
            pts += [np.asarray(v, float).reshape(1, 3) for v in vertices]
            if not pts:
                return UNDECIDED, {"why": "adjacent pair without a shared boundary"}
            boundary = _Boundary(np.vstack(pts), sag, band)
        try:
            status, info = _refine(fi[1], fj[1], fi[0], fj[0], cm, boundary,
                                   time.perf_counter() + time_cap_s, work_cap)  # fmt: skip
        except (ValueError, FloatingPointError) as exc:
            return UNDECIDED, {"why": f"subdivision failed: {exc}"}
        if band is not None:
            info["band_mm"] = band
        return status, info


# -- the S4 stage (used by ``selfint_rel``) -----------------------------------------------


def _hull_band(
    result: ShapeHandle, res_tol: dict, edges: list[int], i: int, j: int, cm: float, cap: float
) -> tuple[float, dict]:
    """Band of an adjacent pair attributed to its shared boundary (1.1): ``(eps + cm) /
    sin(alpha / 2)`` with ``eps`` twice the largest result tolerance of the shared edges and
    ``alpha`` the smallest angle between the faces along them (normals at the edge points), at
    least ``BAND_MIN_MM``, at most the near band of the relative check (``cap``). Faces that
    meet at a small angle can cross within their tolerances farther from the edge; that is the
    distance this band allows. Pairs sharing only vertices: ``VERTEX_BAND_MM``."""
    ids = result.index.edges
    eps = 2.0 * max([res_tol.get(ids[e], 0.0) for e in edges] or [0.0])
    if not edges:  # shared vertices only: faces converge on a point at an unmeasured angle
        return min(cap, VERTEX_BAND_MM), {"eps_mm": eps, "vertex_only": True}
    wedges = [w for w in (edge_wedge_deg(result, e, i, j) for e in edges) if w is not None]
    if not wedges:
        return min(cap, max(BAND_MIN_MM, 4.0 * eps)), {"eps_mm": eps, "wedge_deg": None}
    alpha = max(min(wedges), 0.5)
    band = (eps + cm) / min(math.sin(math.radians(alpha) / 2.0), BAND_SAG_ROOM)
    return min(cap, max(BAND_MIN_MM, band)), {"eps_mm": eps, "wedge_deg": min(wedges)}


def _boxes_meet(a, b, grow: float) -> bool:
    (alo, ahi), (blo, bhi) = np.asarray(a, float), np.asarray(b, float)
    return bool(((alo <= bhi + grow) & (blo <= ahi + grow)).all())


def hull_stage(result, rel, S, und_pairs, und_adj, p, cancel, res_tol, d) -> dict:
    """Exact hull separation (``hullsep``) of the undecided non-adjacent and adjacent pairs on
    the result; returns the decided pairs and a summary. Within ``HULL_WORK`` work units
    (``HULL_PAIR_WORK`` per pair, the base test of a pair included): deterministic, so the
    verdict does not depend on the machine's load; ``HULL_BACKSTOP_S`` only guards the wall time.

    An adjacent pair left open on the result is tested on the base with the same band: when
    the base pair is open as well, with patches refined below ``HULL_REF_PATCH_MM``, in a
    region that meets the result's open region grown by the faces' motion bounds, the
    near-contact exists in the reference: a reference contact (excluded and warned, D2)."""
    t0 = time.perf_counter()
    pair_edges, pair_vertices = rel.cache["adj"]
    hs = HullSeparation(result)
    hb = rel.cache.setdefault("hull_base", HullSeparation(rel.base))
    out = {"non_adjacent_cleared": [], "adjacent_cleared": [], "open": [], "budget_skipped": 0,
           "reference_contacts": [], "work": 0, "work_budget": HULL_WORK}  # fmt: skip
    for kind, pairs in (("non_adjacent", und_pairs), ("adjacent", und_adj)):
        for i, j in pairs:
            cancel()
            left = HULL_BACKSTOP_S - (time.perf_counter() - t0)
            work_left = HULL_WORK - out["work"]
            if work_left <= 0 or left <= 0:
                out["budget_skipped"] += 1
                out["backstop_reached"] = out.get("backstop_reached", False) or left <= 0
                continue
            cap = min(HULL_PAIR_WORK, work_left)
            band, binfo = None, {}
            if kind == "adjacent":
                rho = (p.rho_h * max(S[i].h_cov, S[j].h_cov)) if S is not None else 1.0
                band, binfo = _hull_band(result, res_tol, pair_edges.get((i, j), []), i, j,
                                         p.clear_margin, rho)  # fmt: skip
            # the result's own shared vertices: the base adjacency holds reference positions,
            # which the morph moved
            v_res = shared_vertex_points(result, i, j) if pair_vertices.get((i, j)) else []
            status, info = hs.pair(i, j, p.clear_margin, edges=pair_edges.get((i, j), []),
                                   vertices=v_res, band=band,
                                   time_cap_s=min(HULL_PAIR_S, left), work_cap=cap)  # fmt: skip
            out["work"] += int(info.get("work", 0))
            if status == CLEAR:
                out[f"{kind}_cleared"].append((i, j))
                continue
            if "open_box_mm" in info:  # the same region open on the reference: its contact
                bst, binf = hb.pair(i, j, p.clear_margin, edges=pair_edges.get((i, j), []),
                                    vertices=pair_vertices.get((i, j), []), band=band,
                                    time_cap_s=min(HULL_PAIR_S, max(left, 1.0)),
                                    work_cap=min(HULL_PAIR_WORK,
                                                 max(HULL_WORK - out["work"], 0)))  # fmt: skip
                out["work"] += int(binf.get("work", 0))
                if (bst != CLEAR and "open_box_mm" in binf
                        and binf.get("largest_open_patch_mm", 1.0) <= HULL_REF_PATCH_MM
                        and _boxes_meet(info["open_box_mm"], binf["open_box_mm"],
                                        float(d[i] + d[j]))):  # fmt: skip
                    within = (f"the shared boundary's band {band:.3g} mm" if band is not None
                              else f"the clear margin {p.clear_margin:.3g} mm")  # fmt: skip
                    out["reference_contacts"].append({
                        "pair": [rel.base.index.faces[i], rel.base.index.faces[j]],
                        "faces": [i + 1, j + 1], "adjacent": kind == "adjacent",
                        "d_ref_mm": p.clear_margin, "how": "hull: the reference pair is open "
                        f"in the same region (near-contact within {within} not resolved below "
                        f"{HULL_REF_PATCH_MM} mm)"})  # fmt: skip
                    continue
            if len(out["open"]) < 40:
                out["open"].append(
                    {
                        "faces": [i + 1, j + 1],
                        "kind": kind,
                        **binfo,
                        **{k: v for k, v in info.items() if k != "pairs_tested"},
                    }
                )
    out["seconds"] = time.perf_counter() - t0
    return out


__all__ = [
    "BAND_MIN_MM",
    "BAND_SAG_ROOM",
    "CLEAR",
    "UNDECIDED",
    "HullSeparation",
    "hull_stage",
]

"""S4: exact hull separation of face pairs by Bezier subdivision (1.1).

The relative S4 check (``selfint_rel``) decides most components from base samples and motion
bounds; what it leaves undecided used to go to the sampled frozen rule, which cannot resolve gaps
below its sample spacing (thin walls of real parts). This module decides those pairs on the
**result geometry itself**:

- every face is split into its rational Bezier patches (``kernel.bezier``); a patch lies in the
  convex hull of its control points when all weights are positive (checked);
- two patches are **separated** when the boxes of their control points, or their projections on
  the line through their control-point centroids, are at least ``clear_margin`` apart (a
  separating axis of the two convex hulls: exact up to floating point); 1.5: also on either
  patch's mean normal (the cross product of its control net's diagonals), the separating axis
  of two nearby, nearly parallel patches (thin walls, offset across a slope);
- otherwise the larger patch is halved in u and v (de Casteljau in homogeneous coordinates) and the
  children are tested (the larger patch of each open pair is halved in u and v), up to
  ``MAX_ROUNDS`` rounds or ``MAX_ACTIVE`` open patch pairs;
- patches outside the face's trimmed (u, v) domain are dropped: a patch is kept when a corner or
  the centre of its (u, v) rectangle, grown by the bound of its position error, is inside the
  sampled pcurve polygon (even-odd rule) or a polygon segment, grown by its measured sag
  (twice the midpoint deviation from the pcurve), meets that rectangle (Liang-Barsky);
- for **adjacent** faces, patches near what the faces share need only be apart (by more than
  ``TOUCH_MM``), not by the margin: no clearance can hold where two faces meet, and one that
  would be a contact is not separable at all (report 37). Near is the relative check's own near
  band (``rho``: inside it the wedge decides, not the margin), at least ``NEAR_BANDS`` bands;
- a pair of patches of adjacent faces that both lie within ``band`` of the shared edges or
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
from .adjcert import Adjacency, certified_pairs
from .trimdomain import _crossings, _in_domain, _inside, _segments_hit  # noqa: F401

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
# within this many bands of what two faces share, a gap below the clear margin is their meeting
# there, not a wall too thin (two edges leaving a corner in one direction part only as the
# square of the distance: SimJEB 345, 459): the faces must be apart by more than TOUCH_MM
# (the distance at which the frozen rule calls two faces touching)
NEAR_BANDS = 4.0
TOUCH_MM = 1e-5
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
    nrm: np.ndarray  # (n, 3) unit mean normal of the control net (zero when degenerate)

    @classmethod
    def of(cls, P: np.ndarray, rect: np.ndarray, perr: np.ndarray) -> _Cells:
        w = P[..., 3]
        if not (w > 0).all():
            raise ValueError("non-positive weight")
        G = P[..., :3] / w[..., None]
        X = G.reshape(len(P), -1, 3)
        lo, hi = X.min(1), X.max(1)
        nrm = np.cross(G[:, -1, -1] - G[:, 0, 0], G[:, -1, 0] - G[:, 0, -1])
        nn = np.linalg.norm(nrm, axis=1)
        nrm = np.where(nn[:, None] > 1e-300, nrm / np.where(nn > 1e-300, nn, 1.0)[:, None], 0.0)
        return cls(P, rect, perr, X, lo, hi, X.mean(1), np.linalg.norm(hi - lo, axis=1), nrm)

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


class _Boundary:
    """Shared edges and vertices of an adjacent pair as a dense point set (kd-tree). Each edge
    is its own polyline and each vertex its own point: joined end to end (as until 1.4), two
    separate shared edges had a straight segment between them, and an intersection along it
    was attributed to the shared boundary (S4-A)."""

    def __init__(self, polys: list[np.ndarray], sag: float, band: float,
                 reach: float = 0.0) -> None:  # fmt: skip
        spacing = band / 8.0
        dense = []
        for pts in polys:
            dense.append(pts[:1])
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
                dense.append(a + np.linspace(0.0, 1.0, n + 1)[1:, None] * (b - a))
        self.tree = cKDTree(np.vstack(dense))
        self.sag, self.band = sag, band
        self.reach = max(NEAR_BANDS * band, reach)

    def near(self, c: _Cells, idx: np.ndarray) -> np.ndarray:
        """Per entry of ``idx``: a patch wholly within ``reach`` of the boundary."""
        u, inv = np.unique(idx, return_inverse=True)
        d = self.tree.query(c.ctr[u])[0] + c.diag[u]
        return (d <= self.reach)[inv]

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
    axis, the line through the control-point centroids or either patch's mean normal? (in
    chunks)"""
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
            for nrm in (A.nrm, B.nrm):
                rest = rest[~sep[rest]]
                if not len(rest):
                    break
                ra, rb = a[rest], b[rest]
                n_ = nrm[ra] if nrm is A.nrm else nrm[rb]
                qa = np.einsum("nkj,nj->nk", A.X[ra], n_)
                qb = np.einsum("nkj,nj->nk", B.X[rb], n_)
                g = np.maximum(qb.min(1) - qa.max(1), qa.min(1) - qb.max(1))
                sep[rest] = (np.abs(n_).sum(1) > 0) & (g >= cm)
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
    extra=None,
    cert=None,
) -> tuple[str, dict]:
    """Subdivide the larger patch of every open pair until all pairs are decided, within
    ``work_cap`` work units (separation tests + 4 per child patch; ``info["work"]``). 1.5:
    ``extra(A, B, ia, ib)`` may decide further pairs (a relative bound: ``localbound``); how
    many it closed is ``info["extra_closed"]``; open pairs leave seeds (``info["seeds"]``:
    rectangle centres in each face's (u, v)) for the witness search."""
    ia, ib = _candidates(A, B, cm)
    info: dict = {"rounds": 0, "pairs_tested": 0, "work": 0, "extra_closed": 0}
    if boundary is not None:
        info.update(certified=0, near_apart=0, banded=0, width_mm=0.0)
    for rnd in range(MAX_ROUNDS + 1):
        if len(ia):
            sep = _separated(A, B, ia, ib, cm)
            info["pairs_tested"] += len(ia)
            info["work"] += len(ia)
            if extra is not None and not sep.all():
                rest = np.flatnonzero(~sep)
                more = extra(A, B, ia[rest], ib[rest])
                sep[rest[more]] = True
                info["extra_closed"] += int(more.sum())
            keep = ~sep
            if cert is not None and keep.any():  # S4-C: only their shared edge in common
                ok = certified_pairs(cert, fa, fb, A, B, ia, ib, np.flatnonzero(keep), info)
                keep[ok] = False
            if boundary is not None and keep.any():
                # beside what two faces share no clearance can hold; there they must not touch
                near = np.flatnonzero(keep & boundary.near(A, ia) & boundary.near(B, ib))
                apart = _separated(A, B, ia[near], ib[near], TOUCH_MM)
                info["near_apart"] += int(apart.sum())
                keep[near[apart]] = False
            if boundary is not None and keep.any():
                band = keep & boundary.in_band(A, ia) & boundary.in_band(B, ib)
                info["banded"] += int(band.sum())
                keep &= ~band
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
            pick = np.unique(np.linspace(0, len(ia) - 1, min(len(ia), 12)).astype(int))
            ra, rb = fa.native(A.rect[ia[pick]]), fb.native(B.rect[ib[pick]])
            seeds = np.column_stack([ra[:, 0] + ra[:, 1], ra[:, 2] + ra[:, 3],
                                     rb[:, 0] + rb[:, 1], rb[:, 2] + rb[:, 3]])  # fmt: skip
            info["seeds"] = (0.5 * seeds).tolist()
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
            for f in ("P", "rect", "perr", "X", "lo", "hi", "ctr", "diag", "nrm")
        )
    )
    return merged, child.reshape(len(used), 4)[inv]


class HullSeparation:
    """Bezier patches of the result's faces, built on demand and cached."""

    def __init__(self, result: ShapeHandle) -> None:
        self.result = result
        self._faces: dict[int, tuple[FacePatches, _Cells] | None] = {}
        self._edges: dict[tuple[int, float], np.ndarray] = {}
        self._tol: dict | None = None

    def _face(self, k: int):
        if k not in self._faces:
            try:
                fp = face_patches(self.result, k)
                keep = _in_domain(fp.rect, fp.perr, fp)
                self._faces[k] = (fp, _Cells.of(fp.ctrl[keep], fp.rect[keep], fp.perr[keep]))
            except KernelError, ValueError:
                self._faces[k] = None
        return self._faces[k]

    def _certificate(self, i: int, j: int, edges, vertices):
        """``adjcert.Adjacency.certify`` of the pair, or ``None`` where it does not apply."""
        from ..kernel.checks import entity_tolerances

        if self._tol is None:
            self._tol = entity_tolerances(self.result)
        ids = self.result.index.edges
        try:
            return Adjacency(self.result, i, j, edges, vertices,
                             lambda e: self._tol.get(ids[e], 0.0)).certify  # fmt: skip
        except (KernelError, ValueError, RuntimeError):
            return None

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
        near: float = 0.0,
        certify: bool = False,
        time_cap_s: float = 5.0,
        work_cap: float = math.inf,
    ) -> tuple[str, dict]:
        """``clear`` or ``undecided`` for faces ``i`` and ``j`` of the result. Adjacent pairs
        pass their shared edge indices and vertex points, the band width and ``near``, the
        distance within which they need only be apart (at least ``NEAR_BANDS`` bands). ``work_cap``:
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
            boundary = _Boundary(pts, sag, band, near)
        cert = self._certificate(i, j, edges, vertices) if certify and boundary else None
        try:
            status, info = _refine(fi[1], fj[1], fi[0], fj[0], cm, boundary,
                                   time.perf_counter() + time_cap_s, work_cap,
                                   cert=cert)  # fmt: skip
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


def judged_pair_edges(rel) -> dict[tuple[int, int], list[int]]:
    """Shared edges of each adjacent pair of the base, numbered on the judged shape
    (RelativeS4.edge_map: the STEP reader may add degenerate edges, report 35)."""
    pair_edges = rel.cache["adj"][0]
    m = getattr(rel, "edge_map", None)
    return pair_edges if m is None else {ij: [m[e] for e in es] for ij, es in pair_edges.items()}


def hull_stage(result, rel, S, und_pairs, und_adj, p, cancel, res_tol, d, hs=None) -> dict:
    """Exact hull separation (``hullsep``) of the undecided non-adjacent and adjacent pairs on
    the result; returns the decided pairs and a summary. Within ``HULL_WORK`` work units
    (``HULL_PAIR_WORK`` per pair, the base test of a pair included): deterministic, so the
    verdict does not depend on the machine's load; ``HULL_BACKSTOP_S`` only guards the wall time.

    An adjacent pair left open on the result is tested on the base with the same band: when
    the base pair is open as well, with patches refined below ``HULL_REF_PATCH_MM``, in a
    region that meets the result's open region grown by the faces' motion bounds, the
    near-contact exists in the reference: a reference contact (excluded and warned, D2).

    1.5: ``hs`` reuses the result's Bezier patches; per open pair ``out["seeds"]`` (rectangle
    centres in each face's (u, v)) and ``out["bands"]`` (the band of an adjacent pair) feed the
    witness search."""
    t0 = time.perf_counter()
    pair_edges, pair_vertices = rel.cache["adj"]
    res_edges = judged_pair_edges(rel)  # the same edges, numbered on the result
    hs = hs if hs is not None else HullSeparation(result)
    hb = rel.cache.setdefault("hull_base", HullSeparation(rel.base))
    out = {"non_adjacent_cleared": [], "adjacent_cleared": [], "open": [], "budget_skipped": 0,
           "adjacent_banded": 0, "adjacent_near": 0, "apart_below_margin": [],
           "reference_contacts": [], "work": 0, "work_budget": HULL_WORK, "seeds": {},
           "bands": {}}  # fmt: skip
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
            band, binfo, rho = None, {}, 0.0
            if kind == "adjacent":
                rho = (p.rho_h * max(S[i].h_cov, S[j].h_cov)) if S is not None else 1.0
                band, binfo = _hull_band(result, res_tol, res_edges.get((i, j), []), i, j,
                                         p.clear_margin, rho)  # fmt: skip
            # the result's own shared vertices: the base adjacency holds reference positions,
            # which the morph moved
            v_res = shared_vertex_points(result, i, j) if pair_vertices.get((i, j)) else []
            status, info = hs.pair(i, j, p.clear_margin, edges=res_edges.get((i, j), []),
                                   vertices=v_res, band=band, near=rho,
                                   time_cap_s=min(HULL_PAIR_S, left), work_cap=cap)  # fmt: skip
            out["work"] += int(info.get("work", 0))
            if status == CLEAR:
                out[f"{kind}_cleared"].append((i, j))
                if kind == "adjacent":  # S4-A: what cleared it (report 37)
                    out["adjacent_banded"] += info.get("banded", 0) > 0
                    out["adjacent_near"] += info.get("near_apart", 0) > 0
                continue
            out["bands"][(i, j)] = band
            if kind == "non_adjacent":  # S4-A: two questions, do they meet and are they apart
                # enough. Apart by less than the margin is no pass, but no contact either
                left_work = max(min(HULL_PAIR_WORK, HULL_WORK - out["work"]), 0)
                st, apart = hs.pair(i, j, TOUCH_MM, work_cap=left_work,
                                    time_cap_s=min(HULL_PAIR_S, max(left, 1.0)))  # fmt: skip
                out["work"] += int(apart.get("work", 0))
                if st == CLEAR:
                    info["why"] = (f"apart by more than {TOUCH_MM:g} mm but by less than the "
                                   f"clear margin of {p.clear_margin:g} mm")  # fmt: skip
                    out["apart_below_margin"].append((i, j))
            if "seeds" in info:
                out["seeds"][(i, j)] = info.pop("seeds")
            if "open_box_mm" in info:  # the same region open on the reference: its contact
                bst, binf = hb.pair(i, j, p.clear_margin, edges=pair_edges.get((i, j), []),
                                    vertices=pair_vertices.get((i, j), []), band=band, near=rho,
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
                        **{k: v for k, v in info.items() if k not in ("pairs_tested", "seeds")},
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
    "judged_pair_edges",
]

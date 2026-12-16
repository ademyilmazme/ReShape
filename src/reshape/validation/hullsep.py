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
  vertices is attributed to the shared boundary: each such patch has a control-point box
  diagonal of at most ``band / 2`` and a control point within ``band / 2 - sag`` of a point of
  the shared boundary polyline, so all its points are within ``band`` of the boundary.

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
CHUNK = 4_000_000  # pair-matrix entries per broadcast
PAIR_CHUNK = 100_000  # patch pairs per separation test
HULL_BUDGET_S = 45.0  # the S4 stage: all undecided pairs of one check
HULL_PAIR_S = 4.0  # ... and per pair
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


def _inside(pts: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Even-odd rule: is each (u, v) point inside the closed boundary given as segments?"""
    out = np.zeros(len(pts), bool)
    if not len(segs):
        return ~out
    a, b = segs[:, 0], segs[:, 1]
    step = max(1, CHUNK // max(len(segs), 1))
    for s in range(0, len(pts), step):
        p = pts[s : s + step, None, :]
        ya, yb = a[None, :, 1], b[None, :, 1]
        crosses = (ya <= p[..., 1]) != (yb <= p[..., 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (p[..., 1] - ya) / (yb - ya)
            x = a[None, :, 0] + t * (b[None, :, 0] - a[None, :, 0])
        out[s : s + step] = (crosses & (x > p[..., 0])).sum(1) % 2 == 1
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
        half = 0.5 * self.band
        u, inv = np.unique(idx, return_inverse=True)
        small = c.diag[u] <= half
        out = np.zeros(len(u), bool)
        if small.any():
            X = c.X[u[small]]
            d = self.tree.query(X.reshape(-1, 3))[0].reshape(len(X), -1)
            out[small] = d.min(1) <= half - self.sag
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
) -> tuple[str, dict]:
    """Subdivide the larger patch of every open pair until all pairs are decided."""
    ia, ib = _candidates(A, B, cm)
    info: dict = {"rounds": 0, "pairs_tested": 0}
    for rnd in range(MAX_ROUNDS + 1):
        if len(ia):
            sep = _separated(A, B, ia, ib, cm)
            info["pairs_tested"] += len(ia)
            keep = ~sep
            if boundary is not None and keep.any():
                keep &= ~(boundary.in_band(A, ia) & boundary.in_band(B, ib))
            ia, ib = ia[keep], ib[keep]
        info["rounds"] = rnd
        if not len(ia):
            return CLEAR, info
        tiny = max(A.diag[ia].max(), B.diag[ib].max()) < MIN_PATCH_MM
        if rnd == MAX_ROUNDS or len(ia) * 4 > MAX_ACTIVE or tiny or time.perf_counter() > deadline:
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
                    else "time cap"
                ),
            )
            pts = np.concatenate([A.ctr[ia], B.ctr[ib]])
            info["open_box_mm"] = [pts.min(0).round(4).tolist(), pts.max(0).round(4).tolist()]
            if boundary is not None:
                d = boundary.tree.query(pts)[0]
                info["open_distance_to_boundary_mm"] = [float(d.min()), float(d.max())]
            return UNDECIDED, info
        sa = A.diag[ia] >= B.diag[ib]  # split the larger patch of each pair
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
    ) -> tuple[str, dict]:
        """``clear`` or ``undecided`` for faces ``i`` and ``j`` of the result. Adjacent pairs
        pass their shared edge indices and vertex points and the band width."""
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
            status, info = _refine(
                fi[1], fj[1], fi[0], fj[0], cm, boundary, time.perf_counter() + time_cap_s
            )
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
    band = (eps + cm) / math.sin(math.radians(alpha) / 2.0)
    return min(cap, max(BAND_MIN_MM, band)), {"eps_mm": eps, "wedge_deg": min(wedges)}


def _boxes_meet(a, b, grow: float) -> bool:
    (alo, ahi), (blo, bhi) = np.asarray(a, float), np.asarray(b, float)
    return bool(((alo <= bhi + grow) & (blo <= ahi + grow)).all())


def hull_stage(result, rel, S, und_pairs, und_adj, p, cancel, res_tol, d) -> dict:
    """Exact hull separation (``hullsep``) of the undecided non-adjacent and adjacent pairs on
    the result; returns the decided pairs and a summary. Within ``HULL_BUDGET_S``.

    An adjacent pair left open on the result is tested on the base with the same band: when
    the base pair is open as well, with patches refined below ``HULL_REF_PATCH_MM``, in a
    region that meets the result's open region grown by the faces' motion bounds, the
    near-contact exists in the reference: a reference contact (excluded and warned, D2)."""
    t0 = time.perf_counter()
    pair_edges, pair_vertices = rel.cache["adj"]
    hs = HullSeparation(result)
    hb = rel.cache.setdefault("hull_base", HullSeparation(rel.base))
    out = {"non_adjacent_cleared": [], "adjacent_cleared": [], "open": [], "budget_skipped": 0,
           "reference_contacts": []}  # fmt: skip
    for kind, pairs in (("non_adjacent", und_pairs), ("adjacent", und_adj)):
        for i, j in pairs:
            cancel()
            left = HULL_BUDGET_S - (time.perf_counter() - t0)
            if left <= 0:
                out["budget_skipped"] += 1
                continue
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
                                   time_cap_s=min(HULL_PAIR_S, left))  # fmt: skip
            if status == CLEAR:
                out[f"{kind}_cleared"].append((i, j))
                continue
            if "open_box_mm" in info:  # the same region open on the reference: its contact
                bst, binf = hb.pair(i, j, p.clear_margin, edges=pair_edges.get((i, j), []),
                                    vertices=pair_vertices.get((i, j), []), band=band,
                                    time_cap_s=min(HULL_PAIR_S, max(left, 1.0)))  # fmt: skip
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


def hull_after_fallback(
    result,
    rel,
    S,
    fb: dict,
    adjacent,
    p,
    cancel,
    res_tol,
    d,
    contacts: list,
    adj_info: dict,
    fallback_pairs=(),
) -> tuple[str, dict]:
    """1.1: when the sampled fallback ends ``inconclusive`` with every component examined, its
    open pairs go to ``hull_stage`` (when its time cap stopped it and it had pairs only, all of
    ``fallback_pairs``); the verdict becomes ``clear`` when the stage decides all of
    them (cleared, or reference contacts: added to ``contacts``) and no face is open. Any other
    fallback outcome is kept as it is (an ``intersecting`` witness is never touched)."""
    hull = {"non_adjacent_cleared": [], "adjacent_cleared": [], "open": [],
            "reference_contacts": [], "budget_skipped": 0, "seconds": 0.0}  # fmt: skip
    comps = fb.get("components") or []
    complete = comps and len(comps) == fb.get("n_faces_checked", 0) + fb.get("n_pairs_checked", 0)
    if fb["verdict"] != "inconclusive":
        return fb["verdict"], hull
    if complete:
        open_faces = [c for c in comps if c[0][0] == "face" and c[1] != CLEAR]
        open_pairs = [
            (int(c[0][1]), int(c[0][2])) for c in comps if c[0][0] == "pair" and c[1] != CLEAR
        ]
    elif not fb.get("n_faces_checked") and fallback_pairs:  # capped: every pair it was given
        open_faces, open_pairs = [], list(fallback_pairs)
    else:
        return fb["verdict"], hull
    if open_faces or not open_pairs:
        return fb["verdict"], hull
    adj = [ij for ij in open_pairs if ij in adjacent]
    non = [ij for ij in open_pairs if ij not in adjacent]
    hull = hull_stage(result, rel, S, non, adj, p, cancel, res_tol, d)
    done = set(hull["non_adjacent_cleared"]) | set(hull["adjacent_cleared"])
    ref = {tuple(int(x) - 1 for x in c["faces"]) for c in hull["reference_contacts"]}
    contacts += hull["reference_contacts"]
    adj_info["reference_contacts"] = adj_info.get("reference_contacts", 0) + len(ref)
    return (CLEAR if all(ij in done or ij in ref for ij in open_pairs) else fb["verdict"]), hull


def hull_summary(hull: dict) -> dict:
    """The report section of the stage."""
    return {
        "how": "Bezier patches of the result, convex hulls separated by clear_margin (boxes or "
        "the centroid axis); adjacent pairs: patches within the band of the shared boundary are "
        f"attributed to it (band = (eps + clear_margin) / sin(wedge / 2), at least {BAND_MIN_MM} "
        "mm, at most the near band)",
        "non_adjacent_cleared": len(hull["non_adjacent_cleared"]),
        "adjacent_cleared": len(hull["adjacent_cleared"]),
        "reference_contacts": len(hull["reference_contacts"]),
        "budget_skipped": hull["budget_skipped"],
        "open": hull["open"],
        "seconds": hull["seconds"],
    }


__all__ = [
    "BAND_MIN_MM",
    "CLEAR",
    "UNDECIDED",
    "HullSeparation",
    "hull_after_fallback",
    "hull_stage",
    "hull_summary",
]

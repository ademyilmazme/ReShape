"""Per-face motion bounds of a Mode 3 morph for the relative S4 check (P5.1, decision D2).

For every face ``f`` of the result, ``delta_f`` bounds how far any point of the result face lies
from the face it came from in the *base* shape (the ``NurbsConvert`` copy of the reference the
morph starts from), and ``lipschitz_f`` estimates the Lipschitz constant of the displacement on
the face (tangent-plane metric).

- **Morphed B-spline faces (exact).** The result surface is the refined nominal patch (exact
  degree elevation and knot insertion of the converted patch) with poles ``P + dP`` and the
  *same* knots and weights (``Patch.with_poles``; ``Patch`` rejects non-positive weights), so
  ``S'(u, v) - S(u, v) = sum_i R_i(u, v) dP_i`` with ``R_i >= 0`` and ``sum R_i = 1``:
  ``|S' - S| <= max_i |dP_i|``. ``kernel.update`` keeps the stored pcurves of morphed faces
  (only shifted by whole periods into the patch box), so the result face is the image of the
  base face under ``S(u, v) -> S'(u, v)``. The floating-point difference between the refined
  and the converted patch is measured on a grid and added (about 1e-13 mm).
- **Kept analytic faces (estimated).** The refit carries the nominal local coordinates (u, v)
  to the refitted primitive; ``|R(u, v) - N(u, v)|`` is bounded in closed form over the face's
  box (translation + radius changes + frame rotation x radius + v x axis change). The kept
  face's pcurves are re-derived from the final edge curves, so its trimming domain moves; that
  boundary motion is measured at edge samples (edge point vs the mapped base edge point, plus
  the result edge tolerance) and added. The sum is classified ``estimated``.
- **Lipschitz constants (estimated).** The largest ratio ``|dD t| / |dS t|`` over tangent
  vectors ``t`` (2x2 generalised eigenvalue), and ``sqrt(2) max(|D_u|/|S_u|, |D_v|/|S_v|)``,
  on a grid of the patch box; never called exact. P5.1b: on a collapsed pole row (``S_u`` and
  ``D_u`` numerically zero) only the other direction is measured (``_ratio_pts``). 1.5: kept
  planes, cylinders and spheres map their nominal points by an affine map ``x -> O' + M (x - O)``
  (``affine_lipschitz``), so ``|D(x) - D(y)| <= ||M - I|| |x - y|`` exactly, in 3D, with no
  parameter metric (a sphere's poles do not matter); morphed B-spline faces get exact bounds on
  their Bezier cells (``cellmotion``, from ``FaceMotion.patches``).
- **Pairwise bound (P5.1b, ``PairBound``).** ``|D_f(x) - D_g(y)| <= max_ij |dP^f_i - dP^g_j|``
  (exact for morphed B-spline faces), also after a rigid Kabsch ``Q`` of both faces' poles.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

from ..geometry.bspline import Patch
from ..geometry.primitives import AnalyticFace
from ..kernel import ShapeHandle, entity_tolerances
from ..kernel.facegeom import edge_points, edge_points_at, face_boxes, face_uv_bounds

EXACT, ESTIMATED = "exact", "estimated"


@dataclass(frozen=True, slots=True, eq=False)
class FaceMotion:
    delta: np.ndarray  # (n_faces,) mm
    basis: tuple[str, ...]  # per face: "exact" or "estimated"
    lipschitz: np.ndarray  # (n_faces,) estimated, dimensionless
    detail: dict[str, Any] = field(default_factory=dict)
    lip_at: Callable[[int, np.ndarray], float] | None = None  # face k, base (u, v) samples
    disp_at: Callable[[int, np.ndarray], np.ndarray] | None = None  # exact D at base (u, v)
    slack: np.ndarray | None = None  # per face: how far the result face may lie from the image
    # of the base face under ``disp_at`` (kept faces: boundary motion; round trip: extra)
    poles: tuple | None = None  # per face (nominal poles (n, 3), result poles (n, 3)) of morphed
    # B-spline faces, else None: the pairwise relative-motion bound (P5.1b, ``pair_bound``)
    refdev: np.ndarray | None = None  # per face: measured |nominal patch - base patch|
    lip_pts: Callable[[int, np.ndarray], np.ndarray] | None = None  # per-sample ``lip_at``
    patches: tuple | None = None  # per face (nominal, morphed) ``Patch`` of a morphed face or None
    lip_exact: np.ndarray | None = None  # per face: exact Lipschitz bound (inf: none known)
    uv_box: Callable[[int, np.ndarray], np.ndarray] | None = None  # base (u, v) into the patch box

    def with_extra(self, extra: np.ndarray, basis: tuple[str, ...], note: str) -> FaceMotion:
        """Motion of a shape that lies within ``extra`` of this one (STEP round trip)."""
        b = tuple(ESTIMATED if ESTIMATED in (x, y) else EXACT
                  for x, y in zip(self.basis, basis, strict=True))  # fmt: skip
        d = dict(self.detail)
        d["extra"] = {"note": note, "max_mm": float(np.max(extra, initial=0.0))}
        ex = np.asarray(extra, float)
        sl = (np.zeros(len(ex)) if self.slack is None else self.slack) + ex
        return FaceMotion(self.delta + ex, b, self.lipschitz, d, self.lip_at, self.disp_at, sl,
                          self.poles, self.refdev, self.lip_pts, self.patches,
                          self.lip_exact, self.uv_box)  # fmt: skip


def _grid(patch: Patch, n: int, bounds=None, periods=(None, None)) -> tuple[np.ndarray, ...]:
    """Grid over the face's trimming box (``UVBounds``, shifted by whole periods into the patch
    box and clipped to it); the whole patch box if that leaves nothing."""
    rng = [patch.u_range, patch.v_range]
    if bounds is not None:
        for c, per in enumerate(periods):
            lo, hi = float(bounds[2 * c]), float(bounds[2 * c + 1])
            blo, bhi = rng[c]
            if per:
                lo, hi = lo + np.ceil((blo - 1e-9 - lo) / per) * per, hi + np.ceil(
                    (blo - 1e-9 - lo) / per) * per  # fmt: skip
            lo, hi = max(lo, blo), min(hi, bhi)
            if hi > lo:
                rng[c] = (lo, hi)
    (u0, u1), (v0, v1) = rng
    uu, vv = np.meshgrid(np.linspace(u0, u1, n), np.linspace(v0, v1, n), indexing="ij")
    return uu.ravel(), vv.ravel()


def _ratio_pts(su, sv, du, dv) -> np.ndarray:
    """Per sample: largest ``|J_D a| / |J_S a|`` (tangent metric) and the parameter-metric
    bound ``sqrt(2) max(|D_u|/|S_u|, |D_v|/|S_v|)``; NaN where the parametrisation
    degenerates.

    P5.1b: on a collapsed pole row (``|S_u|`` numerically zero against the face's largest
    first derivative, ``< 1e-9`` of it) the relative-determinant test misses the degeneracy and
    ``|D_u| / |S_u|`` is 0/0 rounding noise (seen: 9e-19 / 3e-29). Where ``D_u`` collapses
    with it (also ``< 1e-9`` of the largest ``|D_u|, |D_v|``, the collapsed poles moved
    together) only the other direction is measured: ``sqrt(2) |D_v| / |S_v|``. A collapsed
    ``S_u`` with a non-collapsed ``D_u`` (the morph opens the collapsed point) keeps the huge
    ratio."""
    g11, g12, g22 = (su * su).sum(1), (su * sv).sum(1), (sv * sv).sum(1)
    h11, h12, h22 = (du * du).sum(1), (du * dv).sum(1), (dv * dv).sum(1)
    detg = g11 * g22 - g12**2
    ok = detg > 1e-10 * np.maximum(g11 * g22, 1e-300)
    out = np.full(len(g11), np.nan)
    if len(g11):
        s_n, d_n = np.sqrt(np.maximum(g11, g22)), np.sqrt(np.maximum(h11, h22))
        s_ref, d_ref = 1e-9 * float(s_n.max()), 1e-9 * float(d_n.max())
        cu = (np.sqrt(g11) <= s_ref) & (np.sqrt(h11) <= d_ref) & (np.sqrt(g22) > s_ref)
        cv = (np.sqrt(g22) <= s_ref) & (np.sqrt(h22) <= d_ref) & (np.sqrt(g11) > s_ref)
        out[cu] = np.sqrt(2.0) * np.sqrt(h22[cu] / g22[cu])
        out[cv] = np.sqrt(2.0) * np.sqrt(h11[cv] / g11[cv])
        ok &= ~cu & ~cv
    if not ok.any():
        return out
    g11, g12, g22, h11, h12, h22, detg = (a[ok] for a in (g11, g12, g22, h11, h12, h22, detg))
    # eigenvalues of G^-1 H (2x2)
    tr = (g22 * h11 - 2 * g12 * h12 + g11 * h22) / detg
    det = (h11 * h22 - h12**2) / detg
    lam = 0.5 * (tr + np.sqrt(np.maximum(tr**2 - 4 * det, 0.0)))
    tangent = np.sqrt(np.maximum(lam, 0.0))
    pm = np.maximum(np.sqrt(h11 / np.maximum(g11, 1e-300)), np.sqrt(h22 / np.maximum(g22, 1e-300)))
    out[ok] = np.maximum(tangent, np.sqrt(2.0) * pm)
    return out


def _ratio(su, sv, du, dv) -> tuple[float, int]:
    """Largest value of ``_ratio_pts``; samples where the parametrisation degenerates are
    skipped (count returned)."""
    r = _ratio_pts(su, sv, du, dv)
    bad = int(np.isnan(r).sum())
    return (float(np.nanmax(r)) if bad < len(r) else float("inf")), bad


def _frame_bound(face: AnalyticFace, corners: np.ndarray) -> float:
    """Closed-form bound of ``|R(u, v) - N(u, v)|`` over local coordinates of points in the
    box with these corners (refit R, nominal N; same (u, v))."""
    kind, N, R = face.kind, face.nominal, face.refit
    dO = float(np.linalg.norm(R["O"] - N["O"]))
    yN, yR = np.cross(N["z"], N["x"]), np.cross(R["z"], R["x"])
    dx = float(np.linalg.norm(R["x"] - N["x"]))
    dy = float(np.linalg.norm(yR - yN))
    dz = float(np.linalg.norm(R["z"] - N["z"]))
    d = corners - N["O"]
    lx, ly, lz = np.abs(d @ N["x"]).max(), np.abs(d @ yN).max(), np.abs(d @ N["z"]).max()
    dr = float(np.hypot(dx, dy))  # |cos u dx + sin u dy| <= hypot
    if kind == "plane":
        return dO + lx * dx + ly * dy
    if kind == "cylinder":
        return dO + abs(R["R"] - N["R"]) + abs(N["R"]) * dr + lz * dz
    if kind == "sphere":
        return dO + abs(R["R"] - N["R"]) + abs(N["R"]) * float(np.sqrt(dx**2 + dy**2 + dz**2))
    if kind == "cone":
        a0, a1 = N["alpha"], R["alpha"]
        vmax = lz / max(abs(np.cos(a0)), 1e-12)
        return (dO + abs(R["R"] - N["R"]) + vmax * abs(np.sin(a1) - np.sin(a0))
                + (abs(N["R"]) + vmax * abs(np.sin(a0))) * dr
                + vmax * (abs(np.cos(a1) - np.cos(a0)) + abs(np.cos(a0)) * dz))  # fmt: skip
    if kind == "torus":
        return (dO + abs(R["R"] - N["R"]) + 2.0 * abs(R["r"] - N["r"])
                + (abs(N["R"]) + abs(N["r"])) * dr + abs(N["r"]) * dz)  # fmt: skip
    return float("inf")


def affine_lipschitz(face: AnalyticFace) -> float | None:
    """Exact Lipschitz constant of ``D(x) = map(x) - x`` on a kept plane, cylinder or sphere:
    ``map_points`` takes a nominal point's local coordinates to the refit, which for these kinds
    is ``x -> O' + M (x - O)`` on the nominal primitive (plane: ``M = x' x^T + y' y^T``;
    cylinder: ``(R' / R)(x' x^T + y' y^T) + z' z^T``; sphere: ``(R' / R)(x' x^T + y' y^T + z'
    z^T)``), so ``|D(x) - D(y)| = |(M - I)(x - y)| <= ||M - I|| |x - y|`` (on the plane only its
    directions count). ``None`` for cones and tori (not affine) and degenerate radii."""
    N, R = face.nominal, face.refit
    F = np.column_stack([N["x"], np.cross(N["z"], N["x"]), N["z"]])
    G = np.column_stack([R["x"], np.cross(R["z"], R["x"]), R["z"]])
    if face.kind == "plane":
        return float(np.linalg.norm((G[:, :2] - F[:, :2]), 2))
    if face.kind not in ("cylinder", "sphere") or not abs(N.get("R", 0.0)) > 1e-12:
        return None
    s = float(R["R"]) / float(N["R"])
    if face.kind == "cylinder":
        M = s * G[:, :2] @ F[:, :2].T + np.outer(G[:, 2], F[:, 2])
    else:
        M = s * G @ F.T
    return float(np.linalg.norm(M - np.eye(3), 2))


def morph_motion(
    base: ShapeHandle,
    base_patches: tuple[Patch, ...],
    nominal: tuple[Patch, ...],
    morphed: tuple[Patch, ...],
    analytic: Mapping[int, AnalyticFace],
    result: ShapeHandle,
    *,
    grid: int = 25,
    periods: tuple | None = None,
) -> FaceMotion:
    """``delta_f`` and ``lipschitz_f`` of every face of ``result`` relative to ``base``."""
    n = len(base_patches)
    delta, lip, slack, refdev = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    poles: list = [None] * n
    lip_exact = np.full(n, np.inf)
    basis: list[str] = []
    refine_dev, skipped, problems = 0.0, 0, []
    boxes_b, boxes_r = face_boxes(base), face_boxes(result)
    uvb = face_uv_bounds(base)
    tol = entity_tolerances(result)
    idx = base.index
    face_edges: dict[int, list[int]] = {}
    for e, fs in enumerate(idx.edge_faces):
        if any(idx.flags[(e, f)].degenerate for f in fs):
            continue
        for f in fs:
            face_edges.setdefault(f, []).append(e)
    for k in range(n):
        S0 = base_patches[k]
        u, v = _grid(S0, grid, uvb[k], periods[k] if periods else (None, None))
        if k in analytic:
            A = analytic[k]
            lo = np.minimum(boxes_b[k, 0], boxes_r[k, 0])
            hi = np.maximum(boxes_b[k, 1], boxes_r[k, 1])
            pad = 0.05 * float(np.linalg.norm(hi - lo)) + 1.0
            lo, hi = lo - pad, hi + pad
            corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1])
                                for c in (lo[2], hi[2])])  # fmt: skip
            phi = _frame_bound(A, corners)
            beta = 0.0
            for e in face_edges.get(k, []):
                t, cb = edge_points(base, e, 65)
                cr = edge_points_at(result, e, t)
                eta = float(np.linalg.norm(cr - A.map_points(cb), axis=1).max())
                beta = max(beta, eta + tol[result.index.edges[e]])
            delta[k] = phi + beta
            slack[k] = beta
            basis.append(ESTIMATED)
            aff = affine_lipschitz(A)
            if aff is not None:
                lip[k] = lip_exact[k] = aff
            else:
                lip[k], s = _lip_kept(S0, A, u, v)
                skipped += s
            continue
        P0, P1 = nominal[k], morphed[k]
        if P0.poles.shape != P1.poles.shape or not np.array_equal(P0.weights, P1.weights):
            problems.append(f"face {k + 1}: morphed patch differs in structure or weights")
            delta[k], lip[k] = np.inf, np.inf
            basis.append(ESTIMATED)
            continue
        dp = (P1.poles - P0.poles).reshape(-1, 3)
        ref = float(np.linalg.norm(P0.evaluate(u, v) - S0.evaluate(u, v), axis=1).max())
        refine_dev = max(refine_dev, ref)
        delta[k] = float(np.linalg.norm(dp, axis=1).max()) + ref
        refdev[k] = ref
        poles[k] = (P0.poles.reshape(-1, 3), P1.poles.reshape(-1, 3))
        basis.append(EXACT)
        lip[k], s = _lip_morph(P0, dp, u, v)
        skipped += s
    dps = {k: (morphed[k].poles - nominal[k].poles).reshape(-1, 3) for k in range(n)
           if k not in analytic and np.isfinite(delta[k])}  # fmt: skip
    per = periods or tuple((None, None) for _ in range(n))

    def boxed(k: int, uv: np.ndarray) -> np.ndarray:
        S0 = base_patches[k]
        uv = np.array(uv, float)
        for c, (lo, hi) in enumerate((S0.u_range, S0.v_range)):
            if per[k][c]:
                uv[:, c] = lo + np.mod(uv[:, c] - lo, per[k][c])
            uv[:, c] = np.clip(uv[:, c], lo, hi)
        return uv

    def disp_at(k: int, uv: np.ndarray) -> np.ndarray:
        """Exact displacement ``S'(u, v) - S(u, v)`` at base (u, v) samples of face ``k``."""
        S0, uv = base_patches[k], boxed(k, uv)
        P = S0.evaluate(uv[:, 0], uv[:, 1])
        if k in analytic:
            return analytic[k].map_points(P) - P
        if k not in dps:
            return np.full_like(P, np.nan)
        return morphed[k].evaluate(uv[:, 0], uv[:, 1]) - P

    def lip_at(k: int, uv: np.ndarray) -> float:
        """Lipschitz estimate at base (u, v) samples of face ``k`` (moved into the patch box)."""
        S0, uv = base_patches[k], boxed(k, uv)
        if np.isfinite(lip_exact[k]):
            return float(lip_exact[k])
        if k in analytic:
            return _lip_kept(S0, analytic[k], uv[:, 0], uv[:, 1])[0]
        if k not in dps:
            return float("inf")
        return _lip_morph(nominal[k], dps[k], uv[:, 0], uv[:, 1])[0]

    def lip_pts(k: int, uv: np.ndarray) -> np.ndarray:
        """Per-sample Lipschitz estimate (NaN where the parametrisation degenerates)."""
        S0, uv = base_patches[k], boxed(k, uv)
        if np.isfinite(lip_exact[k]):
            return np.full(len(uv), float(lip_exact[k]))
        if k in analytic:
            return _lip_kept(S0, analytic[k], uv[:, 0], uv[:, 1], per_point=True)
        if k not in dps:
            return np.full(len(uv), np.inf)
        return _lip_morph(nominal[k], dps[k], uv[:, 0], uv[:, 1], per_point=True)

    detail = {
        "delta_max_mm": float(delta.max(initial=0.0)),
        "lipschitz_max": float(lip.max(initial=0.0)),
        "refinement_deviation_max_mm": refine_dev,
        "lipschitz_grid": f"{grid} x {grid} over the face's UVBounds (patch box if empty)",
        "lipschitz_samples_skipped_degenerate": skipped,
        "n_exact": basis.count(EXACT),
        "n_estimated": basis.count(ESTIMATED),
        "problems": problems,
        "basis_note": "morphed B-spline faces: max pole displacement (convex hull, exact); kept "
                      "analytic faces: closed-form frame bound + measured boundary motion "
                      "(estimated); Lipschitz constants: sampled (estimated), exact for kept "
                      "planes, cylinders and spheres (affine map) and from the Bezier cells of "
                      "morphed faces (cellmotion)",
        "n_kept_affine_lipschitz": int(np.isfinite(lip_exact).sum()),
    }  # fmt: skip
    pats = tuple((nominal[k], morphed[k]) if k in dps else None for k in range(n))
    return FaceMotion(delta, tuple(basis), lip, detail, lip_at, disp_at, slack, tuple(poles),
                      refdev, lip_pts, pats, lip_exact, boxed)  # fmt: skip


PAIR_EPS = 1e-9  # mm: Qhull precision and rounding of the transformed poles (|x| < 1e4 mm)


def hull_points(V: np.ndarray) -> np.ndarray:
    """Points whose convex hull contains every row of ``V``: the distinct rows (<= 64), else the
    Qhull vertices *when every row lies inside the facets Qhull returned* (within ``PAIR_EPS``
    / 2), else the 8 corners of the bounding box.

    1.5 (soundness fix): Qhull on a nearly degenerate set (displacements along one direction,
    e.g. walls pushed sideways) may return without an error and leave extreme points out; the
    pairwise bound then came out at half its value (0.35 instead of 0.70 mm) and cleared two
    walls the morph had pushed through each other. The facet check catches that."""
    V = np.asarray(V, float).reshape(-1, 3)
    U = np.unique(V, axis=0)
    if len(U) <= 64:
        return U
    lo, hi = V.min(0), V.max(0)
    corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1])
                        for c in (lo[2], hi[2])])  # fmt: skip
    try:
        h = ConvexHull(V)
    except QhullError, ValueError:
        return corners
    if float((V @ h.equations[:, :3].T + h.equations[:, 3]).max()) > 0.5 * PAIR_EPS:
        return corners
    return V[h.vertices]


def max_dist(A: np.ndarray, B: np.ndarray) -> float:
    """``max_{a in A, b in B} |a - b|`` (on hull points: the maximum over the hulls)."""
    return float(np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1).max()))


def kabsch(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation ``R`` (det +1) and ``t`` minimising ``sum |R x + t - y|^2``."""
    cx, cy = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((X - cx).T @ (Y - cy))
    s = 1.0 if np.linalg.det(Vt.T @ U.T) > 0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, s]) @ U.T
    return R, cy - R @ cx


class PairBound:
    """Upper bound ``delta_fg`` of ``|D_f(x) - D_g(y)|`` (P5.1b), so that for every x of face f
    and y of face g: ``|S'_f(x) - S'_g(y)| >= |S_f(x) - S_g(y)| - delta_fg``.

    Morphed B-spline faces (exact): ``D_f(x) = sum_i R_i(x) dP_i`` with ``R_i >= 0`` summing to
    one, so ``D_f(x) - D_g(y) = sum_ij R_i(x) R_j(y) (dP^f_i - dP^g_j)`` lies in the convex hull
    of the pole differences: ``|.| <= max_ij |dP^f_i - dP^g_j|`` (the maximum of a convex function
    over the product of the hulls is reached at hull vertices). Distances are invariant under a
    rigid ``Q`` and ``Q S' = sum R_i Q P'_i`` (affine invariance), so ``dP`` may be replaced by
    ``Q P'_i - P_i`` for any rigid ``Q``: a Kabsch fit of the result poles of both faces onto
    their nominal poles removes a common rotation; the smaller bound is used. Added: measured
    refinement deviation and ``slack`` (round trip). Kept analytic faces (estimated): hull of the
    displacement at the base face samples plus ``safety L h_cov + slack``. Never larger than
    ``delta_f + delta_g``."""

    def __init__(self, motion: FaceMotion, samples=None, lip=None, safety: float = 1.5) -> None:
        n = len(motion.delta)
        self.m, self.samples, self.lip, self.safety = motion, samples, lip, safety
        self.slack = np.zeros(n) if motion.slack is None else motion.slack
        self.refdev = np.zeros(n) if motion.refdev is None else motion.refdev
        self.exact = np.array([b == EXACT for b in motion.basis])
        self._face: dict[int, tuple[np.ndarray, float]] = {}
        self._pair: dict[tuple[int, int], float] = {}

    def poles(self, k: int):
        return self.m.poles[k] if self.m.poles is not None else None

    def face(self, k: int) -> tuple[np.ndarray, float]:
        if k not in self._face:
            pl, d = self.poles(k), float(self.m.delta[k])
            H, pad = np.zeros((1, 3)), d
            if pl is not None:
                H, pad = hull_points(pl[1] - pl[0]), float(self.refdev[k] + self.slack[k])
            elif (self.samples is not None and k in self.samples and self.m.disp_at is not None
                  and self.lip is not None and np.isfinite(self.lip[k])):  # fmt: skip
                fs = self.samples[k]
                D = self.m.disp_at(k, fs.uv)
                if np.isfinite(D).all():
                    pad2 = self.safety * float(self.lip[k]) * fs.h_cov + float(self.slack[k])
                    if np.sqrt((D**2).sum(1).max()) + pad2 < d:
                        H, pad = hull_points(D), pad2
            self._face[k] = (H, pad)
        return self._face[k]

    def bound(self, i: int, j: int, rigid: bool = False) -> float:
        """``delta_ij`` with ``Q = I``; ``rigid``: also the Kabsch ``Q`` (both faces morphed)."""
        key = (min(i, j), max(i, j))
        b = self._pair.get(key)
        if b is None:
            (Hi, pi), (Hj, pj) = self.face(i), self.face(j)
            b = min(max_dist(Hi, Hj) + pi + pj, float(self.m.delta[i] + self.m.delta[j]))
            b = self._pair[key] = b + PAIR_EPS
        if rigid and (key, "rigid") not in self._pair:
            r = self._rigid(*key)
            self._pair[(key, "rigid")] = r
            if r < b:
                self._pair[key] = b = r
        return b

    def _rigid(self, i: int, j: int) -> float:
        a, c = self.poles(i), self.poles(j)
        if a is None or c is None:
            return np.inf
        R, t = kabsch(np.vstack([a[1], c[1]]), np.vstack([a[0], c[0]]))
        Ei, Ej = a[1] @ R.T + t - a[0], c[1] @ R.T + t - c[0]
        return (max_dist(hull_points(Ei), hull_points(Ej)) + float(self.refdev[i] + self.slack[i])
                + float(self.refdev[j] + self.slack[j]) + PAIR_EPS)  # fmt: skip


def _lip_morph(P0: Patch, dp: np.ndarray, u, v, per_point: bool = False):
    _, su, sv = P0.derivatives(u, v)
    _, du, dv = P0.derivatives(u, v, poles=dp)
    return _ratio_pts(su, sv, du, dv) if per_point else _ratio(su, sv, du, dv)


def _lip_kept(S0: Patch, A: AnalyticFace, u, v, per_point: bool = False):
    """Finite differences of ``map(S0) - S0`` (kept analytic face)."""
    h = 1e-6 * max(np.ptp(S0.uknots), np.ptp(S0.vknots), 1e-9)
    uu, vv = S0.clip_uv(u, v)

    def disp(a, b):
        P = S0.evaluate(a, b)
        return A.map_points(P) - P

    _, su, sv = S0.derivatives(uu, vv)
    (ua, ub), (va, vb) = S0.u_range, S0.v_range
    up, um = np.minimum(uu + h, ub), np.maximum(uu - h, ua)
    vp, vm = np.minimum(vv + h, vb), np.maximum(vv - h, va)
    du = (disp(up, vv) - disp(um, vv)) / np.maximum(up - um, 1e-300)[:, None]
    dv = (disp(uu, vp) - disp(uu, vm)) / np.maximum(vp - vm, 1e-300)[:, None]
    return _ratio_pts(su, sv, du, dv) if per_point else _ratio(su, sv, du, dv)


# -- sampled quantities of the relative S4 check (moved from selfint_rel, P5.1b) -----------------


class CarriedSamples:
    """Base samples carried by the exact displacement (``FaceMotion.disp_at``) with their
    cover radius ``(1 + safety L) h + slack`` (estimated: frozen-rule sampling assumption)."""

    def __init__(self, motion: FaceMotion, S, L: np.ndarray, safety: float, cache: dict) -> None:
        self.motion, self.S, self.L, self.safety = motion, S, L, safety
        self.slack = motion.slack if motion.slack is not None else np.zeros(len(L))
        self.cache = cache

    def get(self, k: int):
        if self.motion.disp_at is None:
            return None
        if k not in self.cache:
            fs = self.S[k]
            D = self.motion.disp_at(k, fs.uv)
            self.cache[k] = None if not np.isfinite(D).all() else (fs.pts + D, cKDTree(fs.pts + D))
        return self.cache[k]

    def cover(self, k: int) -> float:
        return (1.0 + self.safety * self.L[k]) * self.S[k].h_cov + float(self.slack[k])

    def gap(self, i: int, j: int, sel=None) -> float | None:
        """Lower bound of the distance between the carried samples of faces i and j."""
        a, b = self.get(i), self.get(j)
        if a is None or b is None:
            return None
        pts = a[0] if sel is None else a[0][sel]
        if not len(pts):
            return float("inf")
        return float(b[1].query(pts)[0].min()) - self.cover(i) - self.cover(j)


def band_lipschitz(Lpts, k: int, r: np.ndarray, radius: float, Lface: float) -> float:
    """Sampled Lipschitz estimate over the base samples of face ``k`` within ``radius`` of the
    shared boundary (``r`` = their distances to it): the wedge bound only uses ``|D(x) - D(e)|``
    for x in the near-edge band and e its nearest edge point (P5.1b); the face value if the
    per-sample estimate is unavailable."""
    if Lpts is None or k not in Lpts:
        return Lface
    sel = r < radius
    v = Lpts[k][sel] if sel.any() else Lpts[k]
    v = v[~np.isnan(v)]
    return float(v.max()) if len(v) else Lface


def face_fold_test(S, k, L, clear_margin, plane, M: CarriedSamples, safety,
                   exact_L: float | None = None) -> tuple[bool, str]:  # fmt: skip
    """Within-face test (estimated): local injectivity (``2 L < 1``; 1.5: with an exact bound
    ``exact_L`` of the face, ``exact_L < 1`` suffices: ``|x' - y'| >= (1 - L)|x - y|``) and,
    unless the base face is planar, the carried far sample pairs (frozen-rule definition,
    parameter distance taken ``(1 + L)`` times the base one) apart by ``2 cover +
    clear_margin``."""
    Lk = L[k] * safety
    if exact_L is not None and exact_L < 1.0:
        Lk = exact_L
    elif not 2.0 * Lk < 1.0:
        return False, f"Lipschitz estimate {Lk:.3g} >= 0.5"
    if plane[k]:
        return True, ""
    fs, m = S[k], M.get(k)
    if m is None:
        return False, "no carried samples"
    cov = M.cover(k)
    radius = 2.0 * cov + clear_margin
    if (m[1].count_neighbors(m[1], radius) - len(m[0])) // 2 > 8_000_000:  # memory guard
        return False, "too many sample pairs"
    pairs = m[1].query_pairs(radius, output_type="ndarray")
    if not len(pairs):
        return True, ""
    i_, j_ = pairs[:, 0], pairs[:, 1]
    du, dv = np.abs(fs.uv[i_, 0] - fs.uv[j_, 0]), np.abs(fs.uv[i_, 1] - fs.uv[j_, 1])
    pu, pv = fs.period
    if pu:
        du = np.minimum(du, pu - du)
    if pv:
        dv = np.minimum(dv, pv - dv)
    su = 0.5 * (fs.met[i_, 0] + fs.met[j_, 0])
    sv = 0.5 * (fs.met[i_, 1] + fs.met[j_, 1])
    d3 = np.linalg.norm(m[0][i_] - m[0][j_], axis=1)
    isfar = (1.0 + Lk) * np.hypot(du * su, dv * sv) > 2.0 * d3 + 2.0 * cov
    if len(fs.poles):
        pole = cKDTree(fs.poles).query(fs.pts)[0] < 1e-7
        isfar &= ~pole[i_] & ~pole[j_]
    if isfar.any():
        return False, "carried far sample pairs closer than 2 cover + clear margin"
    return True, ""


def sampled_lipschitz(motion: FaceMotion, S, cache: dict) -> np.ndarray:
    """Per-face Lipschitz estimate at the base face's own samples (inside the trimmed face)
    when available, else on the (u, v) grid of the face's box (both sampled: estimated)."""
    if "lip_samples" not in cache:
        L = np.array(motion.lipschitz, float)
        if S is not None and motion.lip_at is not None:
            for k, fs in S.items():
                try:
                    L[k] = motion.lip_at(k, fs.uv)
                except ValueError, FloatingPointError:
                    pass
        cache["lip_samples"] = L
    return cache["lip_samples"]


def sampled_lipschitz_pts(motion: FaceMotion, S, cache: dict) -> dict | None:
    """Per-sample Lipschitz estimates at the base face samples (NaN: degenerate), cached."""
    if "lip_pts" not in cache:
        out = None
        if S is not None and motion.lip_pts is not None:
            out = {}
            for k, fs in S.items():
                try:
                    out[k] = np.asarray(motion.lip_pts(k, fs.uv), float)
                except ValueError, FloatingPointError:
                    pass
        cache["lip_pts"] = out
    return cache["lip_pts"]


__all__ = ["ESTIMATED", "EXACT", "CarriedSamples", "FaceMotion", "PairBound",
           "affine_lipschitz", "band_lipschitz", "face_fold_test", "morph_motion",
           "sampled_lipschitz",
           "sampled_lipschitz_pts"]  # fmt: skip

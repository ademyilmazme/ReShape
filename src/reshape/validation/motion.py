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
  on a grid of the patch box; never called exact.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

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

    def with_extra(self, extra: np.ndarray, basis: tuple[str, ...], note: str) -> FaceMotion:
        """Motion of a shape that lies within ``extra`` of this one (STEP round trip)."""
        b = tuple(ESTIMATED if ESTIMATED in (x, y) else EXACT
                  for x, y in zip(self.basis, basis, strict=True))  # fmt: skip
        d = dict(self.detail)
        d["extra"] = {"note": note, "max_mm": float(np.max(extra, initial=0.0))}
        ex = np.asarray(extra, float)
        sl = (np.zeros(len(ex)) if self.slack is None else self.slack) + ex
        return FaceMotion(self.delta + ex, b, self.lipschitz, d, self.lip_at, self.disp_at, sl)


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


def _ratio(su, sv, du, dv) -> tuple[float, int]:
    """Largest ``|J_D a| / |J_S a|`` (tangent metric) and the parameter-metric bound; samples
    where the parametrisation degenerates are skipped (count returned)."""
    g11, g12, g22 = (su * su).sum(1), (su * sv).sum(1), (sv * sv).sum(1)
    h11, h12, h22 = (du * du).sum(1), (du * dv).sum(1), (dv * dv).sum(1)
    detg = g11 * g22 - g12**2
    ok = detg > 1e-10 * np.maximum(g11 * g22, 1e-300)
    if not ok.any():
        return float("inf"), int((~ok).sum())
    g11, g12, g22, h11, h12, h22, detg = (a[ok] for a in (g11, g12, g22, h11, h12, h22, detg))
    # eigenvalues of G^-1 H (2x2)
    tr = (g22 * h11 - 2 * g12 * h12 + g11 * h22) / detg
    det = (h11 * h22 - h12**2) / detg
    lam = 0.5 * (tr + np.sqrt(np.maximum(tr**2 - 4 * det, 0.0)))
    tangent = float(np.sqrt(np.maximum(lam, 0.0)).max())
    pm = np.maximum(np.sqrt(h11 / np.maximum(g11, 1e-300)), np.sqrt(h22 / np.maximum(g22, 1e-300)))
    return max(tangent, float(np.sqrt(2.0) * pm.max())), int((~ok).sum())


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
    delta, lip, slack = np.zeros(n), np.zeros(n), np.zeros(n)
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
        if k in analytic:
            return _lip_kept(S0, analytic[k], uv[:, 0], uv[:, 1])[0]
        if k not in dps:
            return float("inf")
        return _lip_morph(nominal[k], dps[k], uv[:, 0], uv[:, 1])[0]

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
                      "(estimated); Lipschitz constants: sampled (estimated)",
    }  # fmt: skip
    return FaceMotion(delta, tuple(basis), lip, detail, lip_at, disp_at, slack)


def _lip_morph(P0: Patch, dp: np.ndarray, u, v) -> tuple[float, int]:
    _, su, sv = P0.derivatives(u, v)
    _, du, dv = P0.derivatives(u, v, poles=dp)
    return _ratio(su, sv, du, dv)


def _lip_kept(S0: Patch, A: AnalyticFace, u, v) -> tuple[float, int]:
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
    return _ratio(su, sv, du, dv)


__all__ = ["ESTIMATED", "EXACT", "FaceMotion", "morph_motion"]

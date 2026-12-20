"""The shared seam of a two-sided merge (``edit.parts``; report 33 section 5 B9, item 28).

Merging a tube-like selection side by side kept the original chain of mesh edges between the
sides as the boundary of both new faces. On a coarse blade that chain zigzags across the
leading edge, and each of its edges is a chord off any smooth surface by its sagitta (0.2-0.5
mm on NASA LPT vane 5), which became the edges' tolerance. Here the two sides are fitted
first, and each seam path (the leading and the trailing edge: mesh edges from one boundary
loop to the other) gets one smooth curve that lies on both fits:

1. the path's vertices are fitted by a cubic with its two corner vertices held
   (``geometry.curvefit``) only to within ``BAND_EDGES`` median edge lengths, so the zigzag of
   a seam of mesh edges is averaged out rather than followed;
2. samples of that curve are moved onto the two fitted surfaces by averaged projections
   (``x <- (P_A(x) + P_B(x)) / 2``): where the sides meet smoothly this is the middle between
   the fits, at a crease their intersection;
3. the curve is refitted through them, the corners held, within ``CURVE_SHARE`` of the
   tolerance.

Each side's surface is then held to the seam curves (``held_to_curves``): a smooth correction
of its poles, ``min |B dP|^2 + w^2 |B_s dP - r_s|^2 + lam |D dP|^2`` with ``B`` the surface's
basis at its own vertices (they keep their fit), ``B_s`` at the seam samples and ``r_s`` the
gaps there, ``D`` second differences of the poles. The seam's poles are not fixed: the sides
are trimmed patches (the seam is not an iso-line of either), so the gap is not zero by
construction but held to the samples with a weight ``SEAM_WEIGHT`` per sample, and measured.
A side already within ``HOLD_FROM`` of the tolerance of the curve is left as it is, and so is
one the correction would take farther from its own vertices (the seam then conflicts with its
data: NASA HPT vane 2 coarse, 0.04 -> 0.32 mm near the hub). The caller refuses the route when
the curve lies far from either fit (``edit.parts.AGREE_SHARE``): the sides' fits then
disagree along the seam (LPT vane 5, both meshes), and no common curve serves both.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..geometry.bspline import basis_ders
from ..geometry.curvefit import CurveFit, fit_curve

BAND_EDGES = 1.5  # first seam curve: within this many median seam edge lengths of the path
CURVE_SHARE = 0.02  # seam curve within this share of the tolerance of the points on the fits
PROJECTIONS = 12  # averaged projections onto the two fits at most
SAMPLES_PER_SPAN = 6  # seam samples held per span of the seam curve (at least 60 per seam)
SEAM_WEIGHT = 100.0  # weight of a seam sample against a vertex of the side
SMOOTH = 1e-4  # second-difference weight of the correction (as ``recon.freeform``)
ROUNDS = 2  # correction rounds (the seam samples re-projected between them)
HOLD_FROM = 0.1  # a side is held to the seam where it is farther (share of the tolerance)


@dataclass(frozen=True, slots=True)
class SeamPath:
    """A path of seam edges from corner ``start`` to corner ``end`` (vertex indices): the edges
    in order, whether each runs along the path, and the vertices in order."""

    edges: list[int]
    forward: list[bool]
    vertices: list[int]

    @property
    def start(self) -> int:
        return self.vertices[0]

    @property
    def end(self) -> int:
        return self.vertices[-1]


def seam_paths(edge_faces, edge_vertices, part_a, part_b) -> list[SeamPath] | None:
    """The edges between the faces ``part_a`` and ``part_b`` as simple paths between corner
    vertices (vertices of one seam edge only), or ``None`` when they are not (a branch, a
    pinch, a closed loop)."""
    a, b = set(int(k) for k in part_a), set(int(k) for k in part_b)
    seam = [j for j, fs in enumerate(edge_faces) if len(fs) == 2
            and ((fs[0] in a and fs[1] in b) or (fs[0] in b and fs[1] in a))]  # fmt: skip
    if not seam:
        return None
    ev = np.asarray(edge_vertices, np.int64)
    at: dict[int, list[int]] = defaultdict(list)
    for j in seam:
        if ev[j, 0] < 0 or ev[j, 0] == ev[j, 1]:
            return None
        at[int(ev[j, 0])].append(j)
        at[int(ev[j, 1])].append(j)
    if any(len(es) not in (1, 2) for es in at.values()):
        return None
    ends = sorted(v for v, es in at.items() if len(es) == 1)
    done: set[int] = set()
    paths = []
    for v0 in ends:
        if at[v0][0] in done:
            continue
        v, j = v0, at[v0][0]
        edges, fwd, verts = [], [], [v0]
        while True:
            done.add(j)
            edges.append(j)
            fwd.append(bool(ev[j, 0] == v))
            v = int(ev[j, 1] if ev[j, 0] == v else ev[j, 0])
            verts.append(v)
            nxt = [k for k in at[v] if k not in done]
            if not nxt:
                break
            j = nxt[0]
        paths.append(SeamPath(edges, fwd, verts))
    if len(done) != len(seam):
        return None  # a closed loop of seam edges
    return paths


def _feet(surf, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uv, d = surf.closest(X)
    return surf.evaluate(uv[:, 0], uv[:, 1]), np.abs(d)


def seam_curve(points: np.ndarray, surfaces, tol_mm: float) -> tuple[CurveFit, float] | None:
    """One curve for a seam path (module notes): ``points`` its vertices in order (both ends
    held), ``surfaces`` the two side fits (``FreeformSurface``). Returns the curve and the
    largest distance of its samples from either surface, or ``None``."""
    P = np.asarray(points, float)
    if len(P) < 2:
        return None
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    length = float(seg.sum())
    if length <= 0.0:
        return None
    first = fit_curve(P, BAND_EDGES * float(np.median(seg)))
    if first is None:
        return None
    n = max(8 * len(first.poles), 4 * len(P), 60)
    t = np.linspace(first.knots[0], first.knots[-1], n)
    X = first.evaluate(t)
    for _ in range(PROJECTIONS):
        fa, _da = _feet(surfaces[0], X)
        fb, _db = _feet(surfaces[1], X)
        nxt = 0.5 * (fa + fb)
        step = float(np.linalg.norm(nxt - X, axis=1).max())
        X = nxt
        if step <= 1e-3 * tol_mm:
            break
    # the ends back on the corner vertices, the offset faded out smoothly (a jump at the corner
    # would leave the sides a step they cannot follow)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    fade = min(s[-1] / 3.0, length / max(len(first.poles) - first.degree, 1))
    for e, x in ((P[0] - X[0], s / fade), (P[-1] - X[-1], (s[-1] - s) / fade)):
        x = np.clip(x, 0.0, 1.0)
        X += np.outer((1.0 - x) ** 2 * (1.0 + 2.0 * x), e)
    fit = fit_curve(X, CURVE_SHARE * tol_mm)
    if fit is None:
        return None
    S = fit.evaluate(np.linspace(fit.knots[0], fit.knots[-1], n))
    off = max(float(_feet(s, S)[1].max()) for s in surfaces)
    return fit, off


def curve_samples(fit: CurveFit) -> np.ndarray:
    """Points of a seam curve where a side is held to it (``SAMPLES_PER_SPAN`` per span)."""
    spans = len(np.unique(fit.knots)) - 1
    n = max(60, SAMPLES_PER_SPAN * spans + 1)
    return fit.evaluate(np.linspace(fit.knots[0], fit.knots[-1], n))


def _design(surf, uv: np.ndarray) -> sp.csr_matrix:
    p, q = surf.p, surf.q
    nu, nv = surf.shape
    su, du = basis_ders(np.clip(uv[:, 0], 0.0, 1.0), surf.uknots, p, 0)
    sv, dv = basis_ders(np.clip(uv[:, 1], 0.0, 1.0), surf.vknots, q, 0)
    iu = (su - p)[:, None] + np.arange(p + 1)[None, :]
    iv = (sv - q)[:, None] + np.arange(q + 1)[None, :]
    cols = (iu[:, :, None] * nv + iv[:, None, :]).reshape(len(uv), -1)
    vals = (du[0].T[:, :, None] * dv[0].T[:, None, :]).reshape(len(uv), -1)
    rows = np.repeat(np.arange(len(uv)), cols.shape[1])
    return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(len(uv), nu * nv))


def _second_differences(poles: np.ndarray) -> sp.csr_matrix:
    """Second differences of the pole grid along u, v and mixed, scaled by the mean pole
    spacings to physical second derivatives times the spacings' product (``recon.freeform``'s
    penalty for an open patch)."""
    nu, nv = poles.shape[:2]
    hu = float(np.linalg.norm(np.diff(poles, axis=0), axis=2).mean()) if nu > 1 else 1.0
    hv = float(np.linalg.norm(np.diff(poles, axis=1), axis=2).mean()) if nv > 1 else 1.0
    idx = np.arange(nu * nv).reshape(nu, nv)
    blocks = []

    def rows(stencil, scale):
        cs, ws = zip(*stencil, strict=True)
        k = cs[0].size
        r = np.repeat(np.arange(k), len(cs))
        c = np.stack([x.ravel() for x in cs], 1).ravel()
        return sp.csr_matrix((np.tile(np.array(ws, float), k) * scale, (r, c)), shape=(k, nu * nv))

    h2 = hu * hv
    if nu >= 3:
        blocks.append(rows([(idx[:-2], 1), (idx[1:-1], -2), (idx[2:], 1)], h2 / hu**2))
    if nv >= 3:
        blocks.append(rows([(idx[:, :-2], 1), (idx[:, 1:-1], -2), (idx[:, 2:], 1)], h2 / hv**2))
    if nu >= 2 and nv >= 2:
        blocks.append(rows([(idx[:-1, :-1], 1), (idx[1:, :-1], -1), (idx[:-1, 1:], -1),
                            (idx[1:, 1:], 1)], np.sqrt(2.0)))  # fmt: skip
    return sp.vstack(blocks).tocsr()


def held_to_curves(surf, samples: np.ndarray, tol_mm: float):
    """``(surface, largest seam gap, largest vertex distance)``: the open patch ``surf``
    (``recon.bsurface.FreeformSurface``) corrected so that it passes through the seam
    ``samples`` (module notes), or ``None`` for a closed surface or a failed solve. Only
    samples whose closest point lies inside the surface's domain are held (at a foot on the
    domain's edge the gap is not normal to the surface, and pulling the edge poles along it
    distorts the patch); a surface already within ``HOLD_FROM`` of the tolerance of them is
    kept, and so is one the correction would take farther from its own vertices than
    ``HOLD_FROM`` of the tolerance (the seam then conflicts with the side's data)."""
    if surf.closure:
        return None
    Y = np.asarray(samples, float)
    X, uv = surf.seed_xyz, surf.seed_uv
    nu, nv = surf.shape
    B = _design(surf, uv)
    D = _second_differences(surf.poles)
    lam = SMOOTH * len(X) / (nu * nv)
    vert0 = float(np.abs(surf.closest(X)[1]).max())
    cur = surf
    for _ in range(ROUNDS):
        uv_s, d_s = cur.closest(Y)
        inside = np.all((uv_s > 1e-6) & (uv_s < 1.0 - 1e-6), axis=1)
        if not inside.any() or float(np.abs(d_s[inside]).max()) <= HOLD_FROM * tol_mm:
            break
        Bs = _design(cur, uv_s[inside])
        r = Y[inside] - cur.evaluate(uv_s[inside, 0], uv_s[inside, 1])
        w2 = SEAM_WEIGHT**2
        M = (B.T @ B + w2 * (Bs.T @ Bs) + lam * (D.T @ D)).tocsc()
        try:
            lu = spla.splu(M)
        except RuntimeError:
            return None
        rhs = w2 * (Bs.T @ r)
        dP = np.stack([lu.solve(np.ascontiguousarray(rhs[:, k])) for k in range(3)], 1)
        if not np.all(np.isfinite(dP)):
            return None
        cur = replace(cur, poles=cur.poles + dP.reshape(nu, nv, 3), cache={})
    vert = float(np.abs(cur.closest(X)[1]).max()) if cur is not surf else vert0
    if vert > vert0 + HOLD_FROM * tol_mm:
        cur, vert = surf, vert0
    return cur, float(np.abs(cur.closest(Y)[1]).max()), vert


__all__ = ["SeamPath", "curve_samples", "held_to_curves", "seam_curve", "seam_paths"]

"""Pole nets as unknowns of a fit: which poles move together, design rows, exact refinement.

Shared by the morph (``morph``) and the surface network (``surfnet``). Everything is exact on the
surface: a refined or elevated net describes the same patch."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .bspline import Patch, clamp_and_elevate, distinct_spans

POLE_TIE_MM = 1e-9  # poles this close coincide (``pole_ties``)


def pole_ties(patch: Patch, tol: float = POLE_TIE_MM) -> np.ndarray:
    """Reduced index per pole: seam rows that coincide and collapsed rows move together."""
    nu, nv = patch.nu, patch.nv
    P = patch.poles
    parent = np.arange(nu * nv)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    if nu > 1 and np.abs(P[0] - P[-1]).max() < tol:
        for j in range(nv):
            union(j, (nu - 1) * nv + j)
    if nv > 1 and np.abs(P[:, 0] - P[:, -1]).max() < tol:
        for i in range(nu):
            union(i * nv, i * nv + nv - 1)
    for i in range(nu):
        if nv > 1 and np.ptp(P[i], axis=0).max() < tol:
            for j in range(1, nv):
                union(i * nv, i * nv + j)
    for j in range(nv):
        if nu > 1 and np.ptp(P[:, j], axis=0).max() < tol:
            for i in range(1, nu):
                union(j, i * nv + j)
    roots = np.array([find(a) for a in range(nu * nv)])
    return np.unique(roots, return_inverse=True)[1].ravel()


def tie_matrix(red: np.ndarray) -> sp.csr_array:
    n = len(red)
    return sp.csr_array((np.ones(n), (np.arange(n), red)), shape=(n, int(red.max()) + 1))


def design(patch: Patch, uv: np.ndarray) -> sp.csr_array:
    rows, cols, (vals,) = patch.design_coo(uv[:, 0], uv[:, 1])
    return sp.csr_array((vals, (rows, cols)), shape=(len(uv), patch.n_poles))


def second_differences(nu: int, nv: int) -> sp.csr_array:
    """Second differences of a (nu, nv) pole grid along both index directions (rows of +1, -2,
    +1); for a curve pass ``nv = 1``."""
    idx = np.arange(nu * nv).reshape(nu, nv)
    trip = []
    if nu > 2:
        trip.append((idx[:-2].ravel(), idx[1:-1].ravel(), idx[2:].ravel()))
    if nv > 2:
        trip.append((idx[:, :-2].ravel(), idx[:, 1:-1].ravel(), idx[:, 2:].ravel()))
    if not trip:
        return sp.csr_array((0, nu * nv))
    a, b, c = (np.concatenate([t[i] for t in trip]) for i in range(3))
    r = np.arange(len(a))
    return sp.csr_array((np.r_[np.ones(len(a)), -2.0 * np.ones(len(a)), np.ones(len(a))],
                         (np.r_[r, r, r], np.r_[a, b, c])), shape=(len(a), nu * nv))  # fmt: skip


def first_differences(nu: int, nv: int) -> sp.csr_array:
    """First differences of a (nu, nv) pole grid along both index directions (rows of -1, +1)."""
    idx = np.arange(nu * nv).reshape(nu, nv)
    a = np.concatenate([idx[:-1].ravel(), idx[:, :-1].ravel()])
    b = np.concatenate([idx[1:].ravel(), idx[:, 1:].ravel()])
    r = np.arange(len(a))
    return sp.csr_array((np.r_[-np.ones(len(a)), np.ones(len(a))], (np.r_[r, r], np.r_[a, b])),
                        shape=(len(a), nu * nv))  # fmt: skip


def _translated(patch: Patch, du: float, dv: float) -> Patch:
    return Patch(patch.poles, patch.weights, patch.uknots - du, patch.vknots - dv, patch.p, patch.q)


def _restore(knots: np.ndarray, shift: float, original: np.ndarray) -> np.ndarray:
    """``knots + shift`` with every value that reproduces an original knot set to it exactly."""
    out = np.asarray(knots, float) + shift
    orig = np.unique(np.asarray(original, float))
    tol = 16.0 * float(np.spacing(max(abs(shift), float(np.abs(orig).max()), 1.0)))
    j = np.clip(np.searchsorted(orig, out), 1, max(len(orig) - 1, 1))
    lo, hi = orig[j - 1], orig[np.minimum(j, len(orig) - 1)]
    near = np.where(np.abs(lo - out) <= np.abs(hi - out), lo, hi)
    return np.where(np.abs(near - out) <= tol, near, out)


def clamped(patch: Patch, degree: int = 0, degree_v: int | None = None) -> Patch:
    """Clamped representation of degree ``max(p, degree)`` in u and ``max(q, degree_v)`` in v
    (``degree`` when not given), exact. Worked in parameters translated to 0: the knot tests
    use absolute tolerances that a face far from the origin defeats (P5.2, SimJEB 192); the
    original knot values are restored exactly."""
    du, dv = float(patch.uknots[0]), float(patch.vknots[0])
    out = clamp_and_elevate(_translated(patch, du, dv), degree, degree_v)
    return Patch(out.poles, out.weights, _restore(out.uknots, du, patch.uknots),
                 _restore(out.vknots, dv, patch.vknots), out.p, out.q)  # fmt: skip


def knot_cells(
    patch: Patch, uv: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Indices ``iu, iv`` of the knot cell of each point, and the distinct knots ``ku, kv``."""
    ku = distinct_spans(patch.uknots, *patch.u_range)
    kv = distinct_spans(patch.vknots, *patch.v_range)
    iu = np.clip(np.searchsorted(ku, uv[:, 0], side="right") - 1, 0, len(ku) - 2)
    iv = np.clip(np.searchsorted(kv, uv[:, 1], side="right") - 1, 0, len(kv) - 2)
    return iu, iv, ku, kv


__all__ = [
    "POLE_TIE_MM",
    "clamped",
    "design",
    "first_differences",
    "knot_cells",
    "pole_ties",
    "second_differences",
    "tie_matrix",
]

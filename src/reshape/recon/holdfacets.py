"""A freeform surface held to the facets of the mesh it was fitted to (report 39).

A least-squares surface through the vertices of a region is free between them. Where the mesh has
long triangles (along the edges of a vane) it waves there, farther than the chord error the facets
allow, and the facet test refuses it for twenty facets of eight thousand. Facet points as data
everywhere pull the whole surface inwards by the chord error, and the vertices then miss the
tolerance.

``hold_facets`` changes the surface only where it has to, on its own knots: the points of the
refused facets (their centroids and the middles of their edges) are drawn to just within what is
allowed (``HELD``), the surface stays where it is at the vertices, and of all changes of the poles
the one that does this best in the least-squares sense is taken. What is still outside, a facet or
a vertex, weighs more in the next round (as in ``surfnet.bounded``, with the sparse factors of the
fits). The caller tests the result like any other surface."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from .freeform import DEGREE, _design, _factor, _second_differences, umap

HELD = 0.9  # of the allowed distance: where a point beyond it is drawn to
ROUNDS = 8
NEAR = 0.95  # the weights of points beyond this share of the allowed distance grow,
GROWTH = 10.0  # at most by this factor in a round
SMOOTH = 1e-4  # of the change, as the fits'


def _spacing(surface) -> tuple[float, float]:
    """Mean lengths of the surface along u and v per knot span."""
    X = surface.poles
    nu, nv = X.shape[:2]
    along_u = np.linalg.norm(np.diff(X, axis=0), axis=2).sum(axis=0).mean()
    along_v = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(axis=1).mean()
    return float(along_u) / (nu - DEGREE), float(along_v) / (nv - DEGREE)


def _pull(gap: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """What brings points that are off by the vectors ``gap`` to ``HELD`` of ``allowed``."""
    size = np.maximum(np.linalg.norm(gap, axis=1), 1e-300)
    return gap * np.maximum(1.0 - HELD * allowed / size, 0.0)[:, None]


def hold_facets(surface, V: np.ndarray, T: np.ndarray, limit_mm: np.ndarray, tol_mm: float):
    """``surface`` changed until no point of the triangles ``T`` is farther from it than their
    ``limit_mm`` and none of their vertices farther than ``tol_mm``; ``None`` when that is not
    reached."""
    t = V[T]
    C = np.concatenate([t.mean(axis=1), 0.5 * (t[:, 0] + t[:, 1]), 0.5 * (t[:, 1] + t[:, 2]),
                        0.5 * (t[:, 2] + t[:, 0])])  # fmt: skip
    lim = np.tile(np.asarray(limit_mm, float), 4)
    P = V[np.unique(T)]
    tol = np.full(len(P), float(tol_mm))
    (nu, nv), closure = surface.poles.shape[:2], surface.closure
    knots = surface.uknots, surface.vknots, nv, closure
    columns = umap(nu, closure)
    n = int(columns.max()) + 1
    hu, hv = _spacing(surface)
    D = _second_differences(nu, nv, hu, hv, closure)
    smooth = SMOOTH * (hu * hv) ** 2 * len(P) / (n * nv) * (D.T @ D)
    drawn, weight, grip = np.zeros(len(C), bool), np.ones(len(C)), np.ones(len(P))
    for k in range(ROUNDS + 1):
        uv, d = surface.closest(C, accept=lim)
        at, off = surface.closest(P)
        far, wide = np.abs(d) / lim, np.abs(off) / tol
        if max(far.max(), wide.max()) <= 1.0:
            return surface
        if k == ROUNDS:
            break
        drawn |= far > 1.0
        weight[drawn] *= np.clip(far[drawn] / NEAR, 1.0, GROWTH)
        grip *= np.clip(wide / NEAR, 1.0, GROWTH)
        uv = uv[drawn]
        A, B = _design(uv, *knots), _design(at, *knots)
        wA, wB = sp.diags(weight[drawn] ** 2) @ A, sp.diags(grip**2) @ B
        rhs = (wA.T @ _pull(C[drawn] - surface.evaluate(uv[:, 0], uv[:, 1]), lim[drawn])
               + wB.T @ _pull(P - surface.evaluate(at[:, 0], at[:, 1]), tol))  # fmt: skip
        solve = _factor(sp.csc_matrix(A.T @ wA + B.T @ wB + smooth), n, nv, closure)
        if solve is None:
            break
        step = np.stack([solve(np.ascontiguousarray(rhs[:, j])) for j in range(3)], 1)
        if not np.all(np.isfinite(step)):
            break
        surface = replace(surface, poles=surface.poles + step.reshape(n, nv, 3)[columns], cache={})
    return None


__all__ = ["hold_facets"]

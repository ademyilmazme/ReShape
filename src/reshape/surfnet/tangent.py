"""Where two surfaces that touch along a curve are parallel (report 39, priority 4).

A fillet meets the face it rolls on tangentially. Fitted one by one the two surfaces cross at a
small angle or miss each other by ``d``, and the place where they cross says little: an offset of
0.01 mm between a plane and a cylinder of radius 10 mm moves it by ``sqrt(2 R d)`` = 0.45 mm. The
place where they are *parallel* is well defined. With signed distances ``f_a, f_b``, unit normals
``n_a, n_b`` and ``s = sign(n_a . n_b)`` it is where

    t(x) = n_a(x) - s n_b(x)

vanishes across the curve. The derivative of ``t`` in the common tangent plane is the difference
of the shape operators; it is regular across the curve (the curvatures differ there) and close to
zero along it, so a Newton step in the direction of its larger eigenvalue finds the point and does
not slide along the curve:

    dx = -(v . t) / lambda  v.

The distance between the surfaces has its extremum there, ``g = f_a - s f_b`` with
``grad g = t = 0``. So ``g = 0`` at these points is the condition of tangency (a double root), and
its derivative with respect to the surfaces' parameters needs no derivative of the points: they
move only in the second order. ``joint.joint_primitives`` with a ``Contact`` at these points makes
a plane, cylinder, cone, sphere or torus touch its neighbour; two such contacts of one cylinder
or torus are the rolling-ball condition of a fillet (centre at distance ``r`` from both faces)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.primitives import primitive_distance, primitive_normal
from .skeleton import Support

STEP_MM = 1e-3  # of the central differences of the normals
MAX_ITERS = 25
STOP_MM = 1e-10
ALONG = 0.2  # the curvatures differ along a contact curve by at most this share of across it
FLAT = 1e-5  # 1/mm: surfaces whose curvatures differ by less have no line of contact


@dataclass(frozen=True, slots=True, eq=False)
class TangentLine:
    """Per start point: the point midway between the surfaces where they are parallel, their
    distance there (signed), and whether there is one within reach on a curve of contact."""

    points: np.ndarray  # (n, 3)
    gap: np.ndarray  # (n,)
    found: np.ndarray  # (n,) bool


def _turn(kind: str, frame: dict, X: np.ndarray) -> np.ndarray:
    """``(n, 3, 3)``: the derivative of the unit normal at ``X``, column ``j`` along axis ``j``."""
    e = STEP_MM * np.eye(3)
    return np.stack([(primitive_normal(kind, frame, X + e[j]) - primitive_normal(
        kind, frame, X - e[j])) / (2.0 * STEP_MM) for j in range(3)], axis=2)  # fmt: skip


def tangent_points(a: Support, b: Support, P: np.ndarray, reach_mm: float) -> TangentLine:
    """The line of contact of ``a`` and ``b`` nearest to the points ``P`` (module docstring)."""
    P = np.asarray(P, float).reshape(-1, 3)
    X, n = P.copy(), len(P)
    s = np.where(np.einsum("ij,ij->i", primitive_normal(*a, P), primitive_normal(*b, P)) < 0,
                 -1.0, 1.0)  # fmt: skip
    curve = np.zeros(n, bool)
    last = np.full(n, np.inf)
    for _ in range(MAX_ITERS):
        fa, fb = primitive_distance(*a, X), primitive_distance(*b, X)
        na, nb = primitive_normal(*a, X), s[:, None] * primitive_normal(*b, X)
        m = na + nb
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-300)
        X = X - 0.5 * (fa + s * fb)[:, None] * m
        t = primitive_normal(*a, X) - s[:, None] * primitive_normal(*b, X)
        D = _turn(*a, X) - s[:, None, None] * _turn(*b, X)
        e1 = np.cross(m, np.eye(3)[np.abs(m).argmin(axis=1)])
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-300)
        E = np.stack([e1, np.cross(m, e1)], axis=2)
        M = np.einsum("nki,nkl,nlj->nij", E, D, E)
        M = 0.5 * (M + M.transpose(0, 2, 1))
        if not np.isfinite(M).all():
            return TangentLine(P.copy(), np.full(n, np.nan), np.zeros(n, bool))
        lam, v = np.linalg.eigh(M)
        k = np.abs(lam).argmax(axis=1)
        row = np.arange(n)
        big, small = lam[row, k], lam[row, 1 - k]
        curve = (np.abs(big) > FLAT) & (np.abs(small) <= ALONG * np.abs(big))
        across = np.einsum("nij,nj->ni", E, v[row, :, k])
        dx = np.where(curve, -np.einsum("ni,ni->n", across, t) / np.where(curve, big, 1.0), 0.0)
        dx = np.clip(dx, -reach_mm, reach_mm)
        X = X + dx[:, None] * across
        last = np.abs(dx)
        if last.max(initial=0.0) < STOP_MM:
            break
    found = curve & (last < 1e-6) & (np.linalg.norm(X - P, axis=1) <= reach_mm)
    return TangentLine(X, primitive_distance(*a, X) - s * primitive_distance(*b, X), found)


__all__ = ["TangentLine", "tangent_points"]

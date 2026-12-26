"""Pleats of a wall's surface, and how they are ironed out (report 42).

Where a wall turns sharply the knots of its surface are close together, closer than the vertices
of the mesh. At a slight corner beside the nose of a cooling passage the poles went back and forth
in steps of 0.01 mm. That made a pleat 0.2 mm long and 0.02 mm wide: within the tolerance of every
vertex, but the solid crossed itself there. The test for folds (``sections.folded_at``: a tangent
that turns back from one sample to the next) missed it by one degree, and a fit that folds is given
up, the whole wall for 16 poles.

A pleat turns the normal over and back again within a knot span or two, a nose turns it once. The
poles about a pleat are moved towards the lines through their neighbours along u, a few hundredths
of a millimetre, until the normal no longer does that. The caller asks whether the vertices are
still where they were on the surface."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .bsurface import PERIODIC, FreeformSurface

PER_SPAN = 8  # samples in a knot span
SHARP = np.radians(60.0)  # the normal turns by more than this to the next sample,
BACK = np.radians(120.0)  # and on the way there and a span on either side by this much more than
# from its one end to the other: it turns back
ROUNDS = 12
SWEEPS = 2  # of every round: each moves a pole half the way


def sampled(surf: FreeformSurface, v0: float, v1: float):
    """``PER_SPAN`` parameters in every knot span, along u and along v in ``[v0, v1]``, the points
    there and the tangents along u and v."""

    def grid(knots, lo, hi):
        k = np.unique(np.clip(knots, lo, hi))
        t = (np.arange(PER_SPAN) + 0.5) / PER_SPAN
        return (k[:-1, None] + np.diff(k)[:, None] * t[None, :]).ravel()

    u, v = grid(surf.uknots, 0.0, 1.0), grid(surf.vknots, v0, v1)
    U, V = np.meshgrid(u, v, indexing="ij")
    S, Su, Sv = (x.reshape(len(u), len(v), 3) for x in surf.derivatives(U.ravel(), V.ravel(), 1))
    return u, v, S, Su, Sv


def pleats(surf: FreeformSurface, v0: float, v1: float) -> tuple[np.ndarray, np.ndarray]:
    """The parameters (u and v) of the samples at which the surface has a pleat across u."""
    u, v, _, Su, Sv = sampled(surf, v0, v1)
    N = np.cross(Su, Sv)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-300)
    if surf.closure == PERIODIC:  # (its seam is as smooth as the rest)
        u, N = np.r_[u[-PER_SPAN:], u, u[:PER_SPAN]], np.r_[N[-PER_SPAN:], N, N[:PER_SPAN]]
    turn = np.arccos(np.clip((N[:-1] * N[1:]).sum(axis=2), -1.0, 1.0))
    way = np.r_[np.zeros((1, len(v))), np.cumsum(turn, axis=0)]
    i, j = np.nonzero(turn > SHARP)
    a, b = np.maximum(i - PER_SPAN, 0), np.minimum(i + 1 + PER_SPAN, len(u) - 1)
    ends = np.arccos(np.clip((N[a, j] * N[b, j]).sum(axis=1), -1.0, 1.0))
    back = way[b, j] - way[a, j] - ends > BACK
    return u[i[back]], v[j[back]]


def ironed(surf: FreeformSurface, v0: float, v1: float) -> FreeformSurface | None:
    """``surf`` (closed in u) without its pleats in v ``[v0, v1]``; ``None`` when it has none, or
    still has some after ``ROUNDS``."""
    P, moved = surf.poles, False
    n = len(P) - (3 if surf.closure == PERIODIC else 0)  # (the last three are the first ones)
    t = surf.uknots
    g = (t[1:-3] + t[2:-2] + t[3:-1])[: len(P)] / 3.0  # where along u each pole acts
    for _ in range(ROUNDS):
        u, v = pleats(surf, v0, v1)
        if not len(u):
            return surf if moved else None
        about = np.zeros(P.shape[:2], bool)
        a = np.searchsorted(surf.uknots, u, side="right") - 1
        b = np.searchsorted(surf.vknots, v, side="right") - 1
        for x in range(-3, 1):
            for y in range(-3, 1):
                about[np.clip(a + x, 0, len(P) - 1), np.clip(b + y, 0, P.shape[1] - 1)] = True
        P = surf.poles
        for _ in range(SWEEPS):
            if n < len(P):
                about[:3] |= about[n:]
                Q, h = np.r_[P[n - 1 : n], P[: n + 1]], np.r_[g[n - 1] - 1.0, g[:n], g[0] + 1.0]
                move = about[:n]
            else:
                Q, h, move = P, g, about[1:-1]  # (the first and the last lie on the seam)
            w = ((h[1:-1] - h[:-2]) / (h[2:] - h[:-2]))[:, None, None]
            line = Q[:-2] + w * (Q[2:] - Q[:-2])
            mid = np.where(move[..., None], 0.5 * (Q[1:-1] + line), Q[1:-1])
            P = np.r_[mid, mid[:3]] if n < len(P) else np.r_[P[:1], mid, P[-1:]]
        surf, moved = replace(surf, poles=P, cache={}), True
    return None


__all__ = ["ironed", "pleats", "sampled"]

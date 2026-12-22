"""Coordinated changes of a surface network (report 36, priorities 2 and 7): a region given up
to its neighbours, and an analytic surface replaced by a B-spline.

``dissolve`` relocates boundaries: a region that is no surface of its own (a sliver across two
faces, cut off by a coarse tessellation) goes, triangle by triangle, to the neighbouring
surfaces that hold it, growing in from the boundary; each triangle passes the production
acceptance on its new surface (its vertices within the tolerance, its facet consistent), the
closest surface first. All of the region goes, or nothing changes.

``Repair`` is what ``reconstruct.checked_solid`` asks when OpenCascade cannot build a region's
face: dissolve the region, else give it a B-spline of its own, else join it with the neighbours
whose surfaces run on in its own (``merge``, report 39: one freeform surface that was fitted by
several analytic patches has no boundaries between them); it keeps the labels as changed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import fits as F
from . import workclock
from .boundary import undetermined

BSPLINE = "bspline"
MAX_REFITS = 24  # analytic regions given a B-spline in one assembly
TUBE_WORK = 3000.0  # work (``workclock``) of fitting one region as a closed tube
MAX_SINGLE = 4  # neighbours tried one after the other when all of them have no common fit


def _holds(V, T, kind: str, g: dict, tris: np.ndarray, tau: float, cap) -> np.ndarray:
    """Per triangle: its largest vertex distance from the surface, ``inf`` when refused."""
    d = np.abs(F.residuals(kind, g, V[T[tris]].reshape(-1, 3))).reshape(-1, 3).max(axis=1)
    ok = d <= tau
    if ok.any():
        ok[ok] = F.facet_ok(kind, g, V, T[tris[ok]], tau, cap=cap)
    return np.where(ok, d, np.inf)


def dissolve(V: np.ndarray, T: np.ndarray, pairs: np.ndarray, labels: np.ndarray, surfaces: dict,
             r: int, tau: float, cap: float | None) -> np.ndarray | None:  # fmt: skip
    """``labels`` with region ``r`` given to its neighbours (see the module notes), ``None`` when
    they do not hold all of it. ``pairs``: the two triangles of each inner edge; ``surfaces``:
    ``{region: (kind, params)}``, the regions that may grow."""
    tris = np.flatnonzero(labels == r)
    at = np.full(len(T), -1)
    at[tris] = np.arange(len(tris))
    a, b = pairs[:, 0], pairs[:, 1]
    near = np.concatenate([pairs[at[a] >= 0], pairs[at[b] >= 0][:, ::-1]])  # (of r, across)
    dist: dict[int, np.ndarray] = {}
    out = labels.copy()
    left = np.ones(len(tris), bool)
    while left.any():
        i, q = at[near[:, 0]], out[near[:, 1]]
        front = left[i] & (q != r)
        best = np.full(len(tris), np.inf)
        to = np.full(len(tris), -1)
        for s in np.unique(q[front]).tolist():
            if s not in surfaces:
                continue
            if s not in dist:
                dist[s] = _holds(V, T, *surfaces[s], tris, tau, cap)
            k = i[front & (q == s)]
            k = k[dist[s][k] < best[k]]
            best[k], to[k] = dist[s][k], s
        moved = to >= 0
        if not moved.any():
            return None
        out[tris[moved]] = to[moved]
        left &= ~moved
    return out


class Repair:
    """The changes of a network that ``checked_solid`` may make (Mode 1); ``labels`` holds the
    network as changed."""

    def __init__(self, table: Any, sharp: np.ndarray, tau: float, cap: float | None,
                 freeform: bool = True) -> None:  # fmt: skip
        self.table, self.sharp, self.tau, self.cap = table, sharp, tau, cap
        self.freeform = freeform
        self.labels: np.ndarray | None = None
        self.n_refits = 0

    def dissolve(self, V, T, labels: np.ndarray, fits: dict, r: int) -> np.ndarray | None:
        surfaces = {q: f for q, f in fits.items() if q != r}
        return dissolve(V, T, self.table.tri, labels, surfaces, r, self.tau, self.cap)

    def refit(self, labels: np.ndarray, r: int, tube: bool = False) -> tuple[str, dict] | None:
        """The production B-spline of region ``r`` (``groupspline.freeform_fit``: within the
        tolerance, facets consistent), not a wrapped one unless it closes to a ``tube``
        (``groupspline.tube_fit``); at most ``MAX_REFITS``."""
        from .groupspline import freeform_fit, tube_fit
        from .segment import SegParams, _Ctx

        if not self.freeform or self.n_refits >= MAX_REFITS:
            return None
        self.n_refits += 1
        inside, tri = labels == r, self.table.tri
        ce = np.flatnonzero(self.sharp & inside[tri[:, 0]] & inside[tri[:, 1]])
        ctx, tris = _Ctx(self.table, self.cap), np.flatnonzero(inside)
        params = SegParams(tau_mm=self.tau, facet_cap_mm=self.cap)
        ff = freeform_fit(ctx, self.table, tris, ce, params)
        if ff is None and tube:
            tb = tube_fit(ctx, self.table, tris, params, workclock.now() + TUBE_WORK)
            return None if tb is None else (BSPLINE, tb[0].params)
        if (ff is None or ff[1].split_u is not None
                or not ctx.holds_locally(ff[0], tris, self.tau)):  # fmt: skip
            return None
        return BSPLINE, ff[0].params

    def surface(self, labels: np.ndarray, r: int) -> tuple[str, dict] | None:
        """One freeform surface of region ``r``: open, or closed to a tube."""
        return self.refit(labels, r, tube=True)

    def merge(self, V, T, labels: np.ndarray, fits: dict, r: int, allowed
              ) -> tuple[np.ndarray, tuple[str, dict], list[int]] | None:  # fmt: skip
        """Region ``r`` and the neighbours of ``allowed`` it has no determined boundary with
        (``boundary.undetermined``) as one B-spline: ``(labels, fit, neighbours merged)``. All
        of them, else one after the other, the longest boundary first, while the fit holds."""
        near = undetermined(V, T, labels, fits, r, self.tau)
        order = sorted((q for q in near if q in allowed), key=lambda q: -near[q])
        if not order:
            return None

        def joined(qs: list[int]):
            new = np.where(np.isin(labels, qs), r, labels)
            g = self.refit(new, r)
            return None if g is None else (new, g, qs)

        best = joined(order)
        if best is not None or len(order) == 1:
            return best
        taken: list[int] = []
        for q in order[:MAX_SINGLE]:
            got = joined([*taken, q])
            if got is not None:
                best, taken = got, got[2]
        return best


__all__ = ["Repair", "dissolve"]

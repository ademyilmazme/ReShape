"""A wall between two equal roundings is no curved face (report 39, priority 4).

Four parallel lines that lie symmetrically are on one cylinder, whatever they were cut from: the
two sides of a flat wall, and one more line on the rounding at either end. Their misfit says
nothing: over the end of a block with roundings of 5.5 mm such a cylinder had a radius of 90 mm, was
within 0.003 mm of its noisy vertices and bulged 0.29 mm over the wall. The same holds in a plane
through an axis: a cylinder, a cone or a flat ring between two equal roundings lies on a torus with
one strip of each.

What gives such a region away is that its ends are explained twice. They lie on the surfaces beside
it as well, within the noise of the mesh, and without them the region is on a simpler surface. That
is the same mesh with fewer parameters. ``ends_given`` takes it if the surfaces beside it, fitted
again with their new triangles, are as close to all of their vertices as before, and what is left is
on none of them. A true rounding keeps its strips: without the outer ones it is no simpler. And
where the noise hides which strips of a rounding belong to it, the last one is no wall."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import fits as F
from .meshctx import CURVED
from .meshgraph import members
from .misfit import PARAMETERS, SOUND_MM, Misfit, misfit

MOST = 0.5  # of the fit tolerance: farther from a surface a vertex is not on it, whatever the noise
WORSE = 1.5  # times the largest misfit there was: more than that is no longer the noise

Fits = dict[int, tuple[str, dict]]


def ends_given(mesh: Any, labels: np.ndarray, fits: Fits, tau_mm: float
               ) -> tuple[np.ndarray, Fits, list[int]]:  # fmt: skip
    """``labels`` and ``fits`` with the ends of the curved regions given to the surfaces beside them
    where that leaves a simpler surface (module notes), and the regions changed. ``mesh``: a
    ``sortout._Mesh``."""
    labels, fits, changed = labels.copy(), dict(fits), []
    m = misfit(mesh.V, mesh.T, labels, fits, tau_mm)
    near = min(m.accuracy, MOST * tau_mm)
    tris_of = members(labels, fits)
    for r in sorted(r for r, (kind, _g) in fits.items() if kind in CURVED and m.sound(r)):
        tris = tris_of[r]
        e = mesh.ctx.pairs_of(tris)
        pairs = mesh.pairs[e[mesh.open[e]]]
        pairs = np.concatenate([pairs, pairs[:, ::-1]])  # those of region ``r``
        border = pairs[(labels[pairs[:, 0]] == r) & (labels[pairs[:, 1]] != r)]
        held = {q: mesh.on(fits[q], tris, near) for q in np.unique(labels[border[:, 1]]).tolist()
                if q in fits and fits[q][0] in PARAMETERS and m.sound(q)}  # fmt: skip
        held = {q: d for q, d in held.items() if np.isfinite(d).any()}
        new = _grown(labels, r, tris, held, pairs)
        rest = np.flatnonzero(new == r)
        if len(rest) in (0, len(tris)) or len(mesh.pieces(new == r, mesh.smooth)) > 1:
            continue
        got = mesh.exact(rest, near)
        if got is None or PARAMETERS[got[0]] >= PARAMETERS[fits[r][0]]:
            continue
        if any(np.isfinite(mesh.on(fits[q], rest, tau_mm)).all() for q in held):
            continue
        again = _refitted(mesh, new, fits, np.unique(new[tris[new[tris] != r]]).tolist(), r, m)
        if again is not None:
            labels, fits = new, {**fits, **again, r: got}
            tris_of = members(labels, fits)
            changed.append(int(r))
    return labels, fits, changed


def _grown(labels: np.ndarray, r: int, tris: np.ndarray, held: dict[int, np.ndarray],
           pairs: np.ndarray) -> np.ndarray:  # fmt: skip
    """``labels`` with the triangles of region ``r`` given to the surfaces beside it, from their
    borders inwards as far as these hold them (``held``: per surface the distance of each of
    ``tris``, ``inf`` where it does not), the closest first."""
    at = np.full(len(labels), -1)
    at[tris] = np.arange(len(tris))
    pairs, labels = pairs[at[pairs[:, 0]] >= 0], labels.copy()
    while True:
        best = np.full(len(tris), np.inf)
        to = np.full(len(tris), -1)
        front = pairs[(labels[pairs[:, 0]] == r) & (labels[pairs[:, 1]] != r)]
        for q, d in held.items():
            i = np.unique(at[front[labels[front[:, 1]] == q, 0]])
            i = i[d[i] < best[i]]
            best[i], to[i] = d[i], q
        moved = to >= 0
        if not moved.any():
            return labels
        labels[tris[moved]] = to[moved]


def _refitted(mesh: Any, labels: np.ndarray, fits: Fits, grown: list[int], r: int, m: Misfit
              ) -> Fits | None:  # fmt: skip
    """The surfaces of the regions ``grown`` fitted to all of their vertices, or ``None`` when one
    of them misses them by more than they and region ``r`` did."""
    out = {}
    for q in grown:
        _, P, FN, TC, VN = mesh.ctx.region_data(np.flatnonzero(labels == q))
        f = F.fit_type(fits[q][0], P, FN, TC, VN)
        if f is None or f.max_resid > max(WORSE * max(m.worst[q], m.worst[r]), SOUND_MM):
            return None
        out[q] = (f.kind, f.params)
    return out


__all__ = ["ends_given"]

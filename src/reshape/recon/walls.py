"""The surface of a large wall (``gaps.WALL``): a group of so many triangles that goes round (a
blade, a duct, a cooling passage), as one B-spline closed round it by its sections (``sections``).

The surface of a small group holds all of it or is none: what a surface leaves of it is split
among others at little cost. A wall is different. Of 470 000 triangles a hundred beside a rib, or a
fillet that still hangs on it by a few edges, would leave the rest without a surface; and split
into regions it is a few hundred patches where the part has one face. So

* the wall is a turned or extruded one (``swept``) if this holds all of it. Else
* the wall keeps what its surface holds (vertices within the tolerance, facets consistent, as for
  any other fit) if that is one piece and all but ``SPOTS`` of its area. The spots it leaves are
  groups of their own (``segment``). One piece: what hangs on it only over creases (``folds``)
  and touches something else as well is no part of it, a triangle of the plane beside a film
  hole's rim for one, with which the wall's rim went there and back. But the slivers along the
  rim of a smooth wall have any angle to it, their corners being on the wall and their chords
  not: what rises no higher over those creases than the chords of two facets (``CHORDS``) stays;
* what is no part of the wall pulls at the surface. So this is fitted again (``ROUNDS``) without
  what lies beyond ``CLEAN`` of the tolerance from the last one, and a ``MARGIN`` round it. A
  smooth wall has nothing there (``sections`` refines the surface until its vertices are that
  close), so even a surface that folds shows what to leave out: what it does not hold, or, if it
  follows all, what lies at its folds. Judged is always the whole group;
* a surface may also hold all of it at a price: a face of 0.3 mm^2 beside a cooling passage of
  825 took 138 x 33 poles instead of 35 x 27, and the surface waved by 0.25 mm just outside the
  wall, where its trimming curves pass. So where a few places pull at it (noise does everywhere)
  this is fitted again in the same way, and a surface that is ``SIMPLER`` and leaves next to
  nothing more of the wall (``DROPPED``) is taken instead.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from . import fits as F
from .groupspline import BSPLINE, as_tube, guarded, swept_fit
from .meshgraph import EdgeTable
from .sections import fit_sections

SPOTS = 0.1  # share of a wall's area that its surface may leave
CLEAN = 0.5  # of the tolerance: how close a surface comes to a wall that is smooth
MARGIN = 5.0  # tolerances round what is left out: a spline follows it as far as its spans reach
ROUNDS = 3  # fits of a wall, at most
FOLD_DEG = 10.0  # a crease that turns by more is none of the classifier's errors in a smooth wall
CHORDS = 2.0  # (one of each of the two facets at a crease)
SIMPLER = 2.0  # so many times fewer poles are worth
DROPPED = 0.01  # spots of this share of the wall's area


def folds(table: EdgeTable, sharp: np.ndarray) -> np.ndarray:
    """Per edge: a crease (``sharp``) that separates the pieces of a wall."""
    return sharp & (table.alpha > np.radians(FOLD_DEG))


def _closest(ctx, tris: np.ndarray, tau: float, deadline: float | None):
    """The closest surface closed round ``tris``, one without a fold first, and the points where it
    folds; ``None`` without any."""
    tube = as_tube(ctx, tris)
    if tube is None:
        return None
    _vertices, _copies, P, tri, topo = tube
    fits: dict[bool, Any] = {}

    def seen(res, folds: np.ndarray) -> bool:
        whole = not len(folds)
        if whole not in fits or res.max_resid < fits[whole][0].max_resid:
            fits[whole] = res, folds
        return whole and res.max_resid <= tau

    for ruled in (True, False):  # (its openings and missing pieces make the ends of a large group)
        fit_sections(P, tri, *topo, tau, accept=lambda res: seen(res, np.zeros((0, 3))),
                     folded=seen, target_share=CLEAN, deadline=deadline, along=(ruled,))
        if True in fits:
            break
    return fits.get(True) or fits.get(False)


def _largest(ctx, tris: np.ndarray, on: np.ndarray, across: np.ndarray) -> np.ndarray:
    """The largest piece of the triangles ``tris[on]`` connected over the edges ``across``, and
    what hangs on it over the others: the pieces that touch no other triangle than its own, and
    those that rise no higher over these edges than ``CHORDS`` of the mesh."""
    tris = tris[on]
    if not len(tris):
        return tris
    piece = ctx.pieces(tris, across)
    area = np.bincount(piece, ctx.area[tris])
    main, n = int(area.argmax()), len(area)
    at = np.full(ctx.m, -1)
    at[tris] = piece
    e = np.unique(ctx.pairs_of(tris))
    p = at[ctx.tri_pairs[e]]
    e, p = e[p[:, 0] != p[:, 1]], p[p[:, 0] != p[:, 1]]
    out = np.zeros(n, bool)
    other = p[(p != main).all(axis=1)]
    out[other[other >= 0]] = True
    e, p = e[(p >= 0).all(axis=1)], p[(p >= 0).all(axis=1)].ravel()
    wide, turn = ctx.table.length[e], np.sin(np.minimum(ctx.table.alpha[e], 0.5 * np.pi))
    edge = np.maximum(np.bincount(p, np.repeat(wide, 2), n), 1e-300)
    rise = 2.0 * area / edge * (np.bincount(p, np.repeat(wide * turn, 2), n) / edge)
    out &= rise > CHORDS * (ctx.facet_cap or 0.0)
    out[main] = False
    keep = ~out[piece]
    whole = ctx.pieces(tris[keep])  # (a sliver may hang on what was left out)
    return tris[keep][whole == whole[(piece[keep] == main).argmax()]]


@guarded
def wall(ctx, tris: np.ndarray, params: Any, across: np.ndarray, deadline: float | None = None
         ) -> tuple[np.ndarray, F.Fit] | None:  # fmt: skip
    """The triangles of the large group ``tris`` that one surface holds and its fit (module notes),
    or ``None``. ``across``: per edge, it is none of the ``folds``."""
    if (swept := swept_fit(ctx, tris, params)) is not None:
        return tris, swept[0]
    tau, total = params.tau_mm, float(ctx.area[tris].sum())
    vi, corner = np.unique(ctx.T[tris], return_inverse=True)
    corner = corner.reshape(-1, 3)
    # (each surface without a fold, which triangles' corners it holds, and if it holds its own data;
    # the first that does and holds the wall, and its triangles)
    data, found, best = tris, [], None

    def kept(k: int, least: float) -> np.ndarray | None:
        """What the surface ``found[k]`` holds in one piece, if that is so much of the wall."""
        surface, on = found[k][0], found[k][1].copy()
        if float(ctx.area[tris[on]].sum()) < least * total:
            return None
        on[on] = ctx.facet_ok(BSPLINE, {"surface": surface}, tris[on], tau)
        on[on] = ctx.walls_ok(surface, tris[on], tau)  # (which that asks only when all pass)
        part = _largest(ctx, tris, on, across)
        return part if float(ctx.area[part].sum()) >= least * total else None

    for _round in range(ROUNDS):
        got = _closest(ctx, data, tau, deadline)
        if got is None:
            break
        res, folds_at = got
        d = np.abs(res.surface.distance(ctx.V[vi], accept=CLEAN * tau))
        far = d[corner].max(axis=1)
        if not len(folds_at):
            found.append((res.surface, far <= tau, res.max_resid <= tau))
            if best is None and found[-1][2]:
                part = kept(len(found) - 1, 1.0 - SPOTS)
                best = None if part is None else (len(found) - 1, part)
            if res.max_resid <= CLEAN * tau:  # nothing pulls at it any longer
                break
        off, reach = far > CLEAN * tau, MARGIN * tau
        if off.any():
            off = ctx.cen[tris[off]]
        else:  # (what stands out of the wall and is followed: its triangles are at the folds)
            off = folds_at
            reach = reach + np.linalg.norm(ctx.V[ctx.T[tris]] - ctx.cen[tris][:, None], axis=2
                                           ).max(axis=1)  # fmt: skip
        clean = _largest(ctx, tris, cKDTree(off).query(ctx.cen[tris])[0] > reach, across)
        if 2.0 * float(ctx.area[clean].sum()) < (1.0 - SPOTS) * total or len(clean) == len(data):
            break
        gone = float(ctx.area[data].sum() - ctx.area[clean].sum())
        if best is not None and not 0.0 < gone <= DROPPED * total:  # (noise pulls everywhere)
            break
        data = clean
    for k in reversed(range(len(found))):  # else the last one: it is of the cleanest data
        if best is None and (part := kept(k, 1.0 - SPOTS)) is not None:
            best = k, part
    if best is None:
        return None
    k, part = best
    poles = [surface.poles[..., 0].size for surface, _on, _own in found]
    least = max(1.0 - SPOTS, float(ctx.area[part].sum()) / total - DROPPED)
    for j in range(len(found) - 1, k, -1):
        if found[j][2] and SIMPLER * poles[j] <= poles[k] and (less := kept(j, least)) is not None:
            k, part = j, less
            break
    g = {"surface": found[k][0]}
    r = np.abs(g["surface"].distance(ctx.V[np.unique(ctx.T[part])]))
    return part, F.Fit(BSPLINE, g, float(r.max()), float(np.sqrt(np.mean(r * r))))


__all__ = ["folds", "wall"]

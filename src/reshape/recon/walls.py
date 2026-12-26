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
* a plane of the part may run out into the wall at a few degrees: the floor of a shallow slot. No
  crease is found there, and the floor hangs on the wall by all of its end. On the mesh of a CAD
  part such a plane is a planar facet of several triangles, and a curved wall is single triangles
  for the most part. So the first fit is to these alone, and the planar facets, those that go on
  into one another nearly flat together (``FLAT_DEG``), are then judged by it and by every later
  surface: they are another face's if it is off most of them by more than ``CLEAN``, or if they turn
  less into such ones than into the wall (the shallow end of the same floor). (The floors of 45
  slots, 14 of the 872 mm^2 that hung together, pulled the skin of a cooled turbine blade 0.15 mm
  off; without them one surface with half the poles holds it to 0.025 mm.) On a wall that is mostly
  planar facets, a ruled one, there is nothing to tell them by;
* what else is no part of the wall pulls at the surface. So this is fitted again (``ROUNDS``)
  without what lies beyond ``CLEAN`` of the tolerance from the last one, and a ``MARGIN`` round it.
  A smooth wall has nothing there (``sections`` refines the surface until its vertices are that
  close), so even a surface that folds shows what to leave out: what it does not hold, or, if it
  follows all, what lies at its folds. Judged is always the whole group;
* a surface may also hold all of it at a price: a face of 0.3 mm^2 beside a cooling passage of
  825 took 138 x 33 poles instead of 35 x 27, and the surface waved by 0.25 mm just outside the
  wall, where its trimming curves pass. So where a few places pull at it (noise does everywhere)
  this is fitted again in the same way, and a surface that is ``SIMPLER`` and leaves next to
  nothing more of the wall (``DROPPED``) is taken instead;
* what was left out round a spot is the wall's for the most part, and the surface, having no data
  there, may be off it. So one that is worse on what it holds than on its data (``WORSE``) is
  fitted to all that, but the margin (``completed``). (Beside a film hole that hung on it, a wall
  lost 4.5 mm^2 of its own, in 170 pieces.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from . import fits as F
from .groupspline import BSPLINE, as_tube, guarded, swept_fit
from .meshgraph import EdgeTable
from .sections import fit_sections
from .slicing import ROUND, RULED, SPAN

SPOTS = 0.1  # share of a wall's area that its surface may leave
CLEAN = 0.5  # of the tolerance: how close a surface comes to a wall that is smooth
MARGIN = 5.0  # tolerances round what is left out: a spline follows it as far as its spans reach
ROUNDS = 3  # fits of a wall, at most
FOLD_DEG = 10.0  # a crease that turns by more is none of the classifier's errors in a smooth wall
CHORDS = 2.0  # (one of each of the two facets at a crease)
SIMPLER = 2.0  # so many times fewer poles are worth
DROPPED = 0.01  # spots of this share of the wall's area
FLAT_DEG = 0.3  # planar facets that meet at less are of one face
WORSE = 1e-3  # share of what a surface holds that may be off it by more than its data and
# ``CLEAN``: the foot of a wall that leaves this one at some angle is always


@dataclass(frozen=True, slots=True)
class _Found:
    """A surface of a wall."""

    surface: Any
    far: np.ndarray  # per triangle of the group: its farthest corner (mm)
    other: np.ndarray  # ... it is on planar facets that are another face's, by this surface
    own: float  # the farthest of its data (mm)
    folds: np.ndarray  # (k, 3) where it folds


def folds(table: EdgeTable, sharp: np.ndarray) -> np.ndarray:
    """Per edge: a crease (``sharp``) that separates the pieces of a wall."""
    return sharp & (table.alpha > np.radians(FOLD_DEG))


def _facets(ctx, tris: np.ndarray) -> np.ndarray:
    """Per triangle of ``tris`` the number of its piece of planar facets (module notes); -1: it is a
    facet by itself, or such pieces are most of ``tris``."""
    ids = ctx.facet_ids(tris)
    flat = np.bincount(ids)[ids] > 1
    out = np.full(len(tris), -1)
    if 2.0 * float(ctx.area[tris[flat]].sum()) <= float(ctx.area[tris].sum()):
        out[flat] = ctx.pieces(tris[flat], ctx.table.alpha < np.radians(FLAT_DEG))
    return out


def _others(ctx, tris: np.ndarray, piece: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Per triangle of ``tris``: it is on a piece of planar facets (``piece``: ``_facets``) that is
    another face's (module notes); ``off``: the wall's surface is off it."""
    area, n = ctx.area[tris], int(piece.max(initial=-1)) + 1
    flat = piece >= 0
    if not off[flat].any():
        return np.zeros(len(tris), bool)
    share = np.bincount(piece[flat], (area * off)[flat], n)
    foreign = np.r_[2.0 * share > np.bincount(piece[flat], area[flat], n), False]  # (the last: -1)
    at = np.full(ctx.m, -1)
    at[tris] = np.arange(len(tris))
    e = ctx.inner_edges(tris)
    a, b = piece[at[ctx.tri_pairs[e]]].T
    a, b, e = np.r_[a, b], np.r_[b, a], np.r_[e, e]
    k = (a >= 0) & (a != b)
    a, b, wide, turn = a[k], b[k], ctx.table.length[e[k]], ctx.table.alpha[e[k]]
    while True:
        to = foreign[b]
        (there, into), (left, back) = ((np.bincount(a[k], wide[k], n + 1),
                                        np.bincount(a[k], (wide * turn)[k], n + 1))
                                       for k in (to, ~to))  # fmt: skip
        more = ~foreign & (there > 0.0) & (into * left < back * there)
        if not more.any():
            return foreign[piece]
        foreign |= more


def _closest(ctx, tris: np.ndarray, sure: np.ndarray, tau: float, deadline: float | None):
    """The closest surface closed round ``tris`` (``sure``: per triangle, it is data), one without a
    fold first, and the points where it folds; ``None`` without any."""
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

    # (its openings and missing pieces make the ends of a large group)
    for axis in (RULED, SPAN, ROUND):
        fit_sections(P, tri, *topo, tau, accept=lambda res: seen(res, np.zeros((0, 3))),
                     folded=seen, target_share=CLEAN, deadline=deadline, along=(axis,), sure=sure)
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


class _Wall:
    """The group ``tris`` and what a surface holds of it."""

    def __init__(self, ctx, tris: np.ndarray, across: np.ndarray, tau: float,
                 deadline: float | None):  # fmt: skip
        self.ctx, self.tris, self.across, self.tau, self.deadline = ctx, tris, across, tau, deadline
        self.area, self.piece = ctx.area[tris], _facets(ctx, tris)
        self.vi, corner = np.unique(ctx.T[tris], return_inverse=True)
        self.corner = corner.reshape(-1, 3)

    def fitted(self, data: np.ndarray, sure: np.ndarray) -> _Found | None:
        """The closest surface to the triangles ``data`` that are ``sure`` to be the wall's."""
        got = _closest(self.ctx, self.tris[data], sure[data], self.tau, self.deadline)
        if got is None:
            return None
        d = got[0].surface.distance(self.ctx.V[self.vi], accept=CLEAN * self.tau)
        d = np.abs(d)[self.corner].max(axis=1)
        other = _others(self.ctx, self.tris, self.piece, d > CLEAN * self.tau)
        return _Found(got[0].surface, d, other, got[0].max_resid, got[1])

    def kept(self, f: _Found, least: float) -> np.ndarray | None:
        """The triangles that the surface holds in one piece, if they are so much (mm^2)."""
        ctx, on = self.ctx, (f.far <= self.tau) & ~f.other
        if float(self.area[on].sum()) < least:
            return None
        on[on] = ctx.facet_ok(BSPLINE, {"surface": f.surface}, self.tris[on], self.tau)
        on[on] = ctx.walls_ok(f.surface, self.tris[on], self.tau)  # (asks only when all pass)
        part = _largest(ctx, self.tris, on, self.across)
        return part if float(ctx.area[part].sum()) >= least else None

    def beyond(self, off: np.ndarray, reach: float | np.ndarray) -> np.ndarray:
        """Per triangle: it is of the largest piece beyond ``reach`` of the points ``off``."""
        on = cKDTree(off).query(self.ctx.cen[self.tris])[0] > reach if len(off) else (
            np.ones(len(self.tris), bool))  # fmt: skip
        return np.isin(self.tris, _largest(self.ctx, self.tris, on, self.across))

    def clean(self, f: _Found) -> np.ndarray:
        """Per triangle: nothing beside it pulls at the surface."""
        ctx, tris = self.ctx, self.tris
        off = (f.far > CLEAN * self.tau) & ~f.other
        if off.any():
            return self.beyond(ctx.cen[tris[off]], MARGIN * self.tau)
        # (what stands out of the wall and is followed: its triangles are at the folds)
        wide = np.linalg.norm(ctx.V[ctx.T[tris]] - ctx.cen[tris][:, None], axis=2).max(axis=1)
        return self.beyond(f.folds, MARGIN * self.tau + wide)

    def completed(self, now: _Found, part: np.ndarray) -> tuple[_Found, np.ndarray]:
        """The surface ``now`` and what it holds, or those that come of fits to all that the last
        one holds, but the margin (module notes)."""
        ctx, last = self.ctx, None
        for _round in range(ROUNDS):
            on = np.isin(self.tris, part)
            worse = on & (now.far > max(CLEAN * self.tau, now.own))
            if self.area[worse].sum() <= WORSE * self.area[on].sum():
                break
            data = self.beyond(ctx.cen[self.tris[~on]], MARGIN * self.tau)
            if last is not None and np.array_equal(data, last):
                break
            more, last = self.fitted(data, ~now.other), data
            if more is None or len(more.folds) or more.own > self.tau:
                break
            held = self.kept(more, float(ctx.area[part].sum()))
            if held is None:
                break
            now, part = more, held
        return now, part


@guarded
def wall(ctx, tris: np.ndarray, params: Any, across: np.ndarray, deadline: float | None = None
         ) -> tuple[np.ndarray, F.Fit] | None:  # fmt: skip
    """The triangles of the large group ``tris`` that one surface holds and its fit (module notes),
    or ``None``. ``across``: per edge, it is none of the ``folds``."""
    if (swept := swept_fit(ctx, tris, params)) is not None:
        return tris, swept[0]
    w, tau, area = _Wall(ctx, tris, across, params.tau_mm, deadline), params.tau_mm, ctx.area[tris]
    every = np.ones(len(tris), bool)
    data, sure = every, w.piece < 0
    first = not sure.all()  # (without the planar facets)
    # (the surfaces without a fold; the first that holds its data and the wall, and its triangles)
    found: list[_Found] = []
    best: tuple[int, np.ndarray] | None = None
    for _fit in range(ROUNDS + first):
        f = w.fitted(data, sure)
        if f is None and not first:
            break
        if f is None:
            first, sure = False, every
            continue
        total = float(area[~f.other].sum())
        if not len(f.folds):
            if first and f.own <= tau and ((f.far > CLEAN * tau) & ~f.other).any():
                first, sure = False, ~f.other  # (the facets that are the wall's have a say as well)
                continue
            found.append(f)
            if best is None and f.own <= tau and (
                    part := w.kept(f, (1.0 - SPOTS) * total)) is not None:  # fmt: skip
                best = len(found) - 1, part
            if f.own <= CLEAN * tau:  # nothing pulls at it any longer
                break
        clean = w.clean(f)
        if 2.0 * float(area[clean].sum()) < (1.0 - SPOTS) * total or clean.sum() == data.sum():
            if not first:
                break
            first, sure = False, every  # (the other facets do not show the wall)
            continue
        gone = float(area[data].sum() - area[clean].sum())
        if best is not None and not 0.0 < gone <= DROPPED * total:  # (noise pulls everywhere)
            break
        first, data, sure = False, clean, ~f.other
    for k in reversed(range(len(found))):  # else the last one: it is of the cleanest data
        least = (1.0 - SPOTS) * float(area[~found[k].other].sum())
        if best is None and (part := w.kept(found[k], least)) is not None:
            best = k, part
    if best is None:
        return None
    k, part = best
    poles = [f.surface.poles[..., 0].size for f in found]
    total, held = float(area[~found[k].other].sum()), float(ctx.area[part].sum())
    least = max((1.0 - SPOTS) * total, held - DROPPED * total)
    for j in range(len(found) - 1, k, -1):
        if (found[j].own <= tau and SIMPLER * poles[j] <= poles[k]
                and (less := w.kept(found[j], least)) is not None):  # fmt: skip
            k, part = j, less
            break
    whole, part = w.completed(found[k], part)
    g = {"surface": whole.surface}
    r = np.abs(g["surface"].distance(ctx.V[np.unique(ctx.T[part])]))
    return part, F.Fit(BSPLINE, g, float(r.max()), float(np.sqrt(np.mean(r * r))))


__all__ = ["folds", "wall"]

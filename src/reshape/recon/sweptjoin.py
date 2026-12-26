"""The pieces of one turned or extruded face, joined to that face (report 39, priority 4).

On a coarse mesh every few facets of a bent wall lie on some cylinder, sphere or torus within the
tolerance, and where its curvature changes, the facets turn as they do at the border of a fillet.
A segmentation cuts such a face in a dozen pieces, and the edges between them, intersections of
surfaces that nearly touch, are nowhere (a block with a wavy top meshed in 24 strips: 18 regions
for six faces, and no solid).

The vertices of an exact mesh know better. Regions beside each other are pieces of one swept face
if one smooth profile holds the vertices of all of them (``swept``) and is shown by them: the
curve through the two points before and the two behind each point of it meets that point as well
(``profiles.steady``; the corners of a polygon do not follow from each other). What the mesh
vouches for stays as it is:

* a surface that holds its vertices exactly, with more points of the profile than the line or the
  circle needs that it has there (``MORE``);
* exact surfaces that go over into each other tangentially: walls and the fillets between them, of
  two facets each. Pieces of a bent face meet at an angle, half the turn from facet to facet.

One region alone may be such a face under another's name (report 44): the slots of a turbine blade
have ends whose vertices miss a cylinder by 0.002 to 0.015 mm, and one profile holds them to 0.0005.
A cylinder within the tolerance is no exact surface, so what came next, looking for those
(``sortout``), took each of these faces apart again: the flat pairs of triangles, a cone by chance.
A region whose surface misses most of its vertices by more than a face of the part does (``LOOSE``)
gets the swept one it shows (``_Pieces.alone``). Otherwise a simple surface stays, though a profile
of a dozen poles is always closer still: the cylinders and planes of a finite-element mesh miss
their vertices by 0.0001 to 0.0006 mm, and a few at their borders by 0.03 mm.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import fits as F
from . import workclock
from .bsurface import TURNED
from .exactsplit import LOOSE
from .gaps import WALL
from .groupspline import BSPLINE, swept_fit
from .meshctx import COPLANAR_RAD, on_two_lines
from .meshgraph import EdgeTable, members
from .partition import compact
from .profiles import CORNER_DEG

MORE = 2  # points of the profile beyond the two of a line or the three of a circle
TANGENT_DEG = 0.5  # exact surfaces that meet at less go over into each other
PARALLEL = 1e-3  # sine: rulings of one extruded face to each other, its facets' normals to them
RULINGS = 4  # parallel edges that give a direction
TRIES = 40  # fits per group of regions beside each other
STEP = 1e-3  # of the mesh's size: how far apart the distances are that give a normal
SAME_MM = 2e-3  # places on a profile this close are one point of it


class _Pieces:
    """The regions of a segmentation, those that may be pieces of a swept face, and the edges
    between them that turn less than a corner."""

    def __init__(self, ctx, table: EdgeTable, labels: np.ndarray, types: dict, fits: dict,
                 params: Any) -> None:  # fmt: skip
        self.ctx, self.table, self.params, self.fits = ctx, table, params, fits
        self.tris = members(labels)
        self.band_mm = F.EXACT_FRACTION * params.tau_mm
        smooth = np.flatnonzero(table.alpha < np.radians(CORNER_DEG))
        beside = np.sort(labels[table.tri[smooth]], axis=1)
        across = beside[:, 0] != beside[:, 1]
        self.edges, self.beside = smooth[across], beside[across]
        self.pairs = np.unique(self.beside, axis=0)
        self.tries = 0

    def exact(self, k: int) -> bool:
        f = self.fits[k]
        return f is not None and f.kind != BSPLINE and f.max_resid <= self.band_mm

    def flat(self, k: int) -> bool:
        """A plane with vertices off the two lines of a strip."""
        if not self.exact(k) or self.fits[k].kind != "plane":
            return False
        return not on_two_lines(self.ctx.V[np.unique(self.ctx.T[self.tris[k]])], self.band_mm)

    def alone(self, k: int) -> F.Fit | None:
        """The swept face that region ``k`` is by itself, though a simple surface within the
        tolerance was taken for it."""
        f = self.fits[k]
        if f is None or f.kind == BSPLINE:
            return None
        if self.ctx.median_resid(self.tris[k], f) <= LOOSE * self.params.tau_mm:
            return None
        got = swept_fit(self.ctx, self.tris[k], self.params, steady=True)
        return None if got is None or got[0].max_resid >= f.max_resid else got[0]

    def free(self, k: int) -> bool:
        """A large wall with a surface that is not swept (``walls``): its own vertices show that."""
        f = self.fits[k]
        return (f is not None and f.kind == BSPLINE and not f.params["surface"].swept
                and len(self.tris[k]) > WALL)  # fmt: skip

    def groups(self, among: Any) -> list[list[int]]:
        """The regions of ``among`` beside each other, two or more."""
        ids = np.array(sorted(among), int)
        e = np.searchsorted(ids, self.pairs[np.isin(self.pairs, ids).all(axis=1)])
        g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(ids), len(ids)))
        n, group = connected_components(g, directed=False)
        return [m.tolist() for m in (ids[group == q] for q in range(n)) if len(m) > 1]

    def tangent(self, group: list[int]) -> bool:
        """Exact surfaces that all go over into each other without an angle."""
        if not all(self.exact(k) for k in group):
            return False
        inside = np.isin(self.beside, group).all(axis=1)
        X = self.ctx.V[self.table.edges[self.edges[inside]]].mean(axis=1)
        steps = STEP * float(np.ptp(self.ctx.V, axis=0).max()) * np.eye(3)
        n = np.zeros((2, len(X), 3))
        for side, regions in enumerate(self.beside[inside].T):
            for k in np.unique(regions).tolist():
                m, f = regions == k, self.fits[k]
                n[side, m] = np.stack([F.residuals(f.kind, f.params, X[m] + s)
                                       - F.residuals(f.kind, f.params, X[m] - s)
                                       for s in steps], axis=1)  # fmt: skip
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-300)
        sine = np.linalg.norm(np.cross(n[0], n[1]), axis=1)
        return bool(sine.max(initial=0.0) <= np.sin(np.radians(TANGENT_DEG)))

    def union(self, group: list[int]) -> tuple[F.Fit | None, list[int]]:
        """The swept face the regions ``group`` are pieces of (or ``None``), and those of them
        that are faces of their own by the points they have on its profile."""
        self.tries += 1
        tris = np.concatenate([self.tris[k] for k in group])
        got = swept_fit(self.ctx, tris, self.params, steady=True)
        if got is None:
            return None, []
        s = got[0].params["surface"]
        turned = s.method == TURNED
        across = s.poles[0] if turned else s.poles[:, 0]
        place = s.seed_uv[:, int(turned)] * np.linalg.norm(np.diff(across, axis=0), axis=1).sum()
        vertices = np.unique(self.ctx.T[tris])
        own = []
        for k in group:
            if self.exact(k):
                x = np.sort(place[np.searchsorted(vertices, np.unique(self.ctx.T[self.tris[k]]))])
                points = 1 + int((np.diff(x) > SAME_MM).sum())
                line = self.fits[k].kind in (("cylinder", "cone") if turned else ("plane",))
                if points >= (2 if line else 3) + MORE:
                    own.append(k)
        return got[0], own

    def ruled(self, k: int) -> bool:
        """Is there a direction that all facets of region ``k`` may be along? (Then the mean square
        of what their normals have of it is as small as the largest one.)"""
        n = self.ctx.fn[self.tris[k]]
        return bool(np.linalg.eigvalsh(n.T @ n / len(n))[0] <= PARALLEL**2 + 1e-12)

    def extruded(self, group: list[int]) -> list[list[int]]:
        """The parts of ``group`` with parallel rulings, the largest first: an edge between two
        facets of an extruded face, each as long as it, has its direction."""
        group = [k for part in self.groups([k for k in group if self.ruled(k)]) for k in part]
        if not group:
            return []
        e = self.ctx.inner_edges(np.concatenate([self.tris[k] for k in group]))
        e = e[self.table.alpha[e] > COPLANAR_RAD]
        d, left, out = self.table.direction[e], np.ones(len(e), bool), []
        for i in np.argsort(-self.table.length[e], kind="stable").tolist():
            if left[i]:
                along = np.linalg.norm(np.cross(d, d[i]), axis=1) <= PARALLEL
                left &= ~along
                if along.sum() >= RULINGS:
                    out += self.groups([k for k in group if np.abs(
                        self.ctx.fn[self.tris[k]] @ d[i]).max() <= PARALLEL])  # fmt: skip
        return sorted(out, key=lambda m: -sum(len(self.tris[k]) for k in m))

    def grown(self, group: list[int]) -> tuple[list[int], F.Fit] | None:
        """A swept region of ``group`` with those beside it that it can be continued over."""
        size = {k: float(self.ctx.area[self.tris[k]].sum()) for k in group}
        for seed in sorted(group, key=lambda k: -size[k]):
            f = self.fits[seed]
            if f is None or f.kind != BSPLINE or not f.params["surface"].swept:
                continue
            face, best, on = [seed], None, True
            while on and self.tries < TRIES:
                at = self.pairs[np.isin(self.pairs, face).any(axis=1)]
                beside = [k for k in np.unique(at).tolist() if k in size and k not in face]
                on = False
                for more in [beside] * (len(beside) > 1) + [[k] for k in beside]:
                    got, own = self.union(face + more)
                    if got is not None and not own:
                        face, best, on = face + more, got, True
                        break
            if best is not None:
                return face, best
        return None


def join_swept(ctx, table: EdgeTable, labels: np.ndarray, types: dict, fits: dict, params: Any,
               deadline: float):  # fmt: skip
    """The segmentation with the pieces of swept faces joined, and those of one piece known
    (module docstring): its labels (numbered without gaps), types, fits and the number of faces."""
    if not params.freeform_fit or not np.isfinite(ctx.exact_mm).any():  # noise shows no profile
        return labels, types, fits, 0
    pieces = _Pieces(ctx, table, labels, types, fits, params)
    todo = pieces.groups([k for k in types if not (pieces.flat(k) or pieces.free(k))])
    joined: list[tuple[list[int], F.Fit]] = []
    while todo and workclock.now() < deadline:
        group = todo.pop()
        if pieces.tangent(group):
            continue
        pieces.tries, face = 0, None
        for part in [group, *pieces.extruded(group)]:
            got, own = pieces.union(part)
            if own:
                todo += pieces.groups([k for k in group if k not in own])
                break
            if got is not None:
                face = part, got
                break
        else:
            face = pieces.grown(group)
        if face is not None:
            joined.append(face)
            todo += pieces.groups([k for k in group if k not in face[0]])
    for k in sorted(set(types) - {k for regions, _fit in joined for k in regions}):
        if workclock.now() < deadline and (fit := pieces.alone(k)) is not None:
            joined.append(([k], fit))
    if not joined:
        return labels, types, fits, 0
    labels, types, fits = labels.copy(), dict(types), dict(fits)
    for regions, fit in joined:
        labels[np.concatenate([pieces.tris[k] for k in regions])] = regions[0]
        types[regions[0]], fits[regions[0]] = BSPLINE, fit
    return *compact(labels, types, fits), len(joined)


__all__ = ["join_swept"]

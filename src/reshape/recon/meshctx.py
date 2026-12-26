"""Per-triangle context of a mesh for surface fitting: normals, areas, centroids, adjacency,
each facet's own chordal allowance, region data for the fits and the facet-consistency test.

(Moved from the 1.3 segmentation, which the fit-driven partition replaces.)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import fits as F
from .meshgraph import EdgeTable, edges_of
from .slices import CIRCLES, torus_circles

LOCAL_SAG_DEG = 60.0  # adjacencies up to this dihedral bound a facet's own chordal error
LOCAL_SAG_FACTOR = 2.0  # as the mesh's global estimate (``facet_cap_mm`` = 2 x sagitta)
ISOTROPIC_SAG = 4.0  # chord errors of one surface's tessellation in two directions (steps 2 : 1)
# of a facet on a doubly curved surface: an equilateral one of side c is c^2 kappa / 6 off at its
# centre, the estimate from its edges (the angle across c / sqrt(3)) is c^2 kappa / 24: 4 times;
# half as much again for one larger than its neighbours
ROUND_SAG = 6.0
DOUBLY_CURVED = ("sphere", "torus")
CURVED = ("cylinder", "cone", *DOUBLY_CURVED)
INNER = 2  # vertices inside a region that show both curvatures: a strip between two circles is
# exactly on a sphere, whatever it was cut from
COPLANAR_RAD = np.radians(0.05)  # triangles of one planar facet (STL rounding)
MIN_FACETS = 3  # planar facets of a curved face: more than any three lines hold
FLAT_VERTICES = 5  # of a planar facet that is a plane of the part (``find_flats``)
DISC_GAP = np.radians(120.0)  # of a round disc: the largest part of its rim without a corner
BENT_OFF = 4.0  # bands: ... unless a curved face may hold its vertices as closely as this,
BENT_SHARE = 0.2  # those beyond its border to a share of their height above it,
BENT_FOLD = np.radians(15.0)  # across the folds below this angle (a crease says nothing of it),
BENT_FOLDS = 64  # of which so many are looked at
BENT_TURNS = 4  # corrections of the direction it is curved in
BENT_BULGE = 4.0  # and bulge over it so many times as far as over one beside it (twice as wide)
# the strips of a round face in 12 to 24 steps (``strip_rows``)
ROW_FOLD = (np.radians(14.5), np.radians(30.5))
ROW_CREASE = np.radians(15.02)  # from here ``mesh.stl``'s estimate takes their folds for creases
ROW_STRIPS = 4
ROW_ALIKE = 1.3  # by what factor neighbours may differ in width and in turn, and
ROW_FLAT = np.radians(3.0)  # the triangles of one strip in direction: 0.01 mm of noise at 1 mm
WIDE = 5.0  # times as wide as the facets beside it, and this share of its border at corners:
WALL_CORNERS = 0.6  # a wall (``wall_sag``)
_STEPS = 9
# points spread over a facet (barycentric)
SPREAD = np.array([(i, j, _STEPS - i - j) for i in range(_STEPS + 1)
                   for j in range(_STEPS + 1 - i)]) / _STEPS  # fmt: skip


def on_two_lines(P: np.ndarray, tau: float) -> bool:
    """Do the points lie within ``tau`` of two lines? Of any three of them two lie on one of the
    lines, so one of three pairs gives it, and the rest has to be on another."""

    def off(A: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-300)
        return np.linalg.norm(np.cross(A - a, d), axis=1)

    for i, j in ((0, 1), (0, 2), (1, 2)):
        rest = P[off(P, P[i], P[j]) > tau]
        if len(rest) < 3:
            return True
        far = rest[np.argmax(np.linalg.norm(rest - rest[0], axis=1))]
        if (off(rest, rest[0], far) <= tau).all():
            return True
    return False


def is_disc(P: np.ndarray, tau: float) -> bool:
    """Are the points, in one plane, the corners of a round disc: within ``tau`` of one circle and
    all the way round it? A piece of a curved face along the rim of a hole has its corners on an
    arc of one."""
    X = P - P.mean(axis=0)
    x = X @ np.linalg.svd(X, full_matrices=False)[2][:2].T
    B = np.column_stack([2.0 * x, np.ones(len(x))])
    x = x - np.linalg.lstsq(B, (x * x).sum(axis=1), rcond=None)[0][:2]
    r, at = np.hypot(x[:, 0], x[:, 1]), np.sort(np.arctan2(x[:, 1], x[:, 0]))
    return bool(np.ptp(r) <= 2.0 * tau and np.diff(np.r_[at, at[0] + 2.0 * np.pi]).max() < DISC_GAP)


def middles(C: np.ndarray) -> np.ndarray:
    """Centre of the smallest circle round each triangle of corners ``C`` (n, 3, 3): of its
    circumcircle, or of its longest edge if it is obtuse. A smooth surface through the corners
    has the facet's normal about there (on a sphere exactly), and not at its centroid."""
    L = ((C[:, [2, 0, 1]] - C[:, [1, 2, 0]]) ** 2).sum(axis=2)  # squared, opposite each corner
    w = L * (L.sum(axis=1, keepdims=True) - 2.0 * L)  # barycentric, of the circumcentre
    w = np.where(w.min(axis=1, keepdims=True) < 0.0, w >= 0.0, w)
    w[w.sum(axis=1) <= 0.0] = 1.0  # two corners in one place
    return np.einsum("ni,nij->nj", w / w.sum(axis=1, keepdims=True), C)


def strip_rows(table: EdgeTable) -> tuple[np.ndarray, np.ndarray]:
    """Per triangle the angle ``t`` at which flat strips of one width ``w`` meet in a row of
    ``ROW_STRIPS`` or more, each turned as its neighbours are, and their chord error ``w t / 8``
    as strips of a round face; zeros for a triangle of none. A strip that meets more than two of
    its like is none of a row: a coarse sphere has four round each facet."""
    m = len(table.triangles)
    fold = (table.alpha >= ROW_FOLD[0]) & (table.alpha <= ROW_FOLD[1])
    if int(fold.sum()) < ROW_STRIPS - 1:
        return np.zeros(m), np.zeros(m)

    def joined(pairs: np.ndarray, n: int) -> np.ndarray:
        g = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        return connected_components(g, directed=False)[1]

    strip = joined(table.tri[table.alpha <= ROW_FLAT], m)
    n = int(strip.max()) + 1
    area = np.bincount(strip, table.tri_area, n)
    N = np.stack([np.bincount(strip, table.tri_area * x, n) for x in table.tri_normal.T], axis=1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
    off = np.einsum("ij,ij->i", table.tri_normal, N[strip]) < np.cos(ROW_FLAT)
    flat = np.bincount(strip, off, n) == 0
    pair = np.sort(strip[table.tri], axis=1)
    e = np.flatnonzero(fold & (pair[:, 0] != pair[:, 1]) & flat[pair].all(axis=1))
    both, of = np.unique(pair[e], axis=0, return_inverse=True)
    long = np.bincount(of.reshape(-1), table.length[e], len(both))
    turn = np.bincount(of.reshape(-1), table.length[e] * table.alpha[e] * table.sign[e], len(both))
    turn = turn / long  # (integers where there is no pair)
    wide = area[both] / long[:, None]
    like = wide.max(axis=1, initial=0.0) <= ROW_ALIKE * wide.min(axis=1, initial=np.inf)
    both, turn, wide = both[like], turn[like], wide[like].mean(axis=1)
    most, least = np.full(n, -np.inf), np.full(n, np.inf)
    for s in (0, 1):
        np.maximum.at(most, both[:, s], turn)
        np.minimum.at(least, both[:, s], turn)
    beside = np.bincount(both.ravel(), minlength=n)
    even = (beside > 0) & (beside <= 2)
    even[even] = (most[even] * least[even] > 0.0) & (
        np.maximum(np.abs(most[even]), np.abs(least[even]))
        <= ROW_ALIKE * np.minimum(np.abs(most[even]), np.abs(least[even])))  # fmt: skip
    use = even[both].all(axis=1)
    row = joined(both[use], n)
    in_row = np.bincount(row, minlength=n)[row] >= ROW_STRIPS
    at, sag = np.zeros(n), np.zeros(n)
    for s in (0, 1):
        np.maximum.at(at, both[use, s], np.abs(turn[use]))
        np.maximum.at(sag, both[use, s], wide[use] * np.abs(turn[use]) / 8.0)
    return np.where(in_row, at, 0.0)[strip], np.where(in_row, sag, 0.0)[strip]


class MeshCtx:
    def __init__(self, table: EdgeTable, facet_cap: float | None = None):
        self.V, self.T = table.vertices, table.triangles
        self.table, self._row_sag, self._wall_sag = table, None, None
        self._pairs_of: Callable[[np.ndarray], np.ndarray] | None = None
        self.facet_cap = facet_cap
        self.m = len(self.T)
        self.fn = table.tri_normal
        self.area = table.tri_area
        self.cen = self.V[self.T].mean(axis=1)
        self.mid = middles(self.V[self.T])
        t = table.tri
        rows = np.concatenate([t[:, 0], t[:, 1]])
        cols = np.concatenate([t[:, 1], t[:, 0]])
        self.adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.m, self.m))
        # per facet: how far the surface it stands for may bulge from it, from its own smooth
        # adjacencies (``d_perp * angle / 8``, as ``mesh.stl``'s estimate, whose 15 degree limit
        # leaves out the tightly curved strips of a coarse tessellation: an aerofoil's edges)
        d = self.cen[t[:, 1]] - self.cen[t[:, 0]]
        d_perp = np.linalg.norm(d - (d * table.direction).sum(1, keepdims=True) * table.direction,
                                axis=1)  # fmt: skip
        sag = np.where(table.alpha <= np.radians(LOCAL_SAG_DEG), d_perp * table.alpha / 8.0, 0.0)
        self.edge_sag, self.tri_pairs = sag, t
        # ... and with the narrower of the two facets on both sides (``own_sag``): a thin strip
        # that meets a wide flat wall at a kink says nothing of a bulge of the wall
        a = self.V[table.edges[:, 0]]
        off = np.stack([np.linalg.norm(np.cross(self.cen[t[:, s]] - a, table.direction), axis=1)
                        for s in (0, 1)])  # fmt: skip
        self.thin_sag = np.where(sag > 0.0, 2.0 * off.min(axis=0) * table.alpha / 8.0, 0.0)
        self.flat_pairs = t[table.alpha <= COPLANAR_RAD]
        self.valence = np.bincount(self.T.ravel(), minlength=len(self.V))
        shared = np.bincount(table.edges.ravel(), minlength=len(self.V))
        self.valence[shared < self.valence] = -1  # on an open border: inside no region
        self.local_cap = False
        # per triangle of a face found at the mesh's own precision (``exactsplit``): how close
        # its vertices are to the face. A surface that takes it over has to be as exact there
        self.exact_mm = np.full(self.m, np.inf)
        self.flat = np.zeros(self.m, bool)  # per triangle: on a plane of the part (``find_flats``)
        self.local_sag = np.zeros(self.m)
        np.maximum.at(self.local_sag, t[:, 0], sag)
        np.maximum.at(self.local_sag, t[:, 1], sag)

    def cap(self, tris: np.ndarray) -> np.ndarray | None:
        """Per triangle of ``tris``: the bound of the facet test's sag term (``None``: none)."""
        if self.facet_cap is None:
            return None
        return np.maximum(self.facet_cap, LOCAL_SAG_FACTOR * self.local_sag[tris])

    def type_cap(self, kind: str, tris: np.ndarray) -> np.ndarray | float | None:
        """The mesh's own bound of the sag term for an analytic type: its global one, and for a
        cylinder or cone over a row of like strips theirs (``strip_rows``), which the global
        estimate leaves out: it takes their folds for creases. A hole of 16 strips was 16 planes."""
        if self.facet_cap is None or kind not in ("cylinder", "cone"):
            return self.facet_cap
        if self._row_sag is None:
            self._row_sag = strip_rows(self.table)[1]
        return np.maximum(self.facet_cap, LOCAL_SAG_FACTOR * self._row_sag[tris])

    def facet_ok(self, kind: str, g: dict, tris: np.ndarray, tau: float) -> np.ndarray:
        """``fits.facet_ok`` of the triangles ``tris``. A B-spline's sag allowance is each
        facet's own chordal bound (``cap``): its own curvature, where the fit is too smooth,
        would narrow the allowance it is judged by. A swept one is known by its vertices, as an
        exact analytic face is: the chord error of the region is allowed (0.265 mm on ABC 2562,
        coarse, at a mesh-wide 0.169), of its thin strips where they meet wider facets: a flat
        wall is not a chord of the curve beside it. A triangle of an exact face is not
        consistent with an analytic surface that leaves its vertices (``exact_mm``): two planes
        a degree apart are a cone within the fit tolerance (ABC 1349); nor is one of a flat
        (``find_flats``) with a curved one."""
        if kind == "bspline" and self.facet_cap is not None:
            if g["surface"].swept:
                own = self.own_sag(tris, self.thin_sag)
                lim = np.full(len(tris), max(self.facet_cap, own) + tau)
            else:
                lim = self.cap(tris) + tau
            ok = F.facet_distance(kind, g, self.V, self.T[tris], accept_mm=lim) <= lim
            if ok.all() and not g["surface"].swept:
                ok &= self.walls_ok(g["surface"], tris, tau)
            return ok
        # analytic types keep the mesh's global cap (``type_cap``): a larger one per facet lets a
        # sphere through a cone band's two circles pass for the cone (disk_000, 45 degree bands);
        # ``local_cap``: a caller that asks for more than two circles (``exactsplit``)
        cap = self.cap(tris) if self.local_cap else self.type_cap(kind, tris)
        if self.local_cap and cap is not None and kind in DOUBLY_CURVED:
            cap = np.maximum(cap, ROUND_SAG * self.local_sag[tris])
        ok = F.facet_ok(kind, g, self.V, self.T[tris], tau, cap=cap, exact=self.local_cap)
        held = np.isfinite(self.exact_mm[tris])
        if ok.any() and held.any():
            t = tris[held]
            d = np.abs(F.residuals(kind, g, self.V[self.T[t]].reshape(-1, 3)))
            ok[held] &= d.reshape(-1, 3).max(axis=1) <= self.exact_mm[t]
        return ok & ~self.flat[tris] if kind in CURVED else ok

    def walls_ok(self, surface, tris: np.ndarray, tau: float) -> np.ndarray:
        """Per triangle of ``tris``: no point of it is farther from the B-spline ``surface`` than
        its ``wall_sag`` and ``tau``. A wall's few vertices do not hold a free surface between
        them: together with the strips of a round at one edge it bulged 0.33 mm out of a flat
        side, 0.02 mm off the centroids and the middles of the edges."""
        ok = np.ones(len(tris), bool)
        lim = self.wall_sag()[tris] + tau
        at = np.flatnonzero(np.isfinite(lim))
        if len(at):
            X = np.einsum("pk,tkj->tpj", SPREAD, self.V[self.T[tris[at]]])
            near = np.repeat(lim[at], len(SPREAD))
            d = np.abs(surface.distance(X.reshape(-1, 3), accept=near)).reshape(len(at), -1)
            ok[at] = d.max(axis=1) <= lim[at]
        return ok

    def wall_sag(self) -> np.ndarray:
        """Per triangle of a wall the bound of its chord error by its own folds (``thin_sag``), and
        infinite for every other one. A wall: a planar facet that ends at corners on most of its
        border and is ``WIDE`` times as wide as every facet beside it across a smooth fold: it is
        no chord of their curve, whatever the chord error elsewhere on the mesh."""
        if self._wall_sag is not None:
            return self._wall_sag
        table, ids = self.table, self.facet_ids(np.arange(self.m))
        n = int(ids.max(initial=-1)) + 1
        pair = np.sort(ids[table.tri], axis=1)
        rim = pair[:, 0] != pair[:, 1]
        corner = np.where(table.alpha > np.radians(LOCAL_SAG_DEG), table.length, 0.0)
        border, corners, own = np.zeros(n), np.zeros(n), np.zeros(n)
        wider = np.full(n, np.inf)
        both, of = np.unique(pair[rim & (self.thin_sag > 0.0)], axis=0, return_inverse=True)
        area = np.bincount(ids, self.area, n)[both]  # over the edge's length: the widths there
        for s in (0, 1):
            np.add.at(border, pair[rim, s], table.length[rim])
            np.add.at(corners, pair[rim, s], corner[rim])
            np.maximum.at(own, pair[rim, s], self.thin_sag[rim])
            np.minimum.at(wider, both[:, s], area[:, s] / area[:, 1 - s])
        wall = np.isfinite(wider) & (wider >= WIDE) & (corners >= WALL_CORNERS * border)
        self._wall_sag = np.where(wall, ISOTROPIC_SAG * own, np.inf)[ids]
        return self._wall_sag

    def holds_locally(self, f, tris: np.ndarray, tau: float) -> bool:
        """The facets within the tolerance of ``f`` plus each one's OWN chord error (from its
        smooth neighbours), not the mesh-wide cap: a B-spline through sparse vertices may
        bulge between them by the chord error of a coarse cylinder elsewhere on the part
        (ABC 1349: 0.36 mm off the true face). A swept one does not (``facet_ok``)."""
        if f.kind == "bspline" and f.params["surface"].swept:
            return bool(self.facet_ok(f.kind, f.params, tris, tau).all())
        lim = LOCAL_SAG_FACTOR * self.local_sag[tris] + tau
        d = F.facet_distance(f.kind, f.params, self.V, self.T[tris], accept_mm=lim)
        return bool((d <= lim).all())

    def facets_exact(self, tris: np.ndarray, tau: float):
        """``fits.choose``'s ``facets_exact`` for a region: the facet test with the exact band
        (``fits.EXACT_FRACTION * tau``) in the place of the tolerance, and the chord error
        bounded by ``ISOTROPIC_SAG`` times the region's own (the largest over its inner
        edges): a tessellation that follows a strip's arc in 13 degree steps does not leave the
        strip's width bulging twenty times farther (a plate's round edge as a sphere); also by
        the mesh's, except for a sphere or torus with vertices inside (``INNER``) - a torus also
        needs the circles that determine it (``CIRCLES``): a cylinder between two equal cones
        has four on one torus, and the angles between them passed for a coarse tessellation
        of it, 4.6 mm off the facets (synthetic disk). ``None`` (no test) without the mesh's
        chord error (``facet_cap``)."""
        if self.facet_cap is None:
            return None
        wide = self.own_sag(tris, self.edge_sag)
        both = self.inner_vertices(tris) >= INNER  # curvatures are shown
        exact = F.EXACT_FRACTION * tau

        def test(f) -> bool:
            shown = both and f.kind in DOUBLY_CURVED
            if shown and f.kind == "torus":
                P = self.V[np.unique(self.T[tris])]
                shown = torus_circles(f.params, P, max(10.0 * f.max_resid, 1e-3)) >= CIRCLES
            cap = (ROUND_SAG / ISOTROPIC_SAG * wide if shown else
                   np.minimum(self.type_cap(f.kind, tris), wide))  # fmt: skip
            return bool(F.facet_ok(f.kind, f.params, self.V, self.T[tris], exact, cap=cap,
                                   exact=True).all())  # fmt: skip

        return test

    def own_sag(self, tris: np.ndarray, edge_sag: np.ndarray) -> float:
        """``ISOTROPIC_SAG`` times the largest chord error inside the region ``tris``, by the one
        at each edge: ``edge_sag`` or ``thin_sag``."""
        return ISOTROPIC_SAG * float(edge_sag[self.inner_edges(tris)].max(initial=0.0))

    def pairs_of(self, tris: np.ndarray) -> np.ndarray:
        """The rows of ``tri_pairs`` with a triangle of ``tris`` (``meshgraph.edges_of``)."""
        if self._pairs_of is None:
            self._pairs_of = edges_of(self.tri_pairs, self.m)
        return self._pairs_of(tris)

    def inner_edges(self, tris: np.ndarray) -> np.ndarray:
        """The rows of ``tri_pairs`` with both triangles in ``tris``, sorted."""
        inside = np.zeros(self.m, bool)
        inside[tris] = True
        e = self.pairs_of(tris)
        # (such an edge is there twice, once for each of its triangles)
        return np.unique(e[inside[self.tri_pairs[e]].all(axis=1)])

    def pieces(self, tris: np.ndarray, across: np.ndarray | None = None) -> np.ndarray:
        """Per triangle of ``tris`` the number of its connected piece among them (``across``: per
        edge, whether it connects its two)."""
        if not len(tris):
            return np.zeros(0, np.int64)
        at = np.full(self.m, -1)
        at[tris] = np.arange(len(tris))
        e = self.inner_edges(tris)
        a, b = at[self.tri_pairs[e if across is None else e[across[e]]]].T
        g = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(tris), len(tris)))
        return connected_components(g, directed=False)[1]

    def facet_ids(self, tris: np.ndarray) -> np.ndarray:
        """Per triangle of ``tris``: its planar facet (connected coplanar triangles)."""
        at = np.full(self.m, -1)
        at[tris] = np.arange(len(tris))
        e = at[self.flat_pairs]
        e = e[(e >= 0).all(axis=1)]
        g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(tris), len(tris)))
        return connected_components(g, directed=False)[1]

    def share_sag(self, tris: np.ndarray, facet: np.ndarray) -> None:
        """One chord error for every planar facet (``facet_ids`` of ``tris``), the largest of its
        triangles'. The half of a quad that lies beside a crease has no smooth edge to tell it:
        the outer rows of a groove 0.14 mm deep between its lines were no part of its torus."""
        own = np.zeros(int(facet.max(initial=-1)) + 1)
        np.maximum.at(own, facet, self.local_sag[tris])
        self.local_sag = self.local_sag.copy()
        self.local_sag[tris] = own[facet]

    def find_flats(self, tris: np.ndarray, band_mm: float) -> None:
        """Marks (``flat``) the triangles of ``tris`` on planar facets that no curved face has, as
        far as the mesh can tell: five vertices or more, within ``band_mm`` of one plane and not on
        two lines, that are a round disc or cannot be bent (``may_be_bent``; ``exactsplit``)."""
        ids = self.facet_ids(tris)
        order = np.argsort(ids, kind="stable")
        bounds = np.searchsorted(ids[order], np.arange(int(ids.max(initial=-1)) + 2))
        for k in np.flatnonzero(np.diff(bounds) >= FLAT_VERTICES - 2):
            reg = tris[order[bounds[k] : bounds[k + 1]]]
            P = self.V[np.unique(self.T[reg])]
            if len(P) >= FLAT_VERTICES and not on_two_lines(P, band_mm):
                f = F.fit_plane(P)
                if f is not None and f.max_resid <= band_mm:
                    n, off = f.params["n"], BENT_OFF * band_mm
                    self.flat[reg] = is_disc(P, off) or not self.may_be_bent(reg, P, n, off)

    def may_be_bent(self, reg: np.ndarray, P: np.ndarray, n: np.ndarray, off_mm: float) -> bool:
        """May the planar facet ``reg`` (vertices ``P``, normal ``n``) be one of a curved face? One
        paraboloid of revolution or parabolic cylinder holds its vertices, within ``off_mm``, and
        those beyond the folds along its border, or a surface so little curved that it is that flat
        all over the facet.

        A patch 0.2 mm wide of a cylinder of radius 250 mm is within 2.5e-5 mm of a plane, and so
        is a triangle of it with a corner cut off by a hole, wherever its five corners are. Taken
        for planes of the part, such facets left the top of a plate with one hole in six faces.

        All corners of a flat on a shaft are on the shaft too, as are those beyond them. But there
        the shaft bulges 14 times as far as over the strips beside it or more, over a facet of it
        1.3 times at most (8916 facets of a blade). And all those of an end in the form of a D, and
        of the first row of a rounding of it, may be on a sphere, as large as it is wide or larger.
        But a face that goes on over a fold turns by it from the middle of one facet to that of the
        next. Where every fold turns too far for one so wide, the piece ends there."""
        e, count = np.unique(self.pairs_of(reg), return_counts=True)
        e = e[(count == 1) & (self.table.alpha[e] < BENT_FOLD)]
        if not len(e):  # creases all round
            return False
        e = e[:: max(len(e) // BENT_FOLDS, 1)]
        pair = self.tri_pairs[e]
        beyond = np.where(np.isin(pair[:, 0], reg), pair[:, 1], pair[:, 0])
        apex = self.T[beyond].sum(axis=1) - self.table.edges[e].sum(axis=1)
        q, way = self.V[self.table.edges[e, 0]], self.V[self.table.edges[e, 1]]
        way = (way - q) / np.maximum(np.linalg.norm(way - q, axis=1, keepdims=True), 1e-300)
        wide = np.linalg.norm(np.cross(P[None] - q[:, None], way[:, None]), axis=2).max(axis=1)
        next_to = np.linalg.norm(np.cross(self.V[apex] - q, way), axis=1)
        bulge = 0.25 * self.table.alpha[e] * wide**2 / np.maximum(wide + next_to, 1e-300)
        if ((bulge > self.facet_cap) & (wide**2 > BENT_BULGE * next_to**2)).all():
            return False
        mid = P.mean(axis=0)
        plane = np.linalg.svd(P - mid, full_matrices=False)[2][:2].T
        plane /= max(float(np.abs((P - mid) @ plane).max()), 1e-300)
        X = np.vstack([P, self.V[np.unique(apex)]]) - mid
        x, z = X @ plane, X @ n
        own, beside = ((self.V[self.T[t]] - mid) @ plane for t in (reg, beyond))
        # each point by what it may be off; those beyond by a share of their height as well
        w = 1.0 / (off_mm + np.r_[np.zeros(len(P)), BENT_SHARE * np.abs(z[len(P) :])])

        def fitted(*bent: np.ndarray) -> tuple[np.ndarray, bool]:
            B = np.column_stack([np.ones(len(x)), x, *bent])
            c = np.linalg.lstsq(B * w[:, None], z * w, rcond=None)[0]
            return c[3:], bool((np.abs(z - B @ c) * w <= 1.0).all())

        def is_facet(bend: float, width) -> bool:
            """Is the piece no larger than a facet of the face may be, that bulges over a triangle
            by ``bend`` times the square of half its width?"""
            most, near = (0.25 * abs(bend) * float(width(C).max()) ** 2 for C in (own, beside))
            return most <= max(self.facet_cap, BENT_BULGE * near)

        (a, b, c), good = fitted(x[:, 0] ** 2, x[:, 0] * x[:, 1], x[:, 1] ** 2)
        bend, axes = np.linalg.eigh([[a, 0.5 * b], [0.5 * b, c]])
        if not good or np.abs(bend).max() <= off_mm:
            return good
        (r,), good = fitted((x * x).sum(axis=1))
        if good:
            return is_facet(r, lambda C: np.linalg.norm(C - np.roll(C, 1, axis=1), axis=2))
        d = axes[:, np.argmax(np.abs(bend))]
        for _ in range(BENT_TURNS):
            s, t = x @ d, x @ np.array([-d[1], d[0]])
            (a,), good = fitted(s * s)
            if good:
                return is_facet(a, lambda C, d=d: np.ptp(C @ d, axis=1))
            (a, b), _good = fitted(s * s, s * t)
            turn = np.arctan2(b, 2.0 * a)
            d = np.cos(turn) * d + np.sin(turn) * np.array([-d[1], d[0]])
        return False

    def shows(self, kind: str, tris: np.ndarray) -> bool:
        """May a surface of this kind take over the exact faces among ``tris``? A curved one
        only where the mesh shows it curved (``MIN_FACETS``): two planes that meet at 0.2
        degrees have six vertices, and those are exactly on a sphere and a cylinder as well."""
        if kind not in CURVED or not np.isfinite(self.exact_mm[tris]).any():
            return True
        return len(np.unique(self.facet_ids(tris))) >= MIN_FACETS

    def inner_vertices(self, tris: np.ndarray) -> int:
        """Vertices with all of their triangles in ``tris``."""
        v, n = np.unique(self.T[tris], return_counts=True)
        return int((n == self.valence[v]).sum())

    def holds(self, f, tris: np.ndarray, tau: float) -> bool:
        """The facet test of a region's accepted fit: at the tolerance, or, for an exact one, at
        the exact band (``facets_exact``)."""
        if self.facet_ok(f.kind, f.params, tris, tau).all():
            return True
        test = self.facets_exact(tris, tau)
        return test is not None and f.max_resid <= F.EXACT_FRACTION * tau and test(f)

    def neighbors(self, tris: np.ndarray) -> np.ndarray:
        if len(tris) == 0:
            return tris
        sub = self.adj[tris]
        return np.unique(sub.indices)

    def weights(self, tris: np.ndarray) -> np.ndarray:
        """Per vertex of ``region_data`` (its order): a third of the area of its triangles in
        ``tris`` (the share of the surface it samples)."""
        vi, inv = np.unique(self.T[tris], return_inverse=True)
        return np.bincount(inv.reshape(-1), weights=np.repeat(self.area[tris] / 3.0, 3),
                           minlength=len(vi))  # fmt: skip

    def median_resid(self, tris: np.ndarray, fit: F.Fit) -> float:
        """Median distance of the vertices of ``tris`` from the surface, by their ``weights`` (a
        fine band of a neighbour weighs its area)."""
        r = np.abs(F.residuals(fit.kind, fit.params, self.V[np.unique(self.T[tris])]))
        w = self.weights(tris)
        order = np.argsort(r)
        cw = np.cumsum(w[order])
        return float(r[order][np.searchsorted(cw, 0.5 * cw[-1])])

    def region_data(self, tris: np.ndarray):
        """What ``fits.fit_type`` takes: the region's vertices (their numbers and positions), its
        facets' normals with the points they belong to (``middles``), its vertices' normals."""
        vi, at = np.unique(self.T[tris], return_inverse=True)
        P = self.V[vi]
        FN = self.fn[tris]
        TC = self.mid[tris]
        w = self.area[tris][:, None] * FN
        VN = np.zeros((len(vi), 3))
        for corner in at.reshape(-1, 3).T:
            np.add.at(VN, corner, w)
        nr = np.linalg.norm(VN, axis=1, keepdims=True)
        VN = np.divide(VN, nr, out=np.zeros_like(VN), where=nr > 0)
        return vi, P, FN, TC, VN

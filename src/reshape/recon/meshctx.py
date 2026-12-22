"""Per-triangle context of a mesh for surface fitting: normals, areas, centroids, adjacency,
each facet's own chordal allowance, region data for the fits and the facet-consistency test.

(Moved from the 1.3 segmentation, which the fit-driven partition replaces.)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import fits as F
from .meshgraph import EdgeTable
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


class MeshCtx:
    def __init__(self, table: EdgeTable, facet_cap: float | None = None):
        self.V, self.T = table.vertices, table.triangles
        self.facet_cap = facet_cap
        self.m = len(self.T)
        self.fn = table.tri_normal
        self.area = table.tri_area
        self.cen = self.V[self.T].mean(axis=1)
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
        self.flat_pairs = t[table.alpha <= COPLANAR_RAD]
        self.valence = np.bincount(self.T.ravel(), minlength=len(self.V))
        shared = np.bincount(table.edges.ravel(), minlength=len(self.V))
        self.valence[shared < self.valence] = -1  # on an open border: inside no region
        self.local_cap = False
        # per triangle of a face found at the mesh's own precision (``exactsplit``): how close
        # its vertices are to the face. A surface that takes it over has to be as exact there
        self.exact_mm = np.full(self.m, np.inf)
        self.local_sag = np.zeros(self.m)
        np.maximum.at(self.local_sag, t[:, 0], sag)
        np.maximum.at(self.local_sag, t[:, 1], sag)

    def cap(self, tris: np.ndarray) -> np.ndarray | None:
        """Per triangle of ``tris``: the bound of the facet test's sag term (``None``: none)."""
        if self.facet_cap is None:
            return None
        return np.maximum(self.facet_cap, LOCAL_SAG_FACTOR * self.local_sag[tris])

    def facet_ok(self, kind: str, g: dict, tris: np.ndarray, tau: float) -> np.ndarray:
        """``fits.facet_ok`` of the triangles ``tris``. A B-spline's sag allowance is each
        facet's own chordal bound (``cap``): its own curvature, where the fit is too smooth,
        would narrow the allowance it is judged by. A triangle of an exact face is not
        consistent with an analytic surface that leaves its vertices (``exact_mm``): two planes
        a degree apart are a cone within the fit tolerance (ABC 1349)."""
        if kind == "bspline" and self.facet_cap is not None:
            lim = self.cap(tris) + tau
            return F.facet_distance(kind, g, self.V, self.T[tris], accept_mm=lim) <= lim
        # analytic types keep the mesh's global cap: a larger one per facet lets a sphere
        # through a cone band's two circles pass for the cone (disk_000, 45 degree bands);
        # ``local_cap``: a caller that asks for more than two circles (``exactsplit``)
        cap = self.cap(tris) if self.local_cap else self.facet_cap
        if self.local_cap and cap is not None and kind in DOUBLY_CURVED:
            cap = np.maximum(cap, ROUND_SAG * self.local_sag[tris])
        ok = F.facet_ok(kind, g, self.V, self.T[tris], tau, cap=cap, exact=self.local_cap)
        held = np.isfinite(self.exact_mm[tris])
        if ok.any() and held.any():
            t = tris[held]
            d = np.abs(F.residuals(kind, g, self.V[self.T[t]].reshape(-1, 3)))
            ok[held] &= d.reshape(-1, 3).max(axis=1) <= self.exact_mm[t]
        return ok

    def holds_locally(self, f, tris: np.ndarray, tau: float) -> bool:
        """The facets within the tolerance of ``f`` plus each one's OWN chord error (from its
        smooth neighbours), not the mesh-wide cap: a B-spline through sparse vertices may
        bulge between them by the chord error of a coarse cylinder elsewhere on the part
        (ABC 1349: 0.36 mm off the true face)."""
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
        inside = np.zeros(self.m, bool)
        inside[tris] = True
        own = self.edge_sag[inside[self.tri_pairs[:, 0]] & inside[self.tri_pairs[:, 1]]]
        wide = ISOTROPIC_SAG * float(own.max(initial=0.0))
        both = self.inner_vertices(tris) >= INNER  # curvatures are shown
        exact = F.EXACT_FRACTION * tau

        def test(f) -> bool:
            shown = both and f.kind in DOUBLY_CURVED
            if shown and f.kind == "torus":
                P = self.V[np.unique(self.T[tris])]
                shown = torus_circles(f.params, P, max(10.0 * f.max_resid, 1e-3)) >= CIRCLES
            cap = ROUND_SAG / ISOTROPIC_SAG * wide if shown else min(self.facet_cap, wide)
            return bool(F.facet_ok(f.kind, f.params, self.V, self.T[tris], exact, cap=cap,
                                   exact=True).all())  # fmt: skip

        return test

    def facet_ids(self, tris: np.ndarray) -> np.ndarray:
        """Per triangle of ``tris``: its planar facet (connected coplanar triangles)."""
        at = np.full(self.m, -1)
        at[tris] = np.arange(len(tris))
        e = at[self.flat_pairs]
        e = e[(e >= 0).all(axis=1)]
        g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(tris), len(tris)))
        return connected_components(g, directed=False)[1]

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

    def region_data(self, tris: np.ndarray):
        vi = np.unique(self.T[tris])
        P = self.V[vi]
        FN = self.fn[tris]
        TC = self.cen[tris]
        w = self.area[tris][:, None] * FN
        vn = np.zeros((len(self.V), 3))
        for k in range(3):
            np.add.at(vn, self.T[tris][:, k], w)
        VN = vn[vi]
        nr = np.linalg.norm(VN, axis=1, keepdims=True)
        VN = np.divide(VN, nr, out=np.zeros_like(VN), where=nr > 0)
        return vi, P, FN, TC, VN

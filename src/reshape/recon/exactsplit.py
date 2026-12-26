"""The exact analytic faces of a mesh (report 36, priorities 2 and 6).

On a CAD or FE mesh the vertices lie on the part's surfaces to rounding. At the fit tolerance a
cylinder grows on over the plane tangent to it, no piece is exact any more, and a chain of
tangent faces ended up as one B-spline (ABC 2238: 26 faces; ABC 2556: 22). ``exact_faces``
grows at the mesh's own precision instead, on the whole mesh: a triangle of another face is off
by far more than that, so neither creases nor smooth groups are needed to stop it (the
classifier's false tangent edges cut the fillets of Fusion 124815 into pieces too small to
recognise). What it leaves goes through the segmentation as before.

There every region that outgrows what its surface needs is a face of the part, so each round keeps
**all** the disjoint regions its seeds find; the sequential splitter keeps one.

What a curved face needs (``supported``):

- ``MIN_FACETS`` planar facets (coplanar triangles are one facet). Two quads of
  a tessellated arc are three parallel lines, and a circle passes through any three points;
- ``EXCESS`` more vertices than its surface has parameters. The well supported faces are taken
  first and the others from what they leave: a strip between two circles is exactly a cone,
  also where it runs from a fillet's end into the sphere of its corner;
- for a sphere or a torus, vertices inside it (``INNER``): a strip between two circles is
  exactly on a sphere whatever it was cut from, and shows only one of the two curvatures;
- facets as exact as its vertices (``MeshCtx.facets_exact``: a torus passes through any three
  circles about one axis), and whole facets only: three corners of a plane's triangle on the
  rim of the fillet beside it lie on the fillet as well;
- a residual well inside the band it grew in (``QUIET``). A patch of another surface grows until
  its residual fills the band; its type is then chosen again, and the region grown on;
- an end (``JUMP``). On a dense freeform mesh (a NASA vane) any small patch is within the band
  of some torus, and the distance beyond it drifts on; past a real face's rim it jumps.

The band is ``LEVELS[0]`` of the fit tolerance (1e-4 mm at 0.05 mm; a CAD export is exact to
1e-7). A region that fills it is grown on at ``LOOSE`` of the tolerance and judged there, with
``LOOSE_EXCESS`` (``loosely``): a part whose edges the CAD system kept to 1e-4 mm has its
vertices as far off its faces (ABC 302: 6e-5 mm on cylinders and tori between exact planes).
These take what the exact faces leave (``settle``), before the barely supported ones: four of
their lines and a plane between them are exactly on a cone.
Only a mesh whose own planar facets are less flat than the first band (``precision``: nodes
written with few digits) is searched at the exact band instead, for faces of
``ROUNDED_EXCESS``: four lines of an extruded wave are within that band of a cylinder nearly
anywhere, and fifty vertices of a twisted tube within a quarter of it of a torus.

**Rows.** On a finely meshed torus one row of facets between two arcs is exactly a cylinder, and the
next row is off it by a jump: with a cylinder of one row the rows beside it are tried as a
torus (``with_next_rows``; Fusion 116576 has twelve, none was found). The rows of a swept surface,
one row of facets each, are given back (``slices``). At the loose band a row says even less: eight
strips of an extruded wave are within 2e-4 mm of a cylinder where its curvature is largest. There
it is a face only between creases and other faces, not beside smooth facets that are on none
(``open_rows``; all of ABC 302, 1349 and 2238 are, of the false ones none was).

**Borrowed.** A few facets, or a whole row, that a face has from its neighbours are taken from it
before it is judged, a facet between two curved faces is divided among them, a triangle beyond a
face's smooth end is cut off, and the slivers left of a plane go to it (``borrowed``).

**Flats.** A planar facet with five vertices or more that do not lie on two lines is a plane of the
part and no facet of a curved face: a strip of a cylinder or cone has its vertices on two of its
lines, a facet of a doubly curved face has three or four. It is left out of the search for curved
faces, and no curved face takes it over later (``MeshCtx.flat``), unless it is too small for its
corners to show a curvature such as its border has. A round disc always is one: at the end of a
rounded pin it is with the first row of the fillet exactly on a sphere, and on the fillet as well
(ABC 2556). Only on an exact mesh: with noise three facets of a cone in five hundred are as flat.
One of as many vertices as a well supported face has (``EXCESS``) is a face whatever is beside it,
if it has an end (``JUMP``): where a slightly curved wall is finely meshed, round the feet of pins,
thirty triangles are as flat.

**Planes** come last. The axial strips of a finely meshed cylinder, or of an extruded blade, are
planar facets too; one is a face of the part when most of its rim is against exact curved faces
or creases (``PLANE_RIM``), not against more strips at a slight angle, and it is not one of a
``series`` of ``CHAIN`` or more facets of like size. Such series between creases are also where
the seeds missed a curved face (the wall of a slot): each is searched once more (``missed``).
"""

from __future__ import annotations

import copy
import dataclasses
import heapq
import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import fits as F
from . import workclock
from .borrowed import between, ears, own_facets, shared_rows, whole_planes
from .identify import DOF, flattened, on_quadric
from .merge import merge_regions
from .meshctx import DOUBLY_CURVED, INNER, MIN_FACETS
from .precision import precision
from .slices import CHAIN, CIRCLES, arcs, next_row, swept_rows, torus_circles

EXCESS = (12, 2)  # vertices beyond a surface's parameters: the well supported faces first
ROUNDED_EXCESS = 40  # ... on a mesh of rounded nodes
LEVELS = (0.002, F.EXACT_FRACTION)  # shares of the fit tolerance: an exact mesh, a rounded one
LOOSE = 0.02  # ... an exact mesh whose vertices are only as near its faces as its edges are,
LOOSE_EXCESS = 8  # ... and the spare vertices of a face found there
OUTGROWN = 5.0  # times its residual: a face that grows beyond this grows into its neighbour
QUIET = 0.25  # of the band: a face's residual is the mesh's rounding, far below it
JUMP = 10.0  # bands: how far the facets beyond a face's rim are off its surface
REGROWN = 6  # times a region is grown on: with a richer type once its residual fills the band,
# with its better fit (a torus from twelve facets is a thousandth off) until nothing is added
FIT_EVALS = 60  # of a fit's refinement (half the usual: a torus still converges)
SEEDS = 16  # per round
SEED_SIZES = (12, 4)  # triangles of a seed patch: a well supported face's, a strip's
IDLE_ROUNDS = 3  # rounds without a face that end a pass over a large mesh,
IDLE_SMALL = 15  # ... over one of at most SMALL triangles (a small torus is found only from a
SMALL = 4000  # seed in its middle, a few of its facets away from every other face)
LARGE_MESH = 300_000  # triangles: the smooth patches of a larger one get their own seeds; a round
# over the rest is idle if its faces are smaller than its seeds (slices of a free-form skin)
PLANE_RIM = 0.6  # share of a planar face's rim against curved faces or creases
LIKE = 4.0  # areas of two strips of one series, at most
CREASE_DEG = 15.0  # facets meeting at this or more are not neighbours on a fine strip


class _Search:
    """The state of one search: the triangles ``mask`` and the ``faces`` found so far."""

    def __init__(self, ctx, table, tris: np.ndarray, params) -> None:
        self.ctx = copy.copy(ctx)
        self.ctx.local_cap = True  # each facet's own chord error: a corner's facets are coarser
        self.table, self.params = table, params
        self.mask = np.zeros(ctx.m, bool)
        self.mask[tris] = True
        self.assigned = np.zeros(ctx.m, bool)
        self.swept = np.zeros(ctx.m, bool)  # of a row given back: its strips are no planes
        self.facet = np.full(ctx.m, -1)
        self.facet[tris] = ctx.facet_ids(tris)
        self.facet_size = np.bincount(self.facet[tris])
        self.ctx.share_sag(tris, self.facet[tris])
        self.length = np.linalg.norm(ctx.V[table.edges[:, 0]] - ctx.V[table.edges[:, 1]], axis=1)
        i, j = table.tri.T
        w = np.r_[self.length, self.length]
        self.shared = sp.csr_matrix((w, (np.r_[i, j], np.r_[j, i])), shape=(ctx.m, ctx.m))
        self.faces: list[tuple[np.ndarray, str, F.Fit]] = []
        self.filled: list[tuple[np.ndarray, F.Fit]] = []  # regions no type holds quietly
        self.later: list[tuple[np.ndarray, F.Fit]] = []  # faces at the loose band

    def take(self, reg: np.ndarray, fit) -> None:
        self.assigned[reg] = True
        self.faces.append((reg, fit.kind, fit))

    def strip_patch(self, seed: int, size: int) -> np.ndarray:
        """The ``size`` triangles reached from ``seed`` across the longest edges: along the
        strips of a fillet whose facets are a hundred times longer than wide, where the
        nearest triangles belong to the faces at its ends."""
        patch, seen, heap = [], {int(seed)}, [(0.0, int(seed))]
        g = self.shared
        while heap and len(patch) < size:
            t = heapq.heappop(heap)[1]
            patch.append(t)
            a, b = g.indptr[t], g.indptr[t + 1]
            for q, w in zip(g.indices[a:b].tolist(), g.data[a:b].tolist(), strict=True):
                if q not in seen and self.mask[q] and not self.assigned[q]:
                    seen.add(q)
                    heapq.heappush(heap, (-w, q))
        return np.array(patch)

    def smooth_patch(self, seed: int, size: int) -> np.ndarray:
        """The ``size`` triangles reached from ``seed`` across the smoothest edges, none across a
        crease: along the strips of a wall lower than they are wide, whose nearest triangles
        and longest edges belong to the planes above and below it."""
        patch, seen, heap = [], {int(seed)}, [(0.0, int(seed))]
        g = self.turn
        while heap and len(patch) < size:
            t = heapq.heappop(heap)[1]
            patch.append(t)
            a, b = g.indptr[t], g.indptr[t + 1]
            for q, w in zip(g.indices[a:b].tolist(), g.data[a:b].tolist(), strict=True):
                if q not in seen and self.mask[q] and not self.assigned[q]:
                    seen.add(q)
                    heapq.heappush(heap, (w, q))
        return np.array(patch)

    def whole_facets(self, reg: np.ndarray) -> np.ndarray:
        """``reg`` without the triangles of planar facets it holds in part."""
        ids, n = np.unique(self.facet[reg], return_counts=True)
        return reg[np.isin(self.facet[reg], ids[n == self.facet_size[ids]])]

    def ends(self, reg: np.ndarray, fit, tau: float) -> bool:
        """The surface ends at the region's rim: the facets beyond it (on no face yet) are off
        it by a jump, not by a little more than the band."""
        nb = np.setdiff1d(self.ctx.neighbors(reg), reg)
        nb = nb[self.mask[nb] & ~self.assigned[nb]]
        if not len(nb):
            return True
        P = self.ctx.V[self.ctx.T[nb]].reshape(-1, 3)
        d = np.abs(F.residuals(fit.kind, fit.params, P)).reshape(-1, 3).max(axis=1)
        return float(np.median(d)) >= JUMP * tau

    def one_row(self, reg: np.ndarray, kind: str) -> bool:
        return kind in ("cylinder", "cone") and not self.ctx.inner_vertices(reg)

    def undetermined(self, reg: np.ndarray, fit, tau: float) -> bool:
        """A torus of three circles or fewer: one passes through any three."""
        P = self.ctx.V[np.unique(self.ctx.T[reg])]
        return fit.kind == "torus" and torus_circles(fit.params, P, JUMP * tau) < CIRCLES

    def with_next_rows(self, reg: np.ndarray, fit) -> np.ndarray:
        """A cylinder or cone of one row of facets, with the rows across its two arcs (``reg``
        itself when it is none, or a crease or a face found already is there)."""
        if not self.one_row(reg, fit.kind):
            return reg
        inside = np.zeros(self.ctx.m, bool)
        inside[reg] = True
        near = self.ctx.pairs_of
        rim = arcs(self.table, reg, inside, np.asarray(fit.params["a"], float), near)
        rim = rim[self.table.alpha[rim] < math.radians(CREASE_DEG)]
        return np.r_[reg, next_row(self.table, inside, rim, self.mask & ~self.assigned, near)]

    def torus_of_row(self, reg: np.ndarray, fit, p):
        """One row of a torus is exactly a cylinder: the row with those beside it and the torus
        that holds them (at the band ``p`` has), or ``None``. The row of a sphere is one as well
        (without the sphere it became a torus of major radius 0, which has no face)."""
        from .segment import _simplest

        wide = self.with_next_rows(reg, fit)
        if len(wide) <= len(reg):
            return None
        f, ok = _simplest(self.ctx, wide, dataclasses.replace(p, type_order=DOUBLY_CURVED))
        good = ok and f.max_resid <= QUIET * p.tau_mm
        return (wide, f) if good and not self.undetermined(wide, f, p.tau_mm) else None

    def supported(self, reg: np.ndarray, fit, excess: int, tau: float) -> bool:
        if fit.kind in DOUBLY_CURVED and self.ctx.inner_vertices(reg) < INNER:
            return False
        return (self.ends(reg, fit, tau)
                and len(np.unique(self.ctx.T[reg])) >= DOF[fit.kind] + excess
                and len(np.unique(self.facet[reg])) >= MIN_FACETS
                and fit.max_resid <= QUIET * tau
                and bool(self.ctx.facets_exact(reg, self.params.tau_mm)(fit)))  # fmt: skip

    def curved(self, seed: int, size: int, excess: int, tau: float, smooth: bool = False):
        """The curved face through triangle ``seed``: ``(triangles, fit)`` or ``None``.
        ``smooth``: from its ``smooth_patch`` only."""
        from .segment import _seed_patch

        ctx = self.ctx
        p = dataclasses.replace(self.params, tau_mm=tau, refine=FIT_EVALS)
        torus = dataclasses.replace(p, type_order=("torus",))
        row = dataclasses.replace(p, type_order=("cylinder", "cone"))
        patches = ((self.smooth_patch(seed, size),) if smooth else
                   (_seed_patch(ctx, seed, self.mask, self.assigned, size),
                    self.strip_patch(seed, size)))  # fmt: skip
        self.filled = []
        for patch in patches:
            quadric = on_quadric(ctx.V[np.unique(ctx.T[patch])], tau)
            got = self.grown(patch, p if quadric else torus, tau)
            if (got is not None and quadric and got[1].kind in DOUBLY_CURVED
                    and ctx.inner_vertices(got[0]) < INNER):  # fmt: skip
                # a flat ring is exactly on a sphere as well, which comes first (the simplest)
                got = self.grown(patch, row, tau)
            if got is not None:
                reg = self.whole_facets(got[0])
                if len(reg) and self.supported(reg, got[1], excess, tau):
                    return reg, got[1]
        for reg, fit in self.filled:
            got = self.loosely(reg, fit, tau)
            if got is not None:
                self.later.append(got)
                break
        return None

    def loosely(self, reg: np.ndarray, fit, tau: float):
        """The face a region belongs to on a mesh that is only as exact as its edges are:
        ``(triangles, fit)``, or ``None`` when it is none there either."""
        from .segment import _grow

        loose = LOOSE * self.params.tau_mm
        if tau >= loose:
            return None
        p = dataclasses.replace(self.params, tau_mm=loose, refine=FIT_EVALS)
        reg, fit = _grow(self.ctx, reg, self.mask, self.assigned, fit, loose, p)
        torus = self.torus_of_row(reg, fit, p)
        if torus is not None:
            reg, fit = _grow(self.ctx, torus[0], self.mask, self.assigned, torus[1], loose, p)
        reg = self.whole_facets(reg)
        good = len(reg) and self.supported(reg, fit, LOOSE_EXCESS, loose)
        return (reg, fit) if good else None

    def settle(self, tau: float) -> None:
        """The faces found at the loose band take what the exact ones left, the best supported
        first; then every face takes the rest of itself: of a loose one a part may be exact."""
        spare = [len(np.unique(self.ctx.T[r])) - DOF[f.kind] for r, f in self.later]
        for k in np.argsort(spare, kind="stable")[::-1]:
            reg, fit = self.later[k]
            reg = reg[~self.assigned[reg]]
            got = self.loosely(reg, fit, tau) if len(reg) else None
            if got is not None:
                self.take(*got)
        self.later = []
        for k, (reg, kind, fit) in enumerate(self.faces):
            got = self.loosely(reg, fit, tau) if kind != "plane" else None
            if (got is not None and len(got[0]) > len(reg)
                    and got[1].max_resid <= OUTGROWN * fit.max_resid):  # fmt: skip
                self.assigned[got[0]] = True
                self.faces[k] = (got[0], got[1].kind, got[1])

    def grown(self, patch: np.ndarray, p, tau: float):
        """The region grown from ``patch`` with the types ``p`` allows and its fit, or ``None``."""
        from .segment import _grow, _simplest

        ctx, mask, assigned = self.ctx, self.mask, self.assigned
        fit, ok = _simplest(ctx, patch, p)
        if not ok or fit.kind == "plane":
            return None
        reg, fit = _grow(ctx, patch, mask, assigned, fit, tau, p)
        torus = self.torus_of_row(reg, fit, p)
        if torus is not None:
            reg, fit = _grow(ctx, torus[0], mask, assigned, torus[1], tau, p)
        for _ in range(REGROWN):
            n = len(reg)
            if fit.max_resid > QUIET * tau:  # a few facets of a dense torus are a cylinder's
                full = reg, fit
                fit, ok = _simplest(ctx, reg, dataclasses.replace(p, tau_mm=QUIET * tau))
                if not ok or fit.kind == "plane":
                    self.filled.append(full)  # (tried when its own facets are no face)
                    own = own_facets(ctx, self.facet, *full, p.fit_options())
                    torus = None if own is None else self.torus_of_row(*own, p)
                    if torus is None:
                        return own
                    reg, fit = torus
                n = -1
            reg, fit = _grow(ctx, reg, mask, assigned, fit, tau, p)
            if len(reg) == n:
                break
        return reg, fit

    def curved_faces(self, tau: float, excess: int, size: int, rng, deadline) -> None:
        from .segment import _pick_seeds

        tried, idle = np.zeros(self.ctx.m, bool), 0
        most = IDLE_SMALL if self.ctx.m <= SMALL and size == SEED_SIZES[0] else IDLE_ROUNDS
        least = SEEDS * size if self.ctx.m > LARGE_MESH else 1  # triangles on a round's faces
        while idle < most and workclock.now() < deadline:
            free = np.flatnonzero(self.mask & ~self.assigned & ~tried)
            if not len(free):
                break
            found, n_later = [], len(self.later)
            for seed in _pick_seeds(self.ctx, free, SEEDS, rng):
                if tried[seed]:
                    continue  # on a face another seed of this round found
                tried[self.facet == self.facet[seed]] = True
                got = self.curved(seed, size, excess, tau)
                if got is not None:
                    reg, fit = got
                    spare = len(np.unique(self.ctx.T[reg])) - DOF[fit.kind]
                    found.append((spare, -len(found), reg, fit))
                    tried[reg] = True
            for reg, _fit in self.later[n_later:]:
                tried[reg] = True
            n = sum(len(reg) for *_k, reg, _fit in found + self.later[n_later:])
            idle = 0 if n >= least else idle + 1
            for _n, _k, reg, fit in sorted(found, key=lambda x: x[:2], reverse=True):
                if not self.assigned[reg].any():
                    self.take(reg, fit)
                else:
                    tried[reg] = False
        self.settle(tau)

    def smooth_patches(self, tau: float, deadline) -> None:
        """One seed after another in each patch of facets that join without a crease, the patch
        with most triangles first, until one finds nothing (``curved_faces`` goes on from there). A
        mesh of a million triangles has thousands of faces, and nearly all of its triangles are on a
        few: of the cylinders of a cooled turbine blade random seeds found one in six, these four in
        five."""
        ctx, tri = self.ctx, self.table.tri
        free = self.mask & ~self.assigned
        e = (self.table.alpha < math.radians(CREASE_DEG)) & free[tri].all(axis=1)
        g = sp.coo_matrix((np.ones(int(e.sum())), (tri[e, 0], tri[e, 1])), shape=(ctx.m, ctx.m))
        n, patch = connected_components(g, directed=False)
        patch[~free] = -1
        order = np.argsort(patch, kind="stable")
        at = np.searchsorted(patch[order], np.arange(n + 1))
        size = np.diff(at)
        for k in np.argsort(-size, kind="stable")[: int((size >= MIN_FACETS).sum())]:
            left, got = order[at[k] : at[k + 1]], True
            while got is not None and workclock.now() < deadline:
                left = left[~self.assigned[left]]
                if (len(np.unique(self.facet[left])) < MIN_FACETS
                        or len(np.unique(ctx.T[left])) < DOF["cylinder"] + EXCESS[-1]):  # fmt: skip
                    break
                seed = int(left[np.argmax(ctx.area[left])])
                for excess, few in zip(EXCESS, SEED_SIZES, strict=True):
                    got = self.curved(seed, few, excess, tau)
                    if got is not None:
                        self.take(*got)
                        break
        self.settle(tau)

    def give_back_slices(self, tau: float) -> None:
        """Rows of swept surfaces are no faces (``slices``)."""
        from .segment import _simplest

        ctx = self.ctx
        p = dataclasses.replace(self.params, refine=FIT_EVALS, type_order=("cylinder", "cone"))

        def axis_of(tris: np.ndarray) -> np.ndarray | None:
            if len(np.unique(ctx.T[tris])) <= DOF["cone"]:
                return None
            fit, ok = _simplest(ctx, tris, p)
            return np.asarray(fit.params["a"], float) if ok else None

        rows = {k: (reg, np.asarray(fit.params["a"], float))
                for k, (reg, kind, fit) in enumerate(self.faces)
                if self.one_row(reg, kind) or self.undetermined(reg, fit, tau)}  # fmt: skip
        gone = swept_rows(ctx.V, ctx.T, self.table, rows, self.mask & ~self.assigned, axis_of,
                          ctx.pairs_of)  # fmt: skip
        for k in gone:
            self.assigned[self.faces[k][0]] = False
            self.swept[self.faces[k][0]] = True
        self.faces = [f for k, f in enumerate(self.faces) if k not in gone]

    def give_back_borrowed(self, tau: float) -> None:
        """A torus of three circles without the rows that are its neighbours' as well: what is
        left is the cylinder or cone it is exactly, or no face (a flat ring: ``planes``)."""
        from .segment import _grow, _simplest

        p = dataclasses.replace(self.params, refine=FIT_EVALS, type_order=("cylinder", "cone"))
        for k in range(len(self.faces) - 1, -1, -1):
            reg, _kind, fit = self.faces[k]
            to = shared_rows(self.ctx, self.faces, k, tau) if self.undetermined(
                reg, fit, tau) else np.full(len(reg), -1)  # fmt: skip
            rest, own, ok = reg[to < 0], None, False
            if len(rest) == len(reg):
                continue
            if len(np.unique(self.facet[rest])) >= MIN_FACETS:
                own, ok = _simplest(self.ctx, rest, dataclasses.replace(p, tau_mm=QUIET * tau))
                if not ok:
                    continue
            for q in np.unique(to[to >= 0]):
                other, kind, f = self.faces[q]
                self.faces[q] = (np.sort(np.r_[other, reg[to == q]]), kind, f)
            if ok:
                rest, own = _grow(self.ctx, rest, self.mask, self.assigned, own, tau, p)
                self.assigned[rest] = True
                self.faces[k] = (rest, own.kind, own)
            else:
                self.assigned[rest] = False
                del self.faces[k]

    def divide_facets(self, tau: float) -> None:
        """Planar facets in parts on the curved faces beside them (``borrowed``)."""
        to = between(self.ctx, self.facet, self.faces, self.mask & ~self.assigned, tau)
        for q in np.unique(to[to >= 0]):
            t = np.flatnonzero(to == q)
            reg, kind, fit = self.faces[q]
            self.faces[q] = (np.sort(np.r_[reg, t]), kind, fit)
            self.assigned[t], self.ctx.flat[t] = True, False

    def cut_ears(self, tau: float) -> None:
        """Triangles beyond the smooth ends of the curved faces (``borrowed``)."""
        owner = np.where(self.mask, -1, -2)
        for k, (reg, _kind, _fit) in enumerate(self.faces):
            owner[reg] = k
        new = ears(self.ctx, self.table, self.faces, owner, tau)
        for k in np.unique(np.r_[owner[new != owner], new[new != owner]]).tolist():
            if k >= 0:
                self.faces[k] = (np.flatnonzero(new == k), *self.faces[k][1:])
        self.assigned[new == -1] = False

    def open_rows(self, quiet: float) -> list[int]:
        """The faces of one row with a residual above ``quiet`` that smooth facets on no face
        go on from."""
        a, b = self.table.tri.T
        free = self.mask & ~self.assigned
        e = self.table.alpha < math.radians(CREASE_DEG)
        beside = np.zeros(self.ctx.m, bool)
        beside[a[e & free[b]]] = beside[b[e & free[a]]] = True
        loose = ((k, r, kind) for k, (r, kind, f) in enumerate(self.faces) if f.max_resid > quiet)
        return [k for k, reg, kind in loose if beside[reg].any() and self.one_row(reg, kind)]

    def planes_between_faces(self, quiet: float) -> None:
        """``planes``, and the rows that are faces only between others (module notes): those left
        open are given back until none is, and the planes found again without them."""
        n = len(self.faces)
        self.planes()
        while gone := self.open_rows(quiet):
            for k in {*gone, *range(n, len(self.faces))}:
                self.assigned[self.faces[k][0]] = False
            self.faces = [f for k, f in enumerate(self.faces[:n]) if k not in gone]
            n = len(self.faces)
            self.planes()

    def strips(self) -> np.ndarray:
        """The planar facets left whose rim is mostly against curved faces or creases
        (``PLANE_RIM``): planar faces, or the strips of a curved one."""
        tri = self.table.tri
        left = self.mask & ~self.assigned & ~self.swept
        steep = self.table.alpha >= math.radians(CREASE_DEG)
        rim, held = np.zeros(len(self.facet_size)), np.zeros(len(self.facet_size))
        for a, b in ((tri[:, 0], tri[:, 1]), (tri[:, 1], tri[:, 0])):
            e = left[a] & (self.facet[a] != self.facet[b])
            np.add.at(rim, self.facet[a[e]], self.length[e])
            e &= steep | self.assigned[b]
            np.add.at(held, self.facet[a[e]], self.length[e])
        return np.flatnonzero((held >= PLANE_RIM * rim) & (rim > 0))

    def sure_planes(self) -> np.ndarray:
        """The flats left of as many vertices as a well supported face."""
        ctx = self.ctx
        t = np.flatnonzero(ctx.flat & self.mask & ~self.assigned)
        pairs = np.unique(np.column_stack([np.repeat(self.facet[t], 3), ctx.T[t].ravel()]), axis=0)
        ids, n = np.unique(pairs[:, 0], return_counts=True)
        return ids[n >= DOF["plane"] + EXCESS[0]]

    def series(self, among: np.ndarray) -> np.ndarray:
        """Per planar facet: a label of the facets of like size it turns into without a crease,
        one after another, of those of the triangles ``among``."""
        n = len(self.facet_size)
        a, b = self.table.tri.T
        area = np.bincount(self.facet[self.mask], weights=self.ctx.area[self.mask], minlength=n)
        i, j = self.facet[a], self.facet[b]
        e = among[a] & among[b] & (i != j) & (self.table.alpha < math.radians(CREASE_DEG))
        i, j = i[e], j[e]
        like = np.maximum(area[i], area[j]) <= LIKE * np.minimum(area[i], area[j])
        g = sp.coo_matrix((np.ones(int(like.sum())), (i[like], j[like])), shape=(n, n))
        return connected_components(g, directed=False)[1]

    def missed(self, tau: float, deadline) -> None:
        """Curved faces that no seed fell on: their strips are a series of planar facets between
        creases or other faces. A seed in the middle of each, one at its start."""
        ids = self.strips()
        label = self.series(np.isin(self.facet, ids))[ids]
        e = self.table.alpha < math.radians(CREASE_DEG)
        (i, j), w = self.table.tri[e].T, self.table.alpha[e] + 1e-9  # (0: no entry)
        self.turn = sp.csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])),
                                  shape=(self.ctx.m, self.ctx.m))  # fmt: skip
        for k in np.flatnonzero(np.bincount(label) >= MIN_FACETS):
            row = ids[label == k]
            for f in (row[len(row) // 2], row[0]):
                seed = int(np.flatnonzero(self.facet == f)[0])
                if self.assigned[seed] or workclock.now() >= deadline:
                    continue
                got = self.curved(seed, SEED_SIZES[1], EXCESS[1], tau, smooth=True)
                if got is not None:
                    self.take(*got)

    def planes(self) -> None:
        """The planar facets left that are faces of the part (module notes)."""
        ctx = self.ctx
        label = self.series(self.mask & ~self.assigned)
        of = np.bincount(label)[label]
        order = np.argsort(self.facet, kind="stable")
        bounds = np.searchsorted(self.facet[order], np.arange(len(self.facet_size) + 1))
        band = QUIET * F.EXACT_FRACTION * self.params.tau_mm
        sure, strips = self.sure_planes(), self.strips()
        for k in np.union1d(strips, sure):
            reg = np.sort(order[bounds[k] : bounds[k + 1]])
            if (of[k] >= CHAIN and k not in sure) or len(np.unique(ctx.T[reg])) <= DOF["plane"]:
                continue
            _, P, FN, TC, VN = ctx.region_data(reg)
            f = F.fit_type("plane", P, FN, TC, VN, ctx.weights(reg))
            if f is not None and f.max_resid <= band and (
                    k in strips or self.ends(reg, f, LEVELS[0] * self.params.tau_mm)):  # fmt: skip
                self.take(reg, f)


def exact_faces(ctx, table, tris: np.ndarray, params, deadline):
    """``(faces, left, band)``: the exact analytic faces found in ``tris`` as ``(triangles,
    kind, fit)``, the triangles on none of them, and per triangle of the mesh the distance
    within which its vertices lie on its face (``inf``: on none; the module notes)."""
    if ctx.facet_cap is None:  # no chord error to judge the facets by
        return [], tris, np.full(ctx.m, np.inf)
    s = _Search(ctx, table, tris, params)
    rng = np.random.default_rng(0)
    fine, coarse = (level * params.tau_mm for level in LEVELS)
    exact = precision(ctx.V, ctx.T, s.facet, s.facet_size) <= fine
    whole = s.mask
    if exact:  # (in the noise of others five vertices are on a plane by chance)
        ctx.find_flats(tris, QUIET * fine)
    s.mask = whole & ~ctx.flat
    if exact and ctx.m > LARGE_MESH:
        s.smooth_patches(fine, deadline)
    if exact:
        for excess, size in zip(EXCESS, SEED_SIZES, strict=True):
            s.curved_faces(fine, excess, size, rng, deadline)
    else:  # nodes written with few digits
        s.curved_faces(coarse, ROUNDED_EXCESS, SEED_SIZES[0], rng, deadline)
    s.give_back_borrowed(fine if exact else coarse)
    s.give_back_slices(fine if exact else coarse)
    if exact:
        s.missed(fine, deadline)
    s.mask = whole
    if exact:
        s.divide_facets(fine)
    s.planes_between_faces(QUIET * (fine if exact else coarse))
    s.cut_ears(fine if exact else coarse)
    faces = flattened(ctx, s.faces, QUIET * (fine if exact else coarse))
    if len(faces) > 1:
        faces = merge_regions(ctx, faces, dataclasses.replace(
            params, tau_mm=QUIET * F.EXACT_FRACTION * params.tau_mm), deadline)  # fmt: skip
    faces = whole_planes(ctx, faces, s.mask & ~s.assigned, QUIET * fine) if exact else faces
    band = np.full(ctx.m, np.inf)
    for reg, _kind, fit in faces:
        band[reg] = (coarse if not exact else
                     fine if fit.max_resid <= QUIET * fine else LOOSE * params.tau_mm)  # fmt: skip
    return faces, np.flatnonzero(s.mask & np.isinf(band)), band


__all__ = ["LARGE_MESH", "exact_faces"]

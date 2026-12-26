"""How far the original surface may lie from the facets of a mesh (report 38): an estimate.

A mesh holds points of the original surface (its vertices) and nothing of what lies between
them: a chamfer and a fillet of one strip of facets are the same mesh, so no bound follows from
the mesh alone. What can be computed is the surface that the mesh itself suggests:

- a region whose vertices lie on one analytic surface, more of them than it has parameters
  (``evident``), is taken for that surface: its distance from the facets is the chord error. Not
  so the strips of a round face, whose vertices lie on two lines or circles (``strips``). A
  cylinder over such strips that turn by 15 degrees and more is as well a bar of as many sides:
  the chord error is the cylinder's, but nothing vouches for it (``meshctx.strip_rows``);
- elsewhere the surface is the least curved one that explains the angles between the facets
  (``_bulges``): across every edge that is no crease it has one tangent plane.

The result is an estimate, exact for quadratic surfaces away from creases, and conditional on
two readings of the mesh: a confirmed crease is a crease of the part, and the part has no
detail smaller than its facets. It may be too small beside creases and at the rims of faces,
where one side of an edge says nothing about the other. It can therefore show that a mesh is
too coarse for a target, never that it is fine enough: Mode 1 uses it only to withhold a
success (``pipeline.mode1``), and calls no accuracy derived from it certified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from . import fits as F
from .edges import SHARP
from .meshctx import ROW_CREASE, strip_rows
from .meshgraph import EdgeTable, members
from .strips import CORNER_DEG, TURNED, find_strips

#: Parameters of each analytic surface: a region's vertices beyond them test it.
PARAMS = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7}
EXCESS_EXACT = 2  # vertices beyond the parameters that vouch for a surface that holds exactly
EXCESS = 6  # and for one that holds within the fit tolerance
#: Weight of the least bulge against the angles. Bulges that alternate from edge to edge hardly
#: change an angle, so noise in the vertices would raise them without limit; at this weight a
#: bulge the angles do determine loses less than 1 %.
DAMPING = 0.03
CREASE_DEG = 60.0 - 1e-3  # from 60 degrees (a hexagon's edge) it is a crease (``creases``)
MIN_SLOPE = 0.2  # a surface closer than this to standing on the facet has no height over it


@dataclass(frozen=True, slots=True)
class MeshLimit:
    """The estimated chord error of a mesh, per facet (its largest over the facet's centroid and
    the middles of its edges, mm), and the facets whose vertices vouch for the surface that it was
    taken from."""

    facet_mm: np.ndarray  # (m,)
    evident: np.ndarray  # (m,) bool
    area: np.ndarray  # (m,)
    chamfers: int = 0  # narrow strips that were taken for faces of their own (``strips``)
    #: rows of such strips: their regions, how far a round face with the same mesh would be from
    #: them (mm), and where they are
    rounds: tuple[tuple[tuple[int, ...], float, tuple[float, float, float]], ...] = ()

    def summary(self, target_mm: float, tiers: dict[str, float],
                select: np.ndarray | None = None) -> dict[str, Any]:  # fmt: skip
        """Largest value and the shares of the area above ``target_mm``, over all facets or the
        selected ones (shares of the whole area); over all of them also the rows that a round
        face may have been (``rounds``)."""
        e = self.facet_mm if select is None else self.facet_mm[select]
        a = self.area if select is None else self.area[select]
        total = float(self.area.sum())
        big = float(e.max()) if len(e) else 0.0
        rows = {"strips_that_may_be_round": [
            {"regions": list(r), "max_mm": mm, "at": list(at)} for r, mm, at in self.rounds
        ]} if select is None else {}  # fmt: skip
        return rows | {
            "facets": int(len(e)),
            "area_share": float(a.sum()) / total,
            "max_mm": big,
            "area_share_above_target": float(a[e > target_mm].sum()) / total,
            "tiers_exceeded": sorted(k for k, mm in tiers.items() if big > mm),
        }


def evident(kind: str, g: dict, P: np.ndarray, tol_mm: float) -> bool:
    """Whether the vertices ``P`` of a region vouch for its analytic surface: enough of them
    beyond its parameters, and closer to it the fewer they are (three points lie on a plane,
    four on a sphere: that says nothing about the part)."""
    if kind == "bspline":  # a turned or extruded one was only taken with vertices to spare
        return "surface" in g and g["surface"].swept
    beyond = len(P) - PARAMS.get(kind, len(P))
    if beyond < EXCESS_EXACT:
        return False
    d = float(np.abs(F.residuals(kind, g, P)).max())
    return d <= F.EXACT_FRACTION * tol_mm or (beyond >= EXCESS and d <= tol_mm)


def _closed_faces(table: EdgeTable, edge_label: np.ndarray, labels: np.ndarray, vouched: set[int],
                  fits: dict[int, tuple[str, dict]], tol_mm: float) -> set[int]:  # fmt: skip
    """The faces of a valid solid of fitted surfaces only that are exact but have too few
    vertices to vouch for themselves, a chamfer's four: that such a surface meets its
    neighbours' where the mesh has its boundary vouches for it. Not for a row of them that turns
    without a confirmed crease and has as many vertices as vouch for one cylinder: 16 flat
    strips around an axis are a coarse cylinder as well as a bar of 16 sides (``strips`` finds
    such rows whatever their number of vertices, where the strips have a like width)."""
    V, T, tris_of = table.vertices, table.triangles, members(labels, fits)
    exact = [r for r, (kind, g) in fits.items() if r not in vouched and kind in PARAMS and float(
        np.abs(F.residuals(kind, g, V[np.unique(T[tris_of[r]])])).max()
        ) <= F.EXACT_FRACTION * tol_mm]  # fmt: skip
    if not exact:
        return set()
    at = np.full(int(labels.max()) + 1, -1)
    at[exact] = np.arange(len(exact))
    a, b = at[labels[table.tri]].T
    turn = ((a >= 0) & (b >= 0) & (edge_label != SHARP)
            & (table.alpha < np.radians(CORNER_DEG)))  # fmt: skip
    joined = sp.coo_matrix((np.ones(int(turn.sum())), (a[turn], b[turn])),
                           shape=(len(exact), len(exact)))  # fmt: skip
    _n, row = connected_components(joined, directed=False)
    out = set()
    for k in range(int(row.max()) + 1):
        regions = [exact[i] for i in np.flatnonzero(row == k)]
        n = len(np.unique(T[np.isin(labels, regions)]))
        if len(regions) == 1 or n < PARAMS["cylinder"] + EXCESS:
            out.update(regions)
    return out


def mesh_limit(table: EdgeTable, edge_label: np.ndarray, labels: np.ndarray,
               fits: dict[int, tuple[str, dict]], tol_mm: float,
               closed: bool = False) -> MeshLimit:  # fmt: skip
    """The estimated chord error of the mesh of ``table`` with its regions (``labels``), their
    surfaces (``fits``) and the classified edges; ``closed``: they form a valid solid
    (``_closed_faces``). The strips of a round face vouch for nothing in either way."""
    V, T = table.vertices, table.triangles
    m, tris_of = len(T), members(labels, fits)
    strips = find_strips(table, edge_label, labels, fits, tol_mm)
    vouched = {r for r, (kind, g) in fits.items()
               if evident(kind, g, V[np.unique(T[tris_of[r]])], tol_mm)}  # fmt: skip
    if closed:
        vouched |= _closed_faces(table, edge_label, labels, vouched, fits, tol_mm)
    vouched -= strips.doubtful
    known, unsure = np.zeros(m, bool), np.zeros(m, bool)
    coarse = table.tri_area * (strip_rows(table)[0] > ROW_CREASE)
    height = np.zeros((m, 3))  # of the evident surface over the edge opposite each vertex
    centre = np.zeros(m)
    for r in sorted(vouched):
        kind, g = fits[r]
        t = tris_of[r]
        known[t] = True
        unsure[t] = kind in TURNED and coarse[t].sum() > 0.5 * table.tri_area[t].sum()
        X = V[T[t]]
        for k in range(3):
            height[t, k] = _height(kind, g, 0.5 * (X[:, k - 2] + X[:, k - 1]),
                                   table.tri_normal[t])  # fmt: skip
        centre[t] = np.abs(F.residuals(kind, g, X.mean(axis=1)))
    opposite = _opposite(table)
    if not known.all():
        smooth = _smooth(table, edge_label, labels, known, sorted(strips.doubtful))
        height, centre = _bulges(table, opposite, smooth, known, height, centre)
    edge = np.zeros(table.n_edges)  # both facets of an edge end on the same curve
    for s in (0, 1):
        t = table.tri[:, s]
        np.maximum(edge, np.abs(height[t, opposite[:, s]]), out=edge)
    out = centre.copy()
    for s in (0, 1):
        np.maximum.at(out, table.tri[:, s], edge)
    rounds = []
    for row, mm in strips.rounds:
        t = np.isin(labels, sorted(row))
        at = table.tri_area[t] @ V[T[t]].mean(axis=1) / table.tri_area[t].sum()
        rounds.append((tuple(sorted(row)), mm, tuple(at.tolist())))
    return MeshLimit(out, known & ~unsure, table.tri_area, strips.chamfers, tuple(rounds))


def _height(kind: str, g: dict, P: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Signed distance of the surface from ``P``, positive on the side of the normals ``N``."""
    eps = 1e-4
    r = F.residuals(kind, g, P)
    slope = (F.residuals(kind, g, P + eps * N) - F.residuals(kind, g, P - eps * N)) / (2 * eps)
    return np.where(np.abs(slope) < MIN_SLOPE, np.abs(r), -np.sign(slope) * r)


def _opposite(table: EdgeTable) -> np.ndarray:
    """Per edge and side, the corner (0, 1, 2) of that triangle that is not on the edge."""
    out = np.empty((table.n_edges, 2), int)
    for s in (0, 1):
        T = table.triangles[table.tri[:, s]]
        on = (T == table.edges[:, :1]) | (T == table.edges[:, 1:])
        out[:, s] = np.argmin(on, axis=1)
    return out


def _smooth(table: EdgeTable, edge_label: np.ndarray, labels: np.ndarray, known: np.ndarray,
            chords: list[int]) -> np.ndarray:  # fmt: skip
    """The edges across which the surface keeps its tangent plane: no confirmed crease, or one
    inside a region (which the segmentation gave to one surface) or between two of the ``chords``
    of round faces (``strips``), below ``CREASE_DEG``."""
    a, b = table.tri[:, 0], table.tri[:, 1]
    same = labels[a] == labels[b]
    if chords:
        same |= np.isin(labels[a], chords) & np.isin(labels[b], chords)
    open_ = ~(known[a] & known[b])
    return open_ & (table.alpha < np.radians(CREASE_DEG)) & (same | (edge_label != SHARP))


def _bulges(table: EdgeTable, opposite: np.ndarray, smooth: np.ndarray, known: np.ndarray,
            height: np.ndarray, centre: np.ndarray):  # fmt: skip
    """Heights of the surface over the middles of the edges and the centroids of the facets
    without an evident surface.

    On a facet the surface rises ``h = 4 sum_{i<j} l_i l_j h_ij`` (``l``: barycentric
    coordinates, ``h_ij``: its height over the middle of edge ``ij``), exact for any quadratic
    surface through the three corners. At the middle of edge ``ij`` its slope across the edge,
    away from the facet's inside, is ``2 (h_ij - h_jk - h_ki) / H`` with ``H`` the facet's
    height over the edge. Facets that meet at an angle ``t`` under one tangent plane need
    ``sum over both sides of (h_jk + h_ki - h_ij) 2 / H = 2 tan(t / 2)`` (convex; negative for
    concave edges). One unknown per edge, two (one per side) at a crease, where the surface
    ends on both sides. The system is solved for the least heights (``DAMPING``); a surface that
    turns by ``t`` at an edge and does not turn back rises at most ``H tan(t) / 2`` above the
    facet (``cap``), which limits what the system gives to wide facets beside narrow ones."""
    E = table.n_edges
    H = 2.0 * table.tri_area[table.tri] / np.maximum(table.length, 1e-300)[:, None]
    H = np.maximum(H, 1e-300)
    # unknown per edge and side, one for both across a smooth edge of two open facets
    of = np.arange(2 * E).reshape(E, 2)
    shared = smooth & ~known[table.tri].any(axis=1)
    of[shared, 1] = of[shared, 0]
    slot = np.empty((len(table.triangles), 3), int)
    for s in (0, 1):
        slot[table.tri[:, s], opposite[:, s]] = of[:, s]
    used = np.unique(slot[~known])
    at = np.full(2 * E, -1)
    at[used] = np.arange(len(used))
    es = np.flatnonzero(smooth)
    row = np.arange(len(es))
    w = H[es].min(axis=1)  # equations in millimetres
    rhs = 2.0 * table.sign[es] * np.tan(0.5 * table.alpha[es])
    rows, cols, vals = [], [], []
    for s in (0, 1):
        t, k = table.tri[es, s], opposite[es, s]
        for step, c in ((0, -2.0), (1, 2.0), (2, 2.0)):
            j = (k + step) % 3
            v = c / H[es, s]
            has = known[t]
            rhs -= np.where(has, v * height[t, j], 0.0)
            rows.append(row[~has])
            cols.append(at[slot[t, j]][~has])
            vals.append((v * w)[~has])
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(len(es), len(used)))  # fmt: skip
    # ``M`` is 8 times the weight per unknown of the slopes' own scale: the damping follows it
    normal = M.T @ M + (8.0 * DAMPING) ** 2 * sp.identity(len(used), format="csr")
    x, _ = spla.cg(normal, M.T @ (w * rhs), rtol=1e-8, maxiter=2000)
    turn = np.where(smooth, np.tan(np.minimum(table.alpha, np.radians(CREASE_DEG))), 0.0)
    cap = np.zeros(len(table.triangles))
    for s in (0, 1):
        np.maximum.at(cap, table.tri[:, s], 0.5 * turn * H[:, s])
    rim = np.zeros(E)  # an edge is as high as either of its open facets allows
    for s in (0, 1):
        t = table.tri[:, s]
        np.maximum(rim, np.where(known[t], 0.0, cap[t]), out=rim)
    limit = np.empty_like(height)
    for s in (0, 1):
        limit[table.tri[:, s], opposite[:, s]] = rim
    free = ~known
    height, centre = height.copy(), centre.copy()
    h = x[at[slot[free]]]
    centre[free] = np.minimum(np.abs(h.sum(axis=1)) * 4.0 / 9.0, cap[free])
    height[free] = np.clip(h, -limit[free], limit[free])
    return height, centre


__all__ = ["MeshLimit", "evident", "mesh_limit"]

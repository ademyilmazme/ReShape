"""Confirmation of the classifier's sharp edges by the shape around them (1.3).

The tessellation-aware classifier (``edges.classify_ta``) judges a crease by its dihedral angle
and the pattern of its neighbours. A coarse or anisotropic tessellation of a freeform surface
has facet angles well above the classifier's smooth-patch bound (the NASA EEE combustor at
0.35 rad angular deflection: dihedrals up to 37 degrees inside its B-spline faces, while a
quarter of its true face boundaries are below 24 degrees): no angle separates the two.

What does separate them is the shape on both sides. Across a false crease the vertices around
the edge (its 2-ring) lie on one smooth surface, which a quadric approximates locally; across
a real crease they lie on two surfaces meeting at an angle. A sharp edge below
``CONFIRM_MAX_DEG`` is interior when the surface turns on both sides of it as well
(``_spread``: a crease concentrates the turn on one line, a tessellated smooth surface spreads
it over every facet) and one implicit quadric, unique and regular along the edge (a pair of
planes is a quadric too, with a vanishing gradient on its crease), fits its 2-ring within the
fit tolerance (largest first-order geometric distance). On the combustor's medium mesh this
removes 30 % of the false creases and 1.2 % of the true boundaries below 60 degrees (11 of 940,
checked against the CAD faces), on its coarse mesh 10 % (its 2-rings span too much of a
freeform surface for a quadric). ``SPREAD`` trades the two: at 0.05 the medium mesh loses 64 %
of its false creases, but on a noisy mesh the noise turns the flat side of a 45 degree chamfer
enough to pass, and the benchmark shaft's chamfers merge (0.2 keeps them).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .edges import INTERIOR, SHARP
from .meshgraph import EdgeTable

CONFIRM_MAX_DEG = 60.0  # sharper creases are kept without a test
MIN_POINTS = 15  # an implicit quadric has 10 coefficients: few more points prove little
UNIQUE = 1e-6  # the fit is one quadric only when the next singular value exceeds this share
REGULAR = 0.3  # the gradient on the edge at least this share of its median over the points
SPREAD = 0.2  # the turn next to the edge, on both sides, at least this share of its own


def _quadric_distance(Q: np.ndarray, ends: np.ndarray) -> float:
    """Largest first-order distance of the points ``Q`` (centred) from their algebraic
    least-squares quadric (``inf`` when it is not unique, or singular on the edge at
    ``ends``)."""
    s = float(np.abs(Q).max()) + 1e-12
    q = Q / s
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    D = np.c_[x * x, y * y, z * z, x * y, x * z, y * z, x, y, z, np.ones_like(x)]
    _, sv, vt = np.linalg.svd(D, full_matrices=False)
    if sv[-2] <= UNIQUE * sv[0]:
        return float("inf")  # more than one quadric through the points: no evidence
    p = vt[-1]
    g = np.c_[2 * p[0] * x + p[3] * y + p[4] * z + p[6],
              2 * p[1] * y + p[3] * x + p[5] * z + p[7],
              2 * p[2] * z + p[4] * x + p[5] * y + p[8]]  # fmt: skip
    gn = np.linalg.norm(g, axis=1)
    if gn[ends].min() < REGULAR * max(float(np.median(gn)), 1e-12):
        return float("inf")
    return float((np.abs(D @ p) / np.maximum(gn, 1e-12)).max() * s)


def _spread(table: EdgeTable, cand: np.ndarray) -> np.ndarray:
    """Per edge of ``cand``: does the surface turn on both sides of it as well? The larger
    dihedral of the other two edges of each of its triangles, on both sides at least
    ``SPREAD`` of its own. A tessellated smooth surface turns over every facet; a crease
    concentrates the turn on one line (a chamfer against a flat face: no turn on that side)."""
    m = len(table.triangles)
    t = table.tri.ravel()
    e = np.repeat(np.arange(table.n_edges), 2)
    keep = t >= 0
    t, e = t[keep], e[keep]
    order = np.argsort(t, kind="stable")
    counts = np.bincount(t, minlength=m)
    if (counts != 3).any():  # not a closed 2-manifold: no evidence
        return np.zeros(len(cand), bool)
    tri_edges = e[order].reshape(m, 3)
    a = table.alpha
    ok = np.ones(len(cand), bool)
    for side in (0, 1):
        te = tri_edges[table.tri[cand, side]]  # (k, 3) edges of that triangle
        other = np.where(te == cand[:, None], -np.inf, a[te])
        ok &= other.max(axis=1) >= SPREAD * a[cand]
    return ok


def confirm_creases(table: EdgeTable, labels: np.ndarray, tol_mm: float) -> np.ndarray:
    """``labels`` with the sharp edges below ``CONFIRM_MAX_DEG`` that one smooth surface holds
    within ``tol_mm`` (module notes) made interior."""
    out = np.asarray(labels).copy()
    cand = np.flatnonzero((out == SHARP) & (table.alpha < np.radians(CONFIRM_MAX_DEG)))
    cand = cand[_spread(table, cand)]
    if not len(cand):
        return out
    V, E = table.vertices, table.edges
    n = len(V)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])),
                      shape=(n, n)).tocsr()  # fmt: skip
    A.data[:] = 1.0
    A2 = (A @ A + A).tocsr()
    ip, ix = A2.indptr, A2.indices
    for e in cand:
        i, j = int(E[e, 0]), int(E[e, 1])
        ring = np.unique(np.r_[ix[ip[i] : ip[i + 1]], ix[ip[j] : ip[j + 1]], i, j])
        if len(ring) < MIN_POINTS:
            continue
        Q = V[ring] - 0.5 * (V[i] + V[j])
        if _quadric_distance(Q, np.searchsorted(ring, [i, j])) <= tol_mm:
            out[e] = INTERIOR
    return out


__all__ = ["CONFIRM_MAX_DEG", "confirm_creases"]

"""Independent, data-side evidence for the boundaries of a segmentation (report 36, priority 1).

A boundary between two regions is a CAD boundary only if the sampled geometry itself changes
across it: a crease (slope jump, G0), a tangent transition (curvature jump, G1). A boundary
that one smooth surface explains is an artefact of the segmentation (analytic tiles over a
blade) and may be merged away. The evidence comes from the mesh vertices only, never from the
surfaces fitted on either side (report 36, 1.1: fitted constant-curvature models manufacture
curvature jumps on a smooth surface).

Along each boundary chain, **stations** are spaced at the mesh's own scale. At a station with
frame ``t`` (along the chain), ``n`` (normal), ``m = n x t`` (across, towards the second
region), the vertices of a strip ``|v| <= half station spacing``, ``|u| <= U`` of the two
regions give heights ``z`` over the tangent plane, and two models with the **same number of
parameters** are fitted by least squares on the actual sample positions (area-weighted):

- smooth continuation: ``1, u, v, u^2, uv, v^2, u^3`` and ``u^4 .. u^7``;
- a break at the boundary: the same seven and ``p, p^2 / 2, p^3, p^4`` with
  ``p = (u - u0)_+`` (``a``: slope jump, ``b``: curvature jump; report 36, 1.2: the
  generalised J2 with the crease term that J2 cannot see, and higher one-sided terms because a
  circular fillet is not a parabola in the tangent chart), ``u0`` scanned over ``±`` half
  the local spacing across. Coordinates are scaled to the strip.

Equal parameter counts make the comparison free of penalty calibration: a genuine transition
is explained far better by the jump terms; a smooth surface (whatever its curvature variation)
at least as well by the higher-order smooth terms. The station score is
``ln((RSS_smooth + floor) / (RSS_jump + floor))`` with ``floor`` the quantisation of the
coordinates: where both models fit to the quantisation, the station carries no evidence
(score ~ 0). A chain's verdict uses the median station score: ``supported`` (G0 or G1 by the
size of the slope jump), ``not_supported`` (smooth continuation explains it at least as well),
or ``unresolved`` (too few stations or samples, or no evidence either way). Steep folds and
the production classifier's confirmed creases are creases without the test.

On a coarse CAD tessellation (planar faces without interior vertices, a few rows across a
cylinder) most stations lack samples and chains stay ``unresolved``: there the network
selection decides by exact union fits and description length (report 36, 3.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SUPPORT_RATIO = 4.0  # median RSS ratio that supports a boundary (ln 4 per station)
SMOOTH_RATIO = 1.25  # ... at most this: smooth continuation explains it as well
MIN_SAMPLES = 16  # per station (11 parameters)
MIN_SIDE_U = 3  # distinct sample abscissae on each side
STRIP_SPACINGS = 4.0  # U = this many local mesh spacings across
STATION_SPACINGS = 2.0  # stations every this many local spacings along the chain
MAX_STATIONS = 40  # per chain (evenly chosen): a deterministic work bound
SLOPE_DEG = 2.0  # a slope jump above this angle makes a supported boundary a crease (G0)
STEEP_DEG = 30.0  # a chain folding by more is a crease (the classifier's domain)
U0_SPACINGS = 1.5  # the boundary position is scanned this many spacings either side ...
U0_STEPS = 3  # ... in this many steps each side


@dataclass(frozen=True, slots=True)
class ChainEvidence:
    pair: tuple[int, int]  # the two regions (sorted)
    n_edges: int
    length_mm: float
    n_stations: int  # stations with enough samples
    median_score: float | None  # median ln RSS ratio (smooth / jump)
    slope_jump_deg: float | None  # median |a| as an angle
    curvature_jump: float | None  # median |b| (1/mm)
    verdict: str  # supported_g0, supported_g1, not_supported, unresolved
    scores: tuple[float, ...] = field(default=(), repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {"pair": list(self.pair), "n_edges": self.n_edges, "length_mm": self.length_mm,
                "n_stations": self.n_stations, "median_score": self.median_score,
                "slope_jump_deg": self.slope_jump_deg, "curvature_jump": self.curvature_jump,
                "verdict": self.verdict}  # fmt: skip


def boundary_chains(T: np.ndarray, labels: np.ndarray, tri_pairs: np.ndarray,
                    edges: np.ndarray) -> dict[tuple[int, int], list[np.ndarray]]:  # fmt: skip
    """Mesh edges between regions, grouped by region pair and split into connected chains
    (``tri_pairs``: the two triangles of each edge; ``edges``: its two vertices)."""
    la, lb = labels[tri_pairs[:, 0]], labels[tri_pairs[:, 1]]
    cut = np.flatnonzero(la != lb)
    out: dict[tuple[int, int], list[np.ndarray]] = {}
    by_pair: dict[tuple[int, int], list[int]] = {}
    for e in cut:
        a, b = int(la[e]), int(lb[e])
        by_pair.setdefault((min(a, b), max(a, b)), []).append(int(e))
    for pair, es in by_pair.items():
        es_arr = np.array(es)
        # connected components of the edges through shared vertices (a graph on the vertices)
        vs, inv = np.unique(edges[es_arr], return_inverse=True)
        inv = inv.reshape(-1, 2)
        g = sp.coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(vs), len(vs)))
        _, comp_v = connected_components(g, directed=False)
        comp_e = comp_v[inv[:, 0]]
        out[pair] = [es_arr[comp_e == k] for k in np.unique(comp_e)]
    return out


def _stations(V: np.ndarray, chain_edges: np.ndarray, edges: np.ndarray, spacing: float):
    """Station points and unit tangents along a chain (edge midpoints every ``spacing``)."""
    seg = edges[chain_edges]
    a, b = V[seg[:, 0]], V[seg[:, 1]]
    mid, d = 0.5 * (a + b), b - a
    ln = np.linalg.norm(d, axis=1)
    total = float(ln.sum())
    n = int(min(MAX_STATIONS, max(1, round(total / max(spacing, 1e-12)))))
    # evenly spaced over the chain's edges, ordered by a principal axis (chains are near-linear
    # at the station scale; a closed loop is still sampled evenly)
    order = np.argsort(mid @ (np.linalg.svd(mid - mid.mean(0), full_matrices=False)[2][0]))
    pick = order[np.linspace(0, len(order) - 1, n).round().astype(int)]
    t = d[pick] / np.maximum(ln[pick], 1e-300)[:, None]
    return mid[pick], t, total


def _design(u, v, jump: bool, u0: float = 0.0) -> np.ndarray:
    """Columns in strip-scaled coordinates (``u, v`` in [-1, 1]): a shared local surface
    (``1, u, v, u^2, uv, v^2, u^3``) and four more terms, the same number for both models: a
    one-sided polynomial from the boundary (a break in value of the slope, curvature and
    higher derivatives: a circular fillet is not a parabola in the tangent chart) or four
    higher powers of ``u`` (smooth continuation of any curvature variation)."""
    base = [np.ones_like(u), u, v, u * u, u * v, v * v, u**3]
    if jump:
        p = np.maximum(u - u0, 0.0)
        return np.column_stack(base + [p, 0.5 * p * p, p**3, p**4])
    return np.column_stack(base + [u**4, u**5, u**6, u**7])


def _rss(A: np.ndarray, z: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray] | None:
    sw = np.sqrt(w)
    Aw, zw = A * sw[:, None], z * sw
    coef, _res, rank, _sv = np.linalg.lstsq(Aw, zw, rcond=None)
    if rank < A.shape[1]:
        return None
    r = zw - Aw @ coef
    return float(r @ r), coef


def station_evidence(P: np.ndarray, w: np.ndarray, side: np.ndarray, p: np.ndarray,
                     t: np.ndarray, n: np.ndarray, U: float, half_v: float, h: float,
                     floor: float) -> dict[str, float] | None:  # fmt: skip
    """The two fits at one station; ``side`` is +1 for samples of the second region."""
    m = np.cross(n, t)
    X = P - p
    u, v, z = X @ m, X @ t, X @ n
    # orient m towards the second region
    if np.sum(side * u) < 0:
        m, u = -m, -u
    keep = (np.abs(u) <= U) & (np.abs(v) <= half_v)
    u, v, z, ww = u[keep], v[keep], z[keep], w[keep]
    if len(u) < MIN_SAMPLES:
        return None
    if (len(np.unique(np.round(u[u < -0.25 * h] / (0.25 * h)))) < MIN_SIDE_U
            or len(np.unique(np.round(u[u > 0.25 * h] / (0.25 * h)))) < MIN_SIDE_U):  # fmt: skip
        return None
    ww = ww / ww.mean()
    us, vs = u / U, v / half_v  # conditioning: the strip is [-1, 1] x [-1, 1]
    s = _rss(_design(us, vs, False), z, ww)
    if s is None:
        return None
    best, at = None, 0.0
    # the boundary's position: the region boundary may lie a row or two off the geometric one
    # (FE meshes); scanned over U0_SPACINGS spacings either side (report 36, 1.2: estimated, the
    # ratio threshold absorbing the scan's multiple comparison)
    for u0 in np.linspace(-U0_SPACINGS * h, U0_SPACINGS * h, 2 * U0_STEPS + 1):
        j = _rss(_design(us, vs, True, u0 / U), z, ww)
        if j is not None and (best is None or j[0] < best[0]):
            best, at = j, float(u0)
    if best is None:
        return None
    fl = floor * floor * len(u)
    score = float(np.log((s[0] + fl) / (best[0] + fl)))
    a, b = best[1][7] / U, best[1][8] / U**2  # back to physical units (slope, 1/mm)
    rms_s = float(np.sqrt(s[0] / ww.sum()))
    return {"score": score, "a": float(a), "b": float(b), "n": float(len(u)), "u0": at,
            "rms_smooth": rms_s}  # fmt: skip


def chain_evidence(V: np.ndarray, T: np.ndarray, labels: np.ndarray, tri_pairs: np.ndarray,
                   edges: np.ndarray, *, sharp: np.ndarray | None = None,
                   alpha: np.ndarray | None = None, spacing: float | None = None,
                   floor_mm: float | None = None,
                   resolution_mm: float | None = None) -> list[ChainEvidence]:  # fmt: skip
    """Evidence for every boundary chain of ``labels`` (see the module). ``sharp`` marks the
    edges the production classifier confirmed as creases and ``alpha`` their dihedral angles
    (radians): a chain that is mostly such creases, or that folds by more than ``STEEP_DEG``,
    is a crease without the profile test (the height chart of the test is a graph only for
    shallow folds). ``resolution_mm`` (default ten quantisation steps): ``not_supported``
    needs the smooth model to explain the strip within it at the stations; a strip with
    structure neither model explains (a crease off the region boundary, a third surface) is
    no evidence for continuation and stays ``unresolved``."""
    T = np.asarray(T)
    e_len = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
    h_glob = float(np.median(e_len)) if spacing is None else float(spacing)
    floor = (float(np.abs(V).max()) * 2.0**-23 if floor_mm is None else float(floor_mm))
    res_mm = 10.0 * floor if resolution_mm is None else float(resolution_mm)
    # per vertex: area weight, the set of regions around it, a normal
    tri_v = V[T]
    tn = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
    ta = 0.5 * np.linalg.norm(tn, axis=1)
    vw = np.zeros(len(V))
    np.add.at(vw, T.ravel(), np.repeat(ta / 3.0, 3))
    vlab: list[set] = [set() for _ in range(len(V))]
    for k, tri in enumerate(T):
        for x in tri:
            vlab[int(x)].add(int(labels[k]))
    tree = cKDTree(V)
    chains = boundary_chains(T, labels, tri_pairs, edges)
    out: list[ChainEvidence] = []
    for pair, comps in sorted(chains.items()):
        A, B = pair
        for ce in comps:
            seg = edges[ce]
            fold = float(np.degrees(np.median(alpha[ce]))) if alpha is not None else 0.0
            if (sharp is not None and float(np.mean(sharp[ce])) >= 0.5) or fold >= STEEP_DEG:
                out.append(ChainEvidence(pair, len(ce), float(e_len[ce].sum()), 0, None, fold,
                                         None, "supported_g0"))  # fmt: skip
                continue
            # the spacing along the chain (its edges) and across it (edges from a chain vertex
            # to one off the chain): anisotropic meshes differ by an order of magnitude
            h_along = max(float(np.median(e_len[ce])), 0.25 * h_glob)
            on = np.zeros(len(V), bool)
            on[seg.ravel()] = True
            cross = on[edges[:, 0]] ^ on[edges[:, 1]]
            h = float(np.median(e_len[cross])) if cross.any() else h_along
            h = max(h, 0.25 * h_glob)
            pts, tans, length = _stations(V, ce, edges, STATION_SPACINGS * h_along)
            U = STRIP_SPACINGS * h
            half_v = 1.5 * h_along  # at least three rows of vertices along the chain
            # the normal at a station: area-weighted mean of the triangles at its chain edge
            tri_at = tri_pairs[ce]
            nrm_e = tn[tri_at[:, 0]] + tn[tri_at[:, 1]]
            nrm_e /= np.maximum(np.linalg.norm(nrm_e, axis=1, keepdims=True), 1e-300)
            mids = 0.5 * (V[seg[:, 0]] + V[seg[:, 1]])
            near_e = cKDTree(mids)
            res = []
            for p, t in zip(pts, tans, strict=True):
                _, k = near_e.query(p)
                n = nrm_e[int(k)]
                n = n - np.dot(n, t) * t
                if np.linalg.norm(n) < 1e-9:
                    continue
                n /= np.linalg.norm(n)
                idx = tree.query_ball_point(p, float(np.hypot(U, half_v)) * 1.01)
                idx = [i for i in idx if vlab[i] <= {A, B}]
                if len(idx) < MIN_SAMPLES:
                    continue
                Pi = V[idx]
                side = np.array([1.0 if B in vlab[i] and A not in vlab[i] else
                                 (-1.0 if A in vlab[i] and B not in vlab[i] else 0.0)
                                 for i in idx])  # fmt: skip
                r = station_evidence(Pi, vw[idx], side, p, t, n, U, half_v, h, floor)
                if r is not None:
                    res.append(r)
            if not res:
                out.append(ChainEvidence(pair, len(ce), float(length), 0, None, None, None,
                                         "unresolved"))  # fmt: skip
                continue
            sc = np.array([r["score"] for r in res])
            med = float(np.median(sc))
            a = float(np.median([abs(r["a"]) for r in res]))
            b = float(np.median([abs(r["b"]) for r in res]))
            slope = float(np.degrees(np.arctan(a)))
            smooth_ok = float(np.median([r["rms_smooth"] for r in res])) <= res_mm
            if med >= np.log(SUPPORT_RATIO):
                verdict = "supported_g0" if slope >= SLOPE_DEG else "supported_g1"
            elif med <= np.log(SMOOTH_RATIO) and smooth_ok:
                verdict = "not_supported"
            else:
                verdict = "unresolved"
            out.append(ChainEvidence(pair, len(ce), float(length), len(res), med, slope, b,
                                     verdict, tuple(float(x) for x in sc)))  # fmt: skip
    return out


__all__ = ["ChainEvidence", "boundary_chains", "chain_evidence", "station_evidence"]

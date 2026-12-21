"""Global selection of the surface network (report 36, priorities 2 and 3).

The sequential segmentation (``segment``) commits region by region; a surface it split into
tiles, or a leftover beside the face it belongs to, stays split. This stage takes its regions
as **atoms** and selects the network of connected patches with the smallest description
length that explains the mesh within the fit tolerance:

- **candidates**: every atom as it is, and connected unions of atoms refitted as one surface
  by the production fitters (the simplest analytic type, else a B-spline of the whole union),
  accepted exactly as a region's fit is (vertices within ``tau``, facets consistent). A union
  never crosses a boundary that the data supports (``evidence``: a crease, a tangent
  transition, a classifier-confirmed crease) or a wrapped B-spline's split. Unions grow by
  coordinated merges, the merge that shortens the description most first, refitting each;
- **description length** (bits; report 36, section 2): a surface's parameters at the
  resolution ``tau`` over the part (``log2(1 + D / tau)`` each; a B-spline counts its
  effective degrees of freedom), one face per patch, a boundary per atom pair the network
  keeps (one parameter, unless the data shows smooth continuation across it and its surfaces
  do not determine it: then a free curve, coded along its length at the mesh spacing), and an
  unexplained (faceted) region as the mesh itself; residuals within the tolerance cost
  nothing (every accepted fit is within it). An identified analytic face (within
  ``fits.EXACT_FRACTION`` of the tolerance) joins a union only as an identified analytic
  fit, unless the data shows every boundary crossed to be smooth continuation;
- **selection**: a set partition of the atoms over all candidates (``scipy.optimize.milp``),
  so the result is never worse than the greedy merges nor than the input segmentation, which
  is always feasible.

Nothing is accepted that the production acceptance would refuse; the validation of the solid
is unchanged.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import fits as F
from . import workclock
from .evidence import chain_evidence

BSPLINE, FREEFORM = "bspline", "freeform"
PARAMS = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7}
MIN_BSPLINE_PARAMS = 16.0  # a B-spline is stored as at least a bicubic patch (16 poles)
MAX_MERGES = 400  # coordinated merges per mesh (a deterministic bound besides the work clock)
PROTECT = ("supported_g0", "supported_g1")


@dataclass(slots=True)
class Patch:
    atoms: frozenset
    tris: np.ndarray
    kind: str  # analytic kind, BSPLINE, or FREEFORM (no surface: faceted)
    fit: Any  # F.Fit or None
    bits: float = 0.0
    detail: dict = field(default_factory=dict)


def identified(kind: str, fit, tau: float) -> bool:
    """An analytic fit this far inside the tolerance is taken as the surface
    (``fits.EXACT_FRACTION``): on a CAD or FE mesh its vertices lie on it."""
    return fit is not None and kind in PARAMS and fit.max_resid <= F.EXACT_FRACTION * tau


class _Coder:
    """Description lengths of the mesh's patches (bits)."""

    def __init__(self, ctx, tau: float):
        self.ctx, self.tau = ctx, tau
        V, T = ctx.V, ctx.T
        lo, hi = V.min(axis=0), V.max(axis=0)
        self.beta = math.log2(1.0 + float(np.linalg.norm(hi - lo)) / tau)
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        self.h = float(np.median(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)))
        self.unit = self.h * self.h  # correlation area: one sample per mesh cell

    def surface(self, kind: str, fit) -> float:
        if kind in PARAMS:
            return PARAMS[kind] * self.beta
        surf = fit.params["surface"]
        dof = surf.edf if surf.edf > 0 else float(np.prod(surf.poles.shape[:2]))
        # the CAD object is described, not a statistical fit: a heavily smoothed B-spline has
        # about one effective parameter per coordinate, yet it is stored as at least a bicubic
        # patch of 16 poles; a few analytic faces stay cheaper, many tiles do not
        return max(3.0 * dof, MIN_BSPLINE_PARAMS) * self.beta

    def unexplained(self, tris: np.ndarray) -> float:
        a = float(self.ctx.area[tris].sum())
        return 3.0 * self.beta * a / self.unit  # the mesh itself, one vertex per cell

    def patch(self, kind: str, fit, tris: np.ndarray) -> tuple[float, dict]:
        """Residuals within the tolerance cost nothing (report 36, 1.2 item 6: every accepted
        fit is within it; they are not structure)."""
        if fit is None or kind == FREEFORM:
            b = self.unexplained(tris)
            return self.beta + b, {"unexplained": b}
        g = self.surface(kind, fit)
        return self.beta + g, {"surface": g}

    def chain(self, verdict: str, length: float, determined: bool) -> float:
        """A boundary is a free curve, coded along its length, only where the data shows
        smooth continuation across it (``not_supported``) and its two surfaces do not
        determine it; a supported or unresolved boundary, or one between two identified
        analytic surfaces (their intersection or contact), costs one parameter. Uncertainty
        is no evidence of an artificial boundary."""
        if verdict != "not_supported" or determined:
            return self.beta
        return self.beta + (length / self.h) * math.log2(1.0 + self.h / self.tau)


def _fit_union(ctx, table, tris: np.ndarray, sharp: np.ndarray, params, deadline):
    """The production fit of a union: simplest analytic, else a whole-union B-spline (not a
    wrapped one); accepted like a region's fit. ``(kind, Fit)`` or ``None``."""
    from .groupspline import freeform_fit

    _, P, FN, TC, VN = ctx.region_data(tris)
    W = ctx.weights(tris)
    tau = params.tau_mm

    def accepted(f) -> bool:
        return f.max_resid <= tau and (
            not params.facet_check or bool(ctx.facet_ok(f.kind, f.params, tris, tau).all())
        )

    f, ok = F.choose(tuple(params.type_order), lambda k: F.fit_type(k, P, FN, TC, VN, W),
                     accepted, tau)  # fmt: skip
    if ok and f is not None:
        return f.kind, f
    if not params.freeform_fit or workclock.now() > deadline:
        return None
    ing = np.zeros(ctx.m, bool)
    ing[tris] = True
    ce = np.flatnonzero(sharp & ing[table.tri[:, 0]] & ing[table.tri[:, 1]])
    ff = freeform_fit(ctx, table, tris, ce, params)
    if ff is None or ff[1].split_u is not None:
        return None
    return BSPLINE, ff[0]


def select_network(ctx, table, labels: np.ndarray, types: dict, fits: dict, params,
                   sharp: np.ndarray, deadline: float):  # fmt: skip
    """The selected network: ``(labels, types, fits, info)`` in ``segment``'s conventions."""
    t0 = time.perf_counter()
    tau = params.tau_mm
    coder = _Coder(ctx, tau)
    ev = chain_evidence(ctx.V, ctx.T, labels, table.tri, table.edges, sharp=sharp,
                        alpha=table.alpha, resolution_mm=0.1 * tau)  # fmt: skip
    pair_cost: dict[tuple[int, int], float] = {}
    protected: set[tuple[int, int]] = set()
    verdicts: dict[str, int] = {}
    ident = {a for a in types if identified(types[a], fits.get(a), tau)}
    smooth_only: dict[tuple[int, int], bool] = {}
    for e in ev:
        det = e.pair[0] in ident and e.pair[1] in ident
        pair_cost[e.pair] = pair_cost.get(e.pair, 0.0) + coder.chain(e.verdict, e.length_mm, det)
        verdicts[e.verdict] = verdicts.get(e.verdict, 0) + 1
        smooth_only[e.pair] = smooth_only.get(e.pair, True) and e.verdict == "not_supported"
        if e.verdict in PROTECT:
            protected.add(e.pair)
    split = {r for r, f in fits.items() if f is not None and "split" in getattr(f, "params", {})}
    atoms = sorted(types)
    tris_of = {a: np.flatnonzero(labels == a) for a in atoms}
    patches: list[Patch] = []
    by_atoms: dict[frozenset, int] = {}

    def add(atom_set: frozenset, tris: np.ndarray, kind: str, fit) -> int:
        bits, det = coder.patch(kind, fit, tris)
        internal = sum(c for (a, b), c in pair_cost.items() if a in atom_set and b in atom_set)
        patches.append(Patch(atom_set, tris, kind, fit, bits - internal,
                             {**det, "internal_boundaries": internal}))  # fmt: skip
        by_atoms[atom_set] = len(patches) - 1
        return len(patches) - 1

    for a in atoms:
        f = fits.get(a)
        kind = types[a] if f is not None else FREEFORM
        add(frozenset([a]), tris_of[a], kind, f)
    # coordinated merges: clusters of atoms, the merge that shortens the description most first
    cluster = {a: frozenset([a]) for a in atoms}
    nbr: dict[int, set[int]] = {a: set() for a in atoms}
    for (a, b) in pair_cost:
        nbr[a].add(b)
        nbr[b].add(a)

    def mergeable(A: frozenset, B: frozenset) -> bool:
        if A & split or B & split:
            return False
        return not any((min(x, y), max(x, y)) in protected for x in A for y in B
                       if y in nbr[x])  # fmt: skip

    tried: dict[frozenset, int | None] = {}
    n_fits = n_merges = 0
    while n_merges < MAX_MERGES and workclock.now() <= deadline:
        best = None
        for A in set(cluster.values()):
            for x in A:
                for y in nbr[x]:
                    B = cluster[y]
                    if B == A:
                        continue
                    U = A | B
                    if not mergeable(A, B):
                        continue
                    if U not in tried:
                        if workclock.now() > deadline:
                            break
                        tris = np.concatenate([tris_of[a] for a in sorted(U)])
                        res = _fit_union(ctx, table, tris, sharp, params, deadline)
                        n_fits += 1
                        if res is not None and not _keeps_identified(U, res, ident, A, B,
                                                                     smooth_only, nbr, tau):
                            res = None
                        tried[U] = None if res is None else add(U, tris, *res)
                    k = tried[U]
                    if k is None:
                        continue
                    gain = patches[by_atoms[A]].bits + patches[by_atoms[B]].bits - patches[k].bits
                    if gain > 0 and (best is None or gain > best[0]):
                        best = (gain, A, B, U)
        if best is None:
            break
        _, A, B, U = best
        for a in U:
            cluster[a] = U
        n_merges += 1
    sel = _partition(patches, atoms)
    new_labels = np.empty_like(labels)
    new_types: dict[int, str] = {}
    new_fits: dict[int, Any] = {}
    for k, pi in enumerate(sel):
        p = patches[pi]
        new_labels[p.tris] = k
        new_types[k] = p.kind
        new_fits[k] = p.fit
    info = {"evidence": verdicts, "n_atoms": len(atoms), "n_candidates": len(patches),
            "n_union_fits": n_fits, "n_greedy_merges": n_merges, "n_regions": len(sel),
            "bits_before": float(sum(patches[by_atoms[frozenset([a])]].bits for a in atoms)),
            "bits_after": float(sum(patches[i].bits for i in sel)),
            "seconds": time.perf_counter() - t0}  # fmt: skip
    return new_labels, new_types, new_fits, info


def _keeps_identified(U, res, ident, A, B, smooth_only, nbr, tau) -> bool:
    """An identified analytic face is evidence of a genuine face: a union holding one must be
    an identified analytic fit itself (a leftover absorbed into its exact cylinder, two pieces
    of one plane), unless every boundary it crosses is shown smooth by the data."""
    if not (U & ident):
        return True
    kind, fit = res
    if identified(kind, fit, tau):
        return True
    crossed = [(min(x, y), max(x, y)) for x in A for y in nbr[x] if y in B]
    return bool(crossed) and all(smooth_only.get(p, False) for p in crossed)


def _partition(patches: list[Patch], atoms: list[int]) -> list[int]:
    """The candidates covering every atom once with the fewest bits (a set partition, exact
    MILP; the singletons alone are always feasible)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    col = {a: i for i, a in enumerate(atoms)}
    rows, cols = [], []
    for j, p in enumerate(patches):
        for a in p.atoms:
            rows.append(col[a])
            cols.append(j)
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(atoms), len(patches)))
    c = np.array([p.bits for p in patches])
    res = milp(c, constraints=LinearConstraint(A, 1, 1), integrality=np.ones(len(patches)),
               bounds=Bounds(0, 1))  # fmt: skip
    if res.x is None:
        return [j for j, p in enumerate(patches) if len(p.atoms) == 1]
    return [j for j in range(len(patches)) if res.x[j] > 0.5]


__all__ = ["Patch", "select_network"]

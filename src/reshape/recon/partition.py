"""Partition refinement of a segmentation: boundary triangles go to the surface they lie on.

Near a tangent (G1) junction, a fillet stays within the tolerance of the face it rolls on over
a band (``sqrt(2 r tol)`` wide): region growing gives that band to whichever region reaches it
first, usually the plane or cylinder. Its least-squares fit then tilts a little, its union with
its own other half no longer fits within the tolerance, and the fillet keeps only part of its
surface. This is the assignment step of Lloyd / variational shape approximation (Cohen-Steiner,
Alliez and Desbrun 2004; with primitives as proxies, Wu and Kobbelt 2005): a triangle on a
boundary between two analytic regions moves to the neighbour whose surface it is nearer (its
vertices and centroid), and the regions that changed are refitted with their own type. Moves
never cross a crease above ``MERGE_CAP`` and are reverted for a region whose refit is not
accepted (vertex distance within the tolerance and facet-consistent).
"""

from __future__ import annotations

import numpy as np

from . import fits as F

ROUNDS = 3
GAIN = 0.5  # a triangle moves only when the other surface is this much closer (fraction)


def _tri_distance(kind: str, params: dict, V: np.ndarray, T: np.ndarray, tris: np.ndarray):
    """Largest distance of the triangles' vertices and centroids to a surface."""
    t = T[tris]
    pts = np.concatenate([V[t[:, 0]], V[t[:, 1]], V[t[:, 2]], V[t].mean(axis=1)])
    return np.abs(F.residuals(kind, params, pts)).reshape(4, -1).max(axis=0)


def refine(ctx, table, labels: np.ndarray, types: dict, fits: dict, params, cap: float):
    """Move boundary triangles to the analytic surface they lie on and refit (``ROUNDS``
    rounds). Returns (labels, types, fits, number of triangles moved)."""
    labels = labels.copy()
    fits = dict(fits)
    tau = params.tau_mm
    moved_total = 0
    analytic = {r for r, k in types.items() if k in F.TYPE_ORDER and fits.get(r) is not None}
    for _ in range(ROUNDS):
        a, b = labels[table.tri[:, 0]], labels[table.tri[:, 1]]
        on = (a != b) & (table.alpha <= cap)
        on &= np.isin(a, list(analytic)) & np.isin(b, list(analytic))
        if not on.any():
            break
        # candidate (triangle, other region) pairs, both directions
        t = np.concatenate([table.tri[on, 0], table.tri[on, 1]])
        q = np.concatenate([b[on], a[on]])
        tq = np.unique(np.stack([t, q], 1), axis=0)
        t, q = tq[:, 0], tq[:, 1]
        r = labels[t]
        d_own = np.empty(len(t))
        d_other = np.empty(len(t))
        for reg in np.unique(np.concatenate([r, q])):
            f = fits[int(reg)]
            sel = r == reg
            if sel.any():
                d_own[sel] = _tri_distance(f.kind, f.params, ctx.V, ctx.T, t[sel])
            sel = q == reg
            if sel.any():
                d_other[sel] = _tri_distance(f.kind, f.params, ctx.V, ctx.T, t[sel])
        go = (d_other <= tau) & (d_other < GAIN * d_own)
        if not go.any():
            break
        # one destination per triangle: the nearest surface
        order = np.lexsort((d_other[go], t[go]))
        tt, qq = t[go][order], q[go][order]
        first = np.concatenate([[True], tt[1:] != tt[:-1]])
        tt, qq = tt[first], qq[first]
        new = labels.copy()
        new[tt] = qq
        changed = set(np.unique(np.concatenate([labels[tt], qq])).tolist())
        ok_new: dict = {}
        while True:  # refit; a region whose refit fails gets its moves back, then recheck those
            # that this gives or takes triangles
            bad = None
            for reg in sorted(changed - set(ok_new)):
                tris = np.flatnonzero(new == reg)
                if len(tris) == 0:
                    continue
                _, P, FN, TC, VN = ctx.region_data(tris)
                f = F.fit_type(types[reg], P, FN, TC, VN, ctx.weights(tris))
                if f is None or f.max_resid > tau or (
                    params.facet_check
                    and not ctx.facet_ok(f.kind, f.params, tris, tau).all()
                ):  # fmt: skip
                    bad = reg
                    break
                ok_new[reg] = f
            if bad is None:
                break
            back = (new == bad) != (labels == bad)
            for reg in np.unique(np.r_[new[back], labels[back]]).tolist():
                ok_new.pop(reg, None)
            new[back] = labels[back]
            changed.discard(bad)
        n_moved = int((new != labels).sum())
        if not n_moved:
            break
        for reg, f in ok_new.items():
            if (new == reg).any():
                fits[reg] = f
        labels = new
        moved_total += n_moved
    return (*compact(labels, types, fits), moved_total)


def compact(labels: np.ndarray, types: dict, fits: dict):
    """Drop regions left without triangles; renumber (and the twins of split B-splines)."""
    present = np.unique(labels)
    if len(present) == len(types):
        return labels, types, fits
    new_id = {int(r): i for i, r in enumerate(present)}
    remap = np.full(max(types) + 1, -1)
    for r, i in new_id.items():
        remap[r] = i
    out_types, out_fits = {}, {}
    for r, i in new_id.items():
        f = fits.get(r)
        if f is not None and f.kind == "bspline" and "split" in f.params:
            g = dict(f.params)
            g["split"] = {**g["split"], "twin": int(remap[g["split"]["twin"]])}
            f = F.Fit(f.kind, g, f.max_resid, f.rms)
        out_types[i], out_fits[i] = types[r], f
    return remap[labels], out_types, out_fits


__all__ = ["GAIN", "compact", "refine"]

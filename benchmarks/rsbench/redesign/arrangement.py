"""Phase 2a / roadmap R4 experiment: B-Rep assembly from a surface arrangement.

The assembly itself is production code, ``reshape.kernel.arrangement`` (``arrangement_solid``:
the arrangement with the label assembly ``kernel.build.analytic_solid`` as fallback); this
module keeps what only the experiment needs: the analytic fit of every ground-truth region
with the 1.3 acceptance (Mode 1 fits the regions of its own segmentation). The prototype the
first rows (``exp2a_a2.jsonl``) came from is in the git history (commit c6a3da8).
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ fitting ------------------
def fit_regions(V, T, labels, tol: float, cap: float | None):
    """Analytic fit per label (the 1.3 acceptance: vertex distance and facet test)."""
    from reshape.recon import fits as F
    from reshape.recon.meshgraph import build_edge_table
    from reshape.recon.segment import _Ctx

    table = build_edge_table(V, T)
    ctx = _Ctx(table, cap)
    fits, unfit = {}, []
    for r in np.unique(labels):
        tris = np.flatnonzero(labels == r)
        _, P, FN, TC, VN = ctx.region_data(tris)
        W = ctx.weights(tris)
        f, ok = F.choose(
            F.TYPE_ORDER,
            lambda k, P=P, FN=FN, TC=TC, VN=VN, W=W: F.fit_type(k, P, FN, TC, VN, W),
            lambda g, tris=tris: (
                g.max_resid <= tol and ctx.facet_ok(g.kind, g.params, tris, tol).all()
            ),
            tol,
        )
        if ok and f is not None:
            fits[int(r)] = (f.kind, f.params)
        else:
            unfit.append(int(r))
    return fits, unfit, table

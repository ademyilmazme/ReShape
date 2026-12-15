"""Known-truth stress test of the max bounds: a flat predicted face vs a Gaussian bump.

Predicted face: plane z = 0 over [0, 20]^2. Ground truth: z = A exp(-|x - c|^2 / (2 sigma^2)) with
the bump centre between grid nodes. The true maximum of the one-sided distance is A (to a relative
1e-6, evaluated with the exact engine at the centre), so every bound can be compared with it.
"""

from __future__ import annotations

import numpy as np

from .bounds import (
    adaptive_bound,
    cell_mask,
    covering_radius,
    local_ascent,
    node_grid,
    signed_projection,
)
from .param_surface import ParamFace, ParamSurfaceSet

SIZE = 20.0


def _flat():
    def ev(uv):
        return np.c_[uv[:, 0], uv[:, 1], np.zeros(len(uv))]

    def dv(uv):
        m = len(uv)
        return ev(uv), np.tile([1.0, 0, 0], (m, 1)), np.tile([0, 1.0, 0], (m, 1))

    return ParamFace("flat", np.zeros(2), np.full(2, SIZE), ev, dv, grid=(16, 16))


def _bump(A, sigma, c):
    def ev(uv):
        r2 = (uv[:, 0] - c[0]) ** 2 + (uv[:, 1] - c[1]) ** 2
        return np.c_[uv[:, 0], uv[:, 1], A * np.exp(-r2 / (2 * sigma**2))]

    def dv(uv):
        S = ev(uv)
        gx = -(uv[:, 0] - c[0]) / sigma**2 * S[:, 2]
        gy = -(uv[:, 1] - c[1]) / sigma**2 * S[:, 2]
        one, zero = np.ones(len(uv)), np.zeros(len(uv))
        return S, np.c_[one, zero, gx], np.c_[zero, one, gy]

    return ParamFace("bump", np.zeros(2), np.full(2, SIZE), ev, dv, grid=(64, 64))


def run(
    A=1.0e-3, sigmas=(0.3, 0.6, 1.5), nodes=(8, 12, 16, 24), centre=(7.31, 11.07)
) -> list[dict]:
    rows = []
    for sigma in sigmas:
        flat, bump = _flat(), _bump(A, sigma, centre)
        GS = ParamSurfaceSet([bump])
        true_max = float(GS.distance(np.array([[*centre, 0.0]]))[0][0])
        M_true = A / sigma**2  # |d2 g/dx2| at the centre
        for n in nodes:
            grid = node_grid(flat, n)
            cells = cell_mask(flat, grid)
            uvn = grid.uv.reshape(-1, 2)
            d = GS.distance(flat.eval(uvn))[0]
            ab = adaptive_bound(
                flat, lambda uv, GS=GS, flat=flat: signed_projection(flat, GS, uv), n0=n, safety=3.0
            )

            def e(u, GS=GS, flat=flat):
                return float(GS.distance(flat.eval(u[None]))[0][0])

            va, _, nev = local_ascent(e, flat, uvn[np.argsort(-d)[:3]], grid, maxiter=80)
            rows.append(
                {
                    "sigma_mm": sigma,
                    "n_nodes": n,
                    "spacing_mm": SIZE / n,
                    "true_max_mm": true_max,
                    "lb_node": float(d.max()),
                    "lb_node_ratio": float(d.max() / true_max),
                    "lb_ascent": float(max(va, d.max())),
                    "ascent_evals": nev,
                    "ub_lipschitz_unit": float(d.max()) + covering_radius(flat, grid, cells),
                    "ub0_field_lipschitz": ab["ub0_field_lipschitz"],
                    "ub0_second_order": ab["ub0_second_order"],
                    "lb_adaptive": ab["lb"],
                    "ub_adaptive": ab["ub"],
                    "adaptive_evals": ab["evals"],
                    "adaptive_converged": ab["converged"],
                    "M_estimated": ab["M"],
                    "M_true": M_true,
                    "ub_holds": bool(ab["ub"] >= true_max * (1 - 1e-9)),
                    "ub0_second_order_holds": bool(ab["ub0_second_order"] >= true_max * (1 - 1e-9)),
                }
            )
    return rows

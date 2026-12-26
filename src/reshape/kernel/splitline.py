"""The split line of a wrapped freeform region.

Such a region is two on one fitted surface, each on its own segment of it. The edge between them is
the iso-parameter curve of the surface, exact on both, and its corners are where that curve meets
the other surfaces (``rims.iso_point``)."""

from __future__ import annotations

from typing import Any

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve

from .fitsurface import _pnt, bspline_surface

ISO_CHAIN_DU = 0.02  # median parameter distance of a split-line chain from the line


def split_chains(V, loops, fits):
    """Chains on the split line of wrapped freeform regions (two regions on one surface):
    ``{chain key: (FreeformSurface, u)}`` and their end vertices ``{v: (surface, u, pair)}``.
    A chain between the two twins is on the split line when its points lie at the line's
    parameter (the other chain between them is the crease the region was cut open at)."""
    chains: dict[tuple, Any] = {}
    corner: dict[int, Any] = {}
    for r, ls in loops.items():
        k, g = fits[r]
        if k != "bspline" or "split" not in g:
            continue
        sp_ = g["split"]
        for loop in ls:
            for chain, nb in loop:
                if nb != sp_["twin"]:
                    continue
                fs = g["surface"]
                uv, _d = fs.closest(V[chain])
                if np.median(np.abs(uv[:, 0] - sp_["u"])) > ISO_CHAIN_DU:
                    continue  # the crease
                key = min(tuple(chain), tuple(reversed(chain)))
                chains[key] = (fs, sp_["u"])
                for v in (chain[0], chain[-1]):
                    corner[v] = (fs, sp_["u"], (r, nb))
    return chains, corner


def iso_edge(chain_fs, p0, p1, v0, v1):
    """Edge on the split line of a wrapped freeform region, from ``p0`` to ``p1``."""
    fs, u = chain_fs
    crv = bspline_surface(fs).UIso(float(u))
    t0, t1 = (GeomAPI_ProjectPointOnCurve(_pnt(p), crv).LowerDistanceParameter() for p in (p0, p1))
    if t0 < t1:
        return BRepBuilderAPI_MakeEdge(crv, v0, v1, t0, t1).Edge()
    return BRepBuilderAPI_MakeEdge(crv, v1, v0, t1, t0).Edge().Reversed()


def clip_at_iso(pts, key, iso_corner, fits, a, b, vpos):
    """Drop interior chain points beyond (or crowding) a split-line corner of the chain: the
    mesh boundary steps around the split line, its exact corner may lie before a mesh point."""
    if key[0] not in iso_corner and key[-1] not in iso_corner:
        return pts
    keep = np.ones(len(pts), bool)
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    near = 0.3 * float(np.median(step)) if len(step) else 0.0
    along = np.r_[0.0, np.cumsum(step)]
    for end in (0, len(pts) - 1):
        v = key[end]
        if v not in iso_corner:
            continue
        fs, u_s, pair = iso_corner[v]
        r = a if a in pair else b
        side = fits[r][1]["split"]["side"]  # -1: u below the line, +1: above
        u = fs.closest(pts)[0][:, 0]
        window = np.abs(along - along[end]) <= 5.0 * float(np.median(step))
        bad = window & ((u - u_s) * side <= 0)
        bad |= np.linalg.norm(pts - vpos[v], axis=1) < near
        bad[0] = bad[-1] = False
        keep &= ~bad
    return pts[keep]


__all__ = ["clip_at_iso", "iso_edge", "split_chains"]

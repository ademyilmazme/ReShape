"""How far an offset surface lies from another one that should be the same (report 39).

A point of an offset surface is one of its basis plus the offset times the unit normal there. The
normal of a rational patch is a polynomial, divided by its length: where two of these differ by
``e`` and one is at least ``n`` long, the unit normals differ by ``2 e / n`` at most."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_OffsetSurface

from ..core.errors import KernelError
from ..geometry.bernstein import product, restricted
from . import splines
from .bezier import face_patches
from .shapes import ShapeHandle

HALVINGS = 6  # of a patch over which the normal turns too far for one direction


def offset_bound(fa, fb, between: Callable) -> float | None:
    """Bound of ``|S_a(u, v) - S_b(u, v)|`` over face ``a``'s (u, v) box for two offset surfaces;
    ``between``: that bound for two faces on their bases. ``None`` for other surfaces, where the
    bases have none, and where the box leaves the basis or its normal has no direction."""
    surfaces = [splines.untrimmed(BRep_Tool.Surface(f)) for f in (fa, fb)]
    if not all(s.IsKind("Geom_OffsetSurface") for s in surfaces):
        return None
    a, b = (Geom_OffsetSurface.DownCast(s) for s in surfaces)
    made = [BRepBuilderAPI_MakeFace(s.BasisSurface(), *breptools.UVBounds(fa), 1e-7)
            for s in (a, b)]  # fmt: skip
    if not all(m.IsDone() for m in made):
        return None
    ga, gb = (m.Face() for m in made)
    off = between(ga, gb)
    if off is None:
        return None
    try:
        A, B = (face_patches(ShapeHandle.from_shape(g, "basis"), 0).ctrl for g in (ga, gb))
    except KernelError:
        return None
    turned = normals_apart(A, B)
    if turned is None:
        return None
    return off + abs(a.Offset() - b.Offset()) + abs(a.Offset()) * turned


def normals_apart(A: np.ndarray, B: np.ndarray) -> float | None:
    """The bound for the unit normals of the patches ``A`` and ``B`` (``FacePatches.ctrl``) at
    equal parameters; ``None`` if they do not pair or a normal may vanish."""
    if A.shape != B.shape or not ((A[..., 3] > 0.0).all() and (B[..., 3] > 0.0).all()):
        return None
    at = (A[..., :3] / A[..., 3:]).reshape(-1, 3).mean(0)  # the rounding grows with the distance
    N, M = _normals(A, at), _normals(B, at)
    worst = 0.0
    for _ in range(HALVINGS):
        way = N.sum((1, 2))
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-300)[:, None]
        least = np.einsum("nijk,nk->nij", N, way).min((1, 2))
        apart = np.linalg.norm(N - M, axis=-1).max((1, 2))
        sure = least > 0.0
        worst = max(worst, float((2.0 * apart[sure] / least[sure]).max(initial=0.0)))
        if sure.all():
            return worst
        N, M = _quartered(N[~sure]), _quartered(M[~sure])
    return None


def _normals(C: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The net of ``S_u x S_v`` times the third power of the weight."""
    w = C[..., 3]
    X = C[..., :3] - w[..., None] * at
    p, q = C.shape[1] - 1, C.shape[2] - 1
    Xu, wu = p * np.diff(X, axis=1), p * np.diff(w, axis=1)
    Xv, wv = q * np.diff(X, axis=2), q * np.diff(w, axis=2)
    return (product(_cross(Xu, Xv), w) + product(_cross(X, Xu), wv)
            + product(_cross(Xv, X), wu))  # fmt: skip


def _cross(F: np.ndarray, G: np.ndarray) -> np.ndarray:
    return np.stack([product(F[..., i], G[..., j]) - product(F[..., j], G[..., i])
                     for i, j in ((1, 2), (2, 0), (0, 1))], axis=-1)  # fmt: skip


def _quartered(C: np.ndarray) -> np.ndarray:
    for axis in (1, 2):
        a = np.tile([0.0, 0.5], len(C))
        C = restricted(np.repeat(C, 2, axis=0), axis, a, a + 0.5)
    return C


__all__ = ["normals_apart", "offset_bound"]

"""Which place of a face on the reference is a place of the result: told by its outline (report 39).

Equal parameters (u, v) mean the same piece of material only as far as the surface was carried
along with it. A free face is. A face that stays analytic is moved as a rigid body and changes its
radii, so what its material was stretched by *in* the surface is missing: hundredths of a
millimetre on most faces, 0.4 to 0.7 mm at the most on SimJEB 268, 473 and 55. Where the face goes
on that is of no account. Beside its outline it is: SimJEB 473 has a sliver 14.7 mm long and 0 to
2.6e-3 mm wide between a plane that stays one and a free face. The result's was 1.002 times as wide
all along, and still no cell of the two was found as close on the reference, because the plane's
cells there lay beside the edge by more than the sliver's width.

A point of an edge has the same parameter on the edge in both shapes, also after a STEP round trip.
So the parameters of a place are shifted by as much as those of the point of the outline next to
it (``Place``): what lies a certain way beside an edge is compared with what lies the same way
beside the same point of that edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.bernstein import between
from ..geometry.primitives import AnalyticFace, past_apex, primitive_uv
from ..kernel.facegeom import trimming
from ..kernel.shapes import ShapeHandle
from .facenet import FaceNet
from .hullcells import _Cells

POINTS = 129  # compared on every trimming curve
CHUNK = 1024  # points at once
TURN = 2.0 * np.pi
ROUND = {"plane": (), "cylinder": (0,), "cone": (0,), "sphere": (0,), "torus": (0, 1)}


@dataclass(frozen=True, slots=True)
class Place:
    """The outline of a face of the result: ``points`` ``(E, POINTS, 3)`` along each trimming curve,
    and by how much the parameters there have to be shifted for the same points on the reference.
    ``beyond``: the reference's surface is an elementary one and goes on past its patches."""

    points: np.ndarray
    shift: np.ndarray
    tree: cKDTree
    beyond: bool

    @classmethod
    def of(cls, result: ShapeHandle, base: ShapeHandle, k: int, edge_map=None,
           face: AnalyticFace | None = None) -> Place | None:  # fmt: skip
        """Of face ``k`` of both shapes, edge ``e`` of ``base`` being ``edge_map[e]`` of
        ``result``. ``face``: it stays analytic; its parameters are those of the primitive."""
        (now, new), (was, old) = trimming(result, k), trimming(base, k)
        if now is None or was is None:
            return None
        X, by = [], []
        for e, curves in old.items():
            there = new.get(e if edge_map is None else edge_map[e], ())
            if len(there) != len(curves):
                continue
            for (p, a, b), (q, c, d) in zip(curves, there, strict=True):
                t = np.linspace(max(a, c), min(b, d), POINTS)
                at, uv = p.at(t)[0], q.at(t)[0]
                if face is not None:
                    at = primitive_uv(face.kind, face.nominal, was.at(at)[0])
                    at[:, 1] -= past_apex(face.kind, face.refit)  # as the result counts it
                    for col in ROUND[face.kind]:
                        at[:, col] -= TURN * np.round((at[:, col] - uv[:, col]) / TURN)
                if np.isfinite(at).all():  # no angle on the axis
                    X.append(now.at(uv)[0])
                    by.append(at - uv)
        if not X:
            return None
        P = np.stack(X)
        return cls(P, np.stack(by), cKDTree(P.reshape(-1, 3)), face is not None)

    def __call__(self, at: np.ndarray) -> np.ndarray:
        """The shift ``(M, 2)`` at points ``at`` of the result: that of the outline's nearest."""
        parts = [self._nearest(at[s : s + CHUNK]) for s in range(0, len(at), CHUNK)]
        return np.concatenate([np.zeros((0, 2)), *parts])

    def _nearest(self, at: np.ndarray) -> np.ndarray:
        most = self.tree.query(at)[0][:, None] * (1.0 + 1e-9)  # some points of it are that close
        lo, hi = self.points.min(1), self.points.max(1)
        off = np.maximum(np.maximum(lo - at[:, None], at[:, None] - hi), 0.0)
        i, j = np.nonzero(np.linalg.norm(off, axis=2) <= most)
        a, s = self.points[j, :-1], np.diff(self.points[j], axis=1)
        r = at[i, None] - a
        x = np.einsum("nkc,nkc->nk", r, s) / np.maximum(np.einsum("nkc,nkc->nk", s, s), 1e-300)
        x = np.clip(x, 0.0, 1.0)
        d = np.linalg.norm(r - x[..., None] * s, axis=2)
        k, n = d.argmin(1), np.arange(len(d))
        order = np.lexsort((d[n, k], i))
        first = order[np.unique(i[order], return_index=True)[1]]  # per point the nearest curve
        j, k, x = j[first], k[first], x[first, k[first], None]
        return (1.0 - x) * self.shift[j, k] + x * self.shift[j, k + 1]


def cells_there(net: FaceNet, rect: np.ndarray, beyond: bool) -> _Cells:
    """The (u, v) rectangles ``rect`` as cells of ``net``, each on the patch of its middle: cut off
    where it ends, or, when the surface goes on ``beyond`` its patches as they do (an elementary
    one), all of them."""
    r, at, part = net.fp.linear(rect), [], []
    for c, b in ((0, net.ub), (2, net.vb)):
        k = np.searchsorted(b, 0.5 * (r[:, c] + r[:, c + 1]), side="right") - 1
        k = np.clip(k, 0, len(b) - 2)
        x = (r[:, c : c + 2] - b[k, None]) / (b[k + 1] - b[k])[:, None]
        at.append(k)
        part.append(x if beyond else np.clip(x, 0.0, 1.0))
    P = net.P[net.at[at[0], at[1]]]
    for axis, x in enumerate(part, 1):
        P = between(P, axis, x[:, 0], x[:, 1])
    return _Cells.of(P, rect, np.zeros((len(rect), 2)))


__all__ = ["Place", "cells_there"]

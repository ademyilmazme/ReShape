"""Edges and pcurves as rational Bezier pieces, and polylines with a proven distance (S4, 1.4).

A rational Bezier piece with positive weights lies in the hull of its control points, so a
statement that holds for the control points holds for the curve; nothing is sampled. The
pieces are OpenCascade's own conversions (exact knot insertion up to rounding): what is proven
from them is proven for this representation.

``chords`` halves the pieces until the control points of each lie within a tolerance of its
chord: the distance from a chord is convex, so the whole piece does. Until 1.4 edges were
sampled by ``GCPnts_QuasiUniformDeflection``, whose deflection is an estimate: of 120 edges of a
morphed bracket, 16 lay farther from the polyline than asked, the worst 16 times (0.08 mm), and
contacts were attributed to a boundary that was not there (report 37).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.Geom import Geom_TrimmedCurve
from OCC.Core.Geom2d import Geom2d_TrimmedCurve
from OCC.Core.Geom2dConvert import Geom2dConvert_BSplineCurveToBezierCurve, geom2dconvert
from OCC.Core.GeomConvert import GeomConvert_BSplineCurveToBezierCurve, geomconvert
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from ..core.errors import KernelError
from .guard import occ_guard
from .shapes import ShapeHandle

MAX_CHORDS = 20_000  # per curve: a tolerance that needs more is not reached (the sag tells)


@dataclass(frozen=True, slots=True)
class CurvePiece:
    """A rational Bezier piece of edge ``edge``: homogeneous control points ``(n, d + 1)`` (``w
    x, ..., w``) in the order of the edge's parameter, and the edge's parameters at its ends
    (inside, a conic's rational parameter runs unevenly: up to 0.02 of the range off)."""

    edge: int
    ctrl: np.ndarray
    t: tuple[float, float]

    @property
    def points(self) -> np.ndarray:
        return self.ctrl[:, :-1] / self.ctrl[:, -1:]


def _pieces(conv, bs, e: int, dim: int) -> list[CurvePiece]:
    if conv.NbArcs() != bs.NbKnots() - 1:
        raise ValueError("Bezier pieces that do not follow the knots")
    out = []
    for i in range(1, conv.NbArcs() + 1):
        c = conv.Arc(i)
        rows = []
        for j in range(1, c.NbPoles() + 1):
            p, w = c.Pole(j), c.Weight(j)
            if not w > 0.0:
                raise ValueError("a curve with a non-positive weight")
            rows.append([w * x for x in p.Coord()] + [w])
        out.append(CurvePiece(e, np.array(rows, float).reshape(-1, dim + 1),
                              (bs.Knot(i), bs.Knot(i + 1))))  # fmt: skip
    return out


def edge_pieces(handle: ShapeHandle, e: int) -> list[CurvePiece]:
    """The 3D curve of edge ``e`` (its location applied), piece by piece."""
    with occ_guard("edge_pieces"):
        c, f, last = BRep_Tool.Curve(handle.index.edge(handle.index.edges[e]))
        bs = geomconvert.CurveToBSplineCurve(Geom_TrimmedCurve(c, f, last))
        return _pieces(GeomConvert_BSplineCurveToBezierCurve(bs), bs, e, 3)


def trim_pieces(handle: ShapeHandle, k: int) -> list[CurvePiece]:
    """The pcurves of every edge of face ``k`` in its (u, v) plane; a seam edge gives both of
    its pcurves, a degenerated edge its own."""
    idx = handle.index
    with occ_guard("trim_pieces"):
        face = idx.face(idx.faces[k])
        out: list[CurvePiece] = []
        ex = TopExp_Explorer(face, TopAbs_EDGE)
        while ex.More():
            edge = topods.Edge(ex.Current())
            ex.Next()
            e = idx.edges.index(idx.id_of(edge))
            c2d, f, last = BRep_Tool.CurveOnSurface(edge, face)
            bs = geom2dconvert.CurveToBSplineCurve(Geom2d_TrimmedCurve(c2d, f, last))
            out += _pieces(Geom2dConvert_BSplineCurveToBezierCurve(bs), bs, e, 2)
        return out


def chords(pieces: list[CurvePiece], tol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Polyline of consecutive pieces of one curve and, per segment, a bound of the curve's
    distance from it. ``tol``: the distance asked for, per coordinate."""
    P = np.stack([p.ctrl for p in pieces])
    while True:
        X = P[..., :-1] / P[..., -1:]
        far = _from_chord(X / tol) > 1.0
        if not far.any() or len(P) + int(far.sum()) > MAX_CHORDS:
            return np.vstack([X[:, 0], X[-1:, -1]]), _from_chord(X)
        cur, left, right = P[far], [P[far][:, 0]], [P[far][:, -1]]
        while cur.shape[1] > 1:
            cur = 0.5 * (cur[:, :-1] + cur[:, 1:])
            left.append(cur[:, 0])
            right.append(cur[:, -1])
        at = np.cumsum(1 + far) - 1  # the last (or only) part of each piece
        out = np.empty((len(P) + int(far.sum()), *P.shape[1:]))
        out[at] = P
        out[at[far] - 1], out[at[far]] = np.stack(left, 1), np.stack(right[::-1], 1)
        P = out


def _from_chord(X: np.ndarray) -> np.ndarray:
    """Per piece ``(n, d + 1, dim)``: the largest distance of its points from its chord."""
    a, d = X[:, 0], X[:, -1] - X[:, 0]
    L2 = np.einsum("nj,nj->n", d, d)
    r = X - a[:, None]
    s = np.clip(np.einsum("nkj,nj->nk", r, d) / np.where(L2 > 0.0, L2, 1.0)[:, None], 0.0, 1.0)
    return np.linalg.norm(r - s[..., None] * d[:, None], axis=2).max(1)


def pcurve_chords(c2d, f: float, last: float, tol: np.ndarray):
    """Segments ``a -> b`` of a pcurve and the bound of its distance from each, in (u, v)."""
    bs = geom2dconvert.CurveToBSplineCurve(Geom2d_TrimmedCurve(c2d, f, last))
    X, sag = chords(_pieces(Geom2dConvert_BSplineCurveToBezierCurve(bs), bs, 0, 2), tol)
    return X[:-1], X[1:], sag


def edge_polyline(handle: ShapeHandle, e: int, sag: float) -> np.ndarray:
    """Points of edge ``e`` such that the curve lies within ``sag`` of the polyline."""
    try:
        return chords(edge_pieces(handle, e), np.full(3, max(sag, 1e-7)))[0]
    except (KernelError, ValueError, RuntimeError) as exc:
        raise ValueError(f"edge {e} has no Bezier form") from exc


__all__ = ["CurvePiece", "chords", "edge_pieces", "edge_polyline", "pcurve_chords", "trim_pieces"]

"""Control-point hulls for the adjacency certificates of S4 (report 37): the pcurves of a face
and the 3D curve of an edge as rational Bezier pieces, and enclosures of a face's derivative
vectors over a (u, v) rectangle.

A rational Bezier piece with positive weights lies in the hull of its control points, so a
statement that holds for the control points holds for the curve; nothing is sampled. The
pieces are OpenCascade's own conversions (exact knot insertion up to rounding): what is proven
from them is proven for this representation.

``Derivatives.over(rect)`` returns two point sets whose convex hulls contain every ``S_u`` and
every ``S_v`` of the face over the rectangle. For the analytic surfaces they are closed forms
(``S = O + rho(v) e(u) + z(v) a``: a circular arc lies in the triangle of its end points and
the crossing of its tangents); for a B-spline surface the coefficients of the numerators
``X_u W - X W_u`` of its Bezier patches, restricted to the rectangle, over the range of ``W^2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.Geom import (
    Geom_BSplineSurface,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
    Geom_TrimmedCurve,
)
from OCC.Core.Geom2d import Geom2d_TrimmedCurve
from OCC.Core.Geom2dConvert import Geom2dConvert_BSplineCurveToBezierCurve, geom2dconvert
from OCC.Core.GeomConvert import GeomConvert_BSplineCurveToBezierCurve, geomconvert
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from ..geometry.bernstein import hodographs
from .bezier import face_patches
from .guard import occ_guard
from .shapes import ShapeHandle

ARC_MAX = 0.5 * math.pi  # widest arc enclosed by one triangle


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


# -- derivative vectors ------------------------------------------------------------------------


def _arc(a: float, b: float) -> np.ndarray:
    """Points ``(cos, sin)`` whose hull contains the unit arc from ``a`` to ``b``."""
    n = max(1, math.ceil((b - a) / ARC_MAX - 1e-12))
    out = []
    for i in range(n):
        p, q = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
        m, h = 0.5 * (p + q), 0.5 * (q - p)
        out += [(math.cos(p), math.sin(p)), (math.cos(q), math.sin(q)),
                (math.cos(m) / math.cos(h), math.sin(m) / math.cos(h))]  # fmt: skip
    return np.array(out)


def _vec(d) -> np.ndarray:
    return np.array(d.Coord(), float)


def restricted(P: np.ndarray, axis: int, a: float, b: float) -> np.ndarray:
    """The homogeneous net ``P`` ``(p, q, 4)`` on the part ``[a, b]`` of its unit interval along
    ``axis`` (de Casteljau at ``b``, then at ``a / b``)."""
    Q = np.moveaxis(P, axis, 0)

    def split(Q, t, left):
        cur, out = Q, [Q[0] if left else Q[-1]]
        for _ in range(len(Q) - 1):
            cur = (1.0 - t) * cur[:-1] + t * cur[1:]
            out.append(cur[0] if left else cur[-1])
        return np.stack(out if left else out[::-1])

    if b < 1.0:
        Q = split(Q, b, True)
    if a > 0.0:
        Q = split(Q, a / b, False)
    return np.moveaxis(Q, 0, axis)


class Derivatives:
    """Enclosures of the derivative vectors of face ``k`` (see the module notes)."""

    def __init__(self, handle: ShapeHandle, k: int) -> None:
        with occ_guard("derivatives"):
            s = BRep_Tool.Surface(handle.index.face(handle.index.faces[k]))
        self.kind, self.surface = s.DynamicType().Name(), s
        self.patches = None
        cast = {"Geom_Plane": Geom_Plane, "Geom_CylindricalSurface": Geom_CylindricalSurface,
                "Geom_ConicalSurface": Geom_ConicalSurface,
                "Geom_SphericalSurface": Geom_SphericalSurface,
                "Geom_ToroidalSurface": Geom_ToroidalSurface}  # fmt: skip
        if self.kind in cast:
            s = cast[self.kind].DownCast(s)
            pos = s.Position()
            self.x, self.y, self.a = (_vec(d) for d in (pos.XDirection(), pos.YDirection(),
                                                        pos.Direction()))  # fmt: skip
            self.s = s
        elif self.kind == "Geom_BSplineSurface":
            Geom_BSplineSurface.DownCast(s)
            fp = face_patches(handle, k)
            if not (fp.ctrl[..., 3] > 0.0).all():
                raise ValueError("a surface with a non-positive weight")
            self.patches = fp
        else:
            raise ValueError(f"no derivative enclosure for {self.kind}")

    def value(self, p) -> np.ndarray:
        """The surface's point at ``p`` ``(u, v)``."""
        return np.array(self.surface.Value(float(p[0]), float(p[1])).Coord())

    def over(self, rect) -> tuple[np.ndarray, np.ndarray]:
        u0, u1, v0, v1 = (float(t) for t in rect)
        if self.patches is not None:
            return self._spline(u0, u1, v0, v1)
        if self.kind == "Geom_Plane":
            return self.x[None], self.y[None]
        c = _arc(u0, u1)
        e = c[:, :1] * self.x + c[:, 1:] * self.y  # radial directions
        t = -c[:, 1:] * self.x + c[:, :1] * self.y  # and tangential ones
        s = self.s
        if self.kind == "Geom_CylindricalSurface":
            return s.Radius() * t, self.a[None]
        if self.kind == "Geom_ConicalSurface":
            r = [s.RefRadius() + v * math.sin(s.SemiAngle()) for v in (v0, v1)]
            if r[0] * r[1] <= 0.0:
                raise ValueError("a cone through its apex")
            return (np.concatenate([q * t for q in r]),
                    math.sin(s.SemiAngle()) * e + math.cos(s.SemiAngle()) * self.a)  # fmt: skip
        major, r = ((s.MajorRadius(), s.MinorRadius()) if self.kind == "Geom_ToroidalSurface"
                    else (0.0, s.Radius()))  # fmt: skip
        d = _arc(v0, v1)  # rho = major + r cos v, z = r sin v
        rho = [major + r * x for x in (d[:, 0].min(), d[:, 0].max())]
        if rho[0] <= 0.0:
            raise ValueError("a face through its axis")
        dv = np.concatenate([-r * q[1] * e + r * q[0] * self.a for q in d])
        return np.concatenate([q * t for q in rho]), dv

    def _spline(self, u0, u1, v0, v1):
        fp = self.patches
        r = fp.rect
        hit = np.flatnonzero((r[:, 0] < u1) & (r[:, 1] > u0) & (r[:, 2] < v1) & (r[:, 3] > v0))
        if not len(hit):
            raise ValueError("a rectangle off the surface")
        gu, gv = [], []
        for n in hit.tolist():
            a0, a1, b0, b1 = r[n]
            P = restricted(fp.ctrl[n], 0, max((u0 - a0) / (a1 - a0), 0.0),
                           min((u1 - a0) / (a1 - a0), 1.0))  # fmt: skip
            P = restricted(P, 1, max((v0 - b0) / (b1 - b0), 0.0), min((v1 - b0) / (b1 - b0), 1.0))
            width = min(u1, a1) - max(u0, a0), min(v1, b1) - max(v0, b0)
            Nu, Nv = hodographs(P[None])
            w = P[..., 3]
            for g, N, h in ((gu, Nu[0], width[0]), (gv, Nv[0], width[1])):
                scale = {1.0 / float(w.min()) ** 2, 1.0 / float(w.max()) ** 2}
                g += [N * (q / h) for q in scale]
        return np.concatenate(gu), np.concatenate(gv)


__all__ = ["CurvePiece", "Derivatives", "edge_pieces", "restricted", "trim_pieces"]

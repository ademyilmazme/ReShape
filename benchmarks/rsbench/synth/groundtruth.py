"""Exact per-face / per-edge ground truth from the B-Rep kernel.

Face parameters come from ``BRepAdaptor_Surface`` (analytic surfaces are not
approximated). Edge continuity is both read from the kernel
(``BRep_Tool.Continuity``) and *measured* from the face normals along the edge.
The measured value is the ground truth; the encoded value is kept for
comparison in the ``edge_details`` record.

Conventions
-----------
* Face normals are outward (flipped for reversed faces).
* ``EdgeGT.dihedral_deg`` is the angle between the two outward face normals at
  the edge midpoint: 0 for a tangent (G1) edge, 90 for a block edge.
* Continuity is ``seam`` for an edge shared twice by one face, ``degenerate``
  for zero-length edges, otherwise ``G1`` if the maximum measured normal angle
  along the edge is below ``G1_TOL_DEG`` and ``C0`` if not. ``G2`` is never
  assigned (curvature continuity is not measured).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import (
    GeomAbs_C0,
    GeomAbs_C1,
    GeomAbs_C2,
    GeomAbs_Circle,
    GeomAbs_G1,
    GeomAbs_G2,
)
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

from .. import occ_utils as ou
from ..types import EdgeGT, FaceGT

G1_TOL_DEG = 0.01
N_EDGE_SAMPLES = 9
CONTINUITY_NAMES = {
    GeomAbs_C0: "C0",
    GeomAbs_G1: "G1",
    GeomAbs_C1: "C1",
    GeomAbs_G2: "G2",
    GeomAbs_C2: "C2",
}


def _v(p) -> list[float]:
    return [p.X(), p.Y(), p.Z()]


def face_params(face) -> tuple[str, dict[str, Any]]:
    """Surface type and exact analytic parameters of a face (outward normal for planes)."""
    face = topods.Face(face)
    s = BRepAdaptor_Surface(face)
    kind = ou.surface_type(face)
    flip = face.Orientation() == TopAbs_REVERSED
    p: dict[str, Any] = {
        "uv_bounds": [
            s.FirstUParameter(),
            s.LastUParameter(),
            s.FirstVParameter(),
            s.LastVParameter(),
        ]
    }
    if kind == "plane":
        pl = s.Plane()
        n = np.array(_v(pl.Axis().Direction()))
        p.update(origin=_v(pl.Location()), normal=(-n if flip else n).tolist())
    elif kind == "cylinder":
        c = s.Cylinder()
        p.update(origin=_v(c.Location()), axis=_v(c.Axis().Direction()), radius=c.Radius())
    elif kind == "cone":
        c = s.Cone()
        p.update(
            apex=_v(c.Apex()),
            axis=_v(c.Axis().Direction()),
            half_angle_rad=abs(c.SemiAngle()),
            half_angle_deg=float(np.degrees(abs(c.SemiAngle()))),
            ref_radius=c.RefRadius(),
            origin=_v(c.Location()),
        )
    elif kind == "sphere":
        sp = s.Sphere()
        p.update(center=_v(sp.Location()), radius=sp.Radius(), axis=_v(sp.Position().Direction()))
    elif kind == "torus":
        t = s.Torus()
        p.update(
            center=_v(t.Location()),
            axis=_v(t.Axis().Direction()),
            major_radius=t.MajorRadius(),
            minor_radius=t.MinorRadius(),
        )
    elif kind == "bspline":
        b = s.BSpline()
        p.update(
            u_degree=b.UDegree(),
            v_degree=b.VDegree(),
            n_poles_u=b.NbUPoles(),
            n_poles_v=b.NbVPoles(),
            rational=bool(b.IsURational() or b.IsVRational()),
            n_knots_u=b.NbUKnots(),
            n_knots_v=b.NbVKnots(),
        )
    elif kind == "revolution":
        ax = s.AxeOfRevolution()
        p.update(axis_origin=_v(ax.Location()), axis=_v(ax.Direction()))
        basis = s.BasisCurve()
        if basis.GetType() == GeomAbs_Circle:
            c = basis.Circle()
            p["basis_circle"] = {"center": _v(c.Location()), "radius": c.Radius()}
    return kind, p


def build_faces(shape: TopoDS_Shape, roles: dict[int, str], feats: dict[int, str]) -> list[FaceGT]:
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps

    fm = ou.face_map(shape)
    out = []
    for i in range(1, fm.Size() + 1):
        f = topods.Face(fm.FindKey(i))
        kind, params = face_params(f)
        props = GProp_GProps()
        brepgprop.SurfaceProperties(f, props, 1e-9, False)
        out.append(
            FaceGT(
                index=i,
                surface_type=kind,
                params=params,
                area_mm2=props.Mass(),
                feature_id=feats.get(i),
                role=roles.get(i, "primary"),
            )
        )
    return out


def _normal_at(face, uv: tuple[float, float]) -> np.ndarray | None:
    from OCC.Core.gp import gp_Pnt, gp_Vec

    s = BRepAdaptor_Surface(face)
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    s.D1(uv[0], uv[1], p, du, dv)
    n = np.cross([du.X(), du.Y(), du.Z()], [dv.X(), dv.Y(), dv.Z()])
    norm = np.linalg.norm(n)
    if norm < 1e-12:
        return None  # singular point (pole / apex)
    n = n / norm
    return -n if face.Orientation() == TopAbs_REVERSED else n


def measured_normal_angles(edge, f1, f2, n: int = N_EDGE_SAMPLES) -> list[float]:
    """Angles (deg) between the outward normals of ``f1`` and ``f2`` along ``edge``."""
    c1, a1, b1 = BRep_Tool.CurveOnSurface(edge, f1)
    c2, a2, b2 = BRep_Tool.CurveOnSurface(edge, f2)
    angles = []
    for w in np.linspace(0.0, 1.0, n + 2)[1:-1]:
        q1 = c1.Value(a1 + w * (b1 - a1))
        q2 = c2.Value(a2 + w * (b2 - a2))
        n1 = _normal_at(f1, (q1.X(), q1.Y()))
        n2 = _normal_at(f2, (q2.X(), q2.Y()))
        if n1 is None or n2 is None:
            continue
        angles.append(float(np.degrees(np.arccos(np.clip(np.dot(n1, n2), -1.0, 1.0)))))
    return angles


def build_edges(shape: TopoDS_Shape) -> tuple[list[EdgeGT], list[dict[str, Any]]]:
    """Edge ground truth plus a parallel list of detail records."""
    amap = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, amap)
    fm = ou.face_map(shape)
    em = ou.edge_map(shape)
    edges: list[EdgeGT] = []
    details: list[dict[str, Any]] = []
    for i in range(1, em.Size() + 1):
        e = topods.Edge(em.FindKey(i))
        faces = [topods.Face(x) for x in amap.FindFromKey(e)]
        idx = [fm.FindIndex(f) for f in faces]
        uniq = list(dict.fromkeys(idx))
        detail: dict[str, Any] = {"index": i, "encoded": None, "max_normal_angle_deg": None}
        if BRep_Tool.Degenerated(e):
            edges.append(EdgeGT(i, tuple(uniq), "degenerate", None))
            details.append(detail)
            continue
        if len(uniq) == 1:
            edges.append(EdgeGT(i, tuple(uniq), "seam" if len(idx) == 2 else "boundary", None))
            details.append(detail)
            continue
        f1, f2 = faces[0], faces[1]
        enc = BRep_Tool.Continuity(e, f1, f2)
        detail["encoded"] = CONTINUITY_NAMES.get(enc, str(enc))
        angles = measured_normal_angles(e, f1, f2)
        if angles:
            mid = angles[len(angles) // 2]
            mx = max(angles)
            detail["max_normal_angle_deg"] = mx
            detail["min_normal_angle_deg"] = min(angles)
            cont = "G1" if mx < G1_TOL_DEG else "C0"
        else:
            mid, cont = None, "C0"
        detail["consistent"] = (detail["encoded"] in ("C0", None)) == (cont == "C0")
        edges.append(EdgeGT(i, tuple(uniq), cont, mid))
        details.append(detail)
    return edges, details

"""The face graph of a solid for the CAD repair workspace (``reshape.edit``, report 31): per
face its surface type, area, perimeter and centre; per edge its faces, length, the largest angle
between the two faces' outward normals along it (0 for a tangent edge, as
``feature_geom.describe_solid``), whether it is convex or concave at its middle (the
attributed adjacency graph of Analysis Situs) and the turn of the boundary at its vertices; per
vertex its edges. The selection tools (tangent propagation, small faces, extra edges) work on
it in plain NumPy, so a 150 000-face faceted solid is graphed once, not queried per click.

Planar faces take their normal from the plane (a faceted solid is all planes); other faces are
sampled along the edge through its parameter curve on the face.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepLProp import BRepLProp_SLProps
from OCC.Core.GeomAbs import GeomAbs_Plane
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
from OCC.Core.TopExp import TopExp_Explorer, topexp

from .guard import occ_guard
from .shapes import ShapeHandle

SAMPLES = (0.2, 0.5, 0.8)  # edge parameters (share of its range) where the normals are compared
TANGENT_SIN = 1e-4  # |n0 x n1| below this at the middle: a tangent edge, neither convex nor concave


@dataclass(frozen=True, slots=True)
class FaceGraph:
    """Faces and edges in ``TopologyIndex`` order (0-based)."""

    face_type: tuple[str, ...]
    area: np.ndarray  # (F,) mm^2
    perimeter: np.ndarray  # (F,) mm, every edge of the face once
    centre: np.ndarray  # (F, 3) centre of mass of the face
    edge_faces: tuple[tuple[int, ...], ...]  # per edge: its faces (one for a seam or free edge)
    edge_length: np.ndarray  # (E,)
    edge_angle: np.ndarray  # (E,) degrees between the outward normals; NaN: not two faces
    edge_vertices: np.ndarray  # (E, 2) vertex indices (equal for a closed edge)
    edge_seam: np.ndarray  # (E,) bool: the edge closes a periodic face on itself
    edge_tangents: np.ndarray  # (E, 2, 3) unit tangents at the start and end, along the edge
    edge_mid: np.ndarray  # (E, 3) point at the middle of the edge's parameter range
    edge_convex: np.ndarray  # (E,) int8 at the middle: 1 convex, -1 concave, 0 tangent or one face

    @property
    def n_faces(self) -> int:
        return len(self.face_type)

    @property
    def n_edges(self) -> int:
        return len(self.edge_faces)

    def to_dict(self) -> dict:
        """Plain data for a front end (``reshape.api.cad_topology``)."""
        return {
            "face_type": list(self.face_type),
            "area": self.area.tolist(),
            "perimeter": self.perimeter.tolist(),
            "centre": self.centre.tolist(),
            "edge_faces": [list(f) for f in self.edge_faces],
            "edge_length": self.edge_length.tolist(),
            "edge_angle": [None if np.isnan(a) else float(a) for a in self.edge_angle],
            "edge_vertices": self.edge_vertices.tolist(),
            "edge_seam": self.edge_seam.tolist(),
            "edge_mid": self.edge_mid.tolist(),
            "edge_convex": self.edge_convex.tolist(),
        }


def _normal(face, surf, u: float, v: float) -> np.ndarray | None:
    props = BRepLProp_SLProps(surf, u, v, 1, 1e-9)
    if not props.IsNormalDefined():
        return None
    n = np.array(props.Normal().Coord())
    return -n if face.Orientation() == TopAbs_REVERSED else n


def _vexity(t: np.ndarray, rev: bool | None, n0: np.ndarray, n1: np.ndarray) -> int:
    """1 convex, -1 concave, 0 tangent: the edge run as in the boundary of face 0 (``rev``:
    against its curve ``t``) has face 0 on its left, so the edge is convex when
    ``t . (n0 x n1) > 0`` (outward normals ``n0``, ``n1``)."""
    if rev is None:
        return 0
    cr = np.cross(n0, n1)
    tn = float(np.linalg.norm(t))
    if tn == 0.0 or float(np.linalg.norm(cr)) < TANGENT_SIN:
        return 0
    side = float((-t if rev else t) @ cr) / tn
    return 0 if abs(side) < TANGENT_SIN else (1 if side > 0 else -1)


def face_graph(handle: ShapeHandle) -> FaceGraph:
    """The face graph of ``handle`` (see the module notes)."""
    idx = handle.index
    nf, ne = len(idx.faces), len(idx.edges)
    area, perim, centre = np.zeros(nf), np.zeros(nf), np.zeros((nf, 3))
    plane_n = np.full((nf, 3), np.nan)
    faces, surfs = [], []
    length = np.zeros(ne)
    tang = np.zeros((ne, 2, 3))
    ev = np.zeros((ne, 2), np.int64)
    mid = np.zeros((ne, 3))
    tmid = np.zeros((ne, 3))  # tangent at the middle, along the edge's curve
    reversed_in = {}  # (edge, face): the edge runs against its curve in the face's boundary
    with occ_guard("face_graph"):
        for k in range(nf):
            face = idx.face(idx.faces[k])
            g = GProp_GProps()
            brepgprop.SurfaceProperties(face, g)
            area[k] = g.Mass()
            centre[k] = g.CentreOfMass().Coord()
            surf = BRepAdaptor_Surface(face, False)
            if surf.GetType() == GeomAbs_Plane:
                n = np.array(surf.Plane().Axis().Direction().Coord())
                plane_n[k] = -n if face.Orientation() == TopAbs_REVERSED else n
            faces.append(face)
            surfs.append(surf)
        vindex = handle.index._maps["V"]
        for j in range(ne):
            edge = idx.edge(idx.edges[j])
            if BRep_Tool.Degenerated(edge):
                ev[j] = (-1, -1)
                continue
            c = BRepAdaptor_Curve(edge)
            a, b = c.FirstParameter(), c.LastParameter()
            g = GProp_GProps()
            brepgprop.LinearProperties(edge, g)
            length[j] = g.Mass()
            p, d = gp_Pnt(), gp_Vec()
            c.D1(0.5 * (a + b), p, d)
            mid[j], tmid[j] = p.Coord(), d.Coord()
            for s, t in enumerate((a, b)):
                p, d = gp_Pnt(), gp_Vec()
                c.D1(t, p, d)
                vec = np.array(d.Coord())
                nrm = np.linalg.norm(vec)
                tang[j, s] = vec / nrm if nrm > 0 else 0.0
            v0, v1 = topexp.FirstVertex(edge, False), topexp.LastVertex(edge, False)
            ev[j] = (vindex.FindIndex(v0) - 1, vindex.FindIndex(v1) - 1)
        for k in range(nf):  # perimeter: every edge of the face once
            seen = set()
            ex = TopExp_Explorer(faces[k], TopAbs_EDGE)
            while ex.More():
                j = idx._maps["E"].FindIndex(ex.Current()) - 1
                if j >= 0 and j not in seen:
                    seen.add(j)
                    perim[k] += length[j]
                    reversed_in[(j, k)] = ex.Current().Orientation() == TopAbs_REVERSED
                ex.Next()
        angle = np.full(ne, np.nan)
        convex = np.zeros(ne, np.int8)
        seam = np.zeros(ne, bool)
        for j, fs in enumerate(idx.edge_faces):
            if len(fs) == 1 and idx.flags.get((j, fs[0])) is not None:
                seam[j] = idx.flags[(j, fs[0])].seam
            if len(fs) != 2:
                continue
            f0, f1 = fs
            if not np.isnan(plane_n[f0, 0]) and not np.isnan(plane_n[f1, 0]):
                cosv = float(np.clip(plane_n[f0] @ plane_n[f1], -1.0, 1.0))
                angle[j] = np.degrees(np.arccos(cosv))
                convex[j] = _vexity(tmid[j], reversed_in.get((j, f0)), plane_n[f0], plane_n[f1])
                continue
            edge = idx.edge(idx.edges[j])
            worst = 0.0
            c0 = BRepAdaptor_Curve2d(edge, faces[f0])
            c1 = BRepAdaptor_Curve2d(edge, faces[f1])
            for s in SAMPLES:
                ns = []
                for f, c2 in ((f0, c0), (f1, c1)):
                    if not np.isnan(plane_n[f, 0]):
                        ns.append(plane_n[f])
                        continue
                    t = c2.FirstParameter() + s * (c2.LastParameter() - c2.FirstParameter())
                    uv = c2.Value(t)
                    n = _normal(faces[f], surfs[f], uv.X(), uv.Y())
                    if n is None:
                        break
                    ns.append(n)
                if len(ns) == 2:
                    cosv = float(np.clip(ns[0] @ ns[1], -1.0, 1.0))
                    worst = max(worst, float(np.degrees(np.arccos(cosv))))
                    if s == 0.5:
                        convex[j] = _vexity(tmid[j], reversed_in.get((j, f0)), ns[0], ns[1])
            angle[j] = worst
    types = tuple(idx.surface_types)
    return FaceGraph(types, area, perim, centre, tuple(idx.edge_faces), length, angle, ev, seam,
                     tang, mid, convex)  # fmt: skip


__all__ = ["FaceGraph", "face_graph"]

"""Continuity across B-Rep edges (G0, G1, G2) and a mesh-based normal-jump statistic.

For every edge shared by two different faces, ``n_samples`` cell-centred parameters
along the edge are evaluated on both faces through the edge's pcurves:

- **G0 gap**: ``|S1(uv1) - S2(uv2)|`` (distance between the two face surfaces at the
  same edge parameter; also the largest distance of each face point to the 3D edge curve);
- **G1 jump**: angle (degrees) between the two *outward* unit normals; 0 for tangent
  faces and the dihedral angle for sharp edges (a 90 degree box edge gives 90);
- **G2 jump**: ``|k1 - k2|`` in 1/mm, where ``k_i`` is the normal curvature of face
  ``i`` in the in-surface direction across the edge (``n_i x t``) and signs follow the
  outward normal, so a plane-fillet junction jumps by ``1/r``.

Seam edges (same face on both sides) and degenerated edges are skipped and counted.
The mesh-based statistic works on ``MeshGT`` face labels: for mesh edges shared by two
triangles of different B-Rep faces it reports the angle between the triangle normals
(per face pair), which for tangent faces measures the faceting, not the continuity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepLProp import BRepLProp_SLProps
from OCC.Core.gp import gp_Dir
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

from ..occ_utils import edge_map, face_map
from ..types import MeshGT
from .sampling import face_normal_at


@dataclass
class EdgeContinuity:
    edge_index: int
    faces: tuple[int, int]
    n_samples: int
    g0_gap_max_mm: float
    g0_gap_mean_mm: float
    g1_angle_max_deg: float
    g1_angle_mean_deg: float
    g2_jump_max: float
    g2_jump_mean: float
    classification: str  # "C0" (sharp), "G1" (tangent, curvature jumps), "G2"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["faces"] = list(self.faces)
        return d


@dataclass
class ContinuityReport:
    edges: list[EdgeContinuity] = field(default_factory=list)
    skipped_seam: int = 0
    skipped_degenerated: int = 0
    skipped_free: int = 0
    thresholds: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        e = self.edges
        counts = {k: sum(1 for x in e if x.classification == k) for k in ("C0", "G1", "G2")}
        return {
            "n_edges": len(e),
            "counts": counts,
            "g0_gap_max_mm": max((x.g0_gap_max_mm for x in e), default=0.0),
            "g1_angle_max_deg_over_tangent_edges": max(
                (x.g1_angle_max_deg for x in e if x.classification != "C0"), default=0.0
            ),
            "skipped": {
                "seam": self.skipped_seam,
                "degenerated": self.skipped_degenerated,
                "free": self.skipped_free,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "thresholds": self.thresholds,
            "edges": [x.to_dict() for x in self.edges],
        }


def _normal_curvature_across(face, u: float, v: float, tangent: np.ndarray) -> float:
    """Normal curvature of ``face`` at (u, v) along the in-surface direction across an edge."""
    adaptor = BRepAdaptor_Surface(face)
    props = BRepLProp_SLProps(adaptor, u, v, 2, 1e-9)
    if not (props.IsNormalDefined() and props.IsCurvatureDefined()):
        return float("nan")
    sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
    n = np.array(props.Normal().Coord())
    k1, k2 = props.MaxCurvature(), props.MinCurvature()
    if props.IsUmbilic():
        return sign * float(k1)
    d1, d2 = gp_Dir(), gp_Dir()
    props.CurvatureDirections(d1, d2)
    w = np.cross(n, tangent)
    nw = np.linalg.norm(w)
    if nw < 1e-14:
        return float("nan")
    w /= nw
    c, s = float(np.dot(w, d1.Coord())), float(np.dot(w, d2.Coord()))
    return sign * float(k1 * c * c + k2 * s * s)


def edge_continuity(
    shape: TopoDS_Shape,
    *,
    n_samples: int = 11,
    g1_tol_deg: float = 0.01,
    g2_tol: float = 1e-3,
) -> ContinuityReport:
    """G0/G1/G2 statistics for every edge shared by two different faces."""
    faces = face_map(shape)
    edges = edge_map(shape)
    anc = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, anc)
    report = ContinuityReport(thresholds={"g1_tol_deg": g1_tol_deg, "g2_tol_per_mm": g2_tol})
    fracs = (np.arange(n_samples) + 0.5) / n_samples
    for ei in range(1, edges.Size() + 1):
        edge = topods.Edge(edges.FindKey(ei))
        if BRep_Tool.Degenerated(edge):
            report.skipped_degenerated += 1
            continue
        adj: list = []
        for f in anc.FindFromKey(edge):
            if not any(f.IsSame(g) for g in adj):
                adj.append(f)
        if len(adj) == 1:
            if BRep_Tool.IsClosed(edge, topods.Face(adj[0])):
                report.skipped_seam += 1
            else:
                report.skipped_free += 1
            continue
        if len(adj) != 2:
            report.skipped_free += 1
            continue
        f1, f2 = topods.Face(adj[0]), topods.Face(adj[1])
        curve = BRepAdaptor_Curve(edge)
        t0, t1 = curve.FirstParameter(), curve.LastParameter()
        pc = []
        for f in (f1, f2):
            c2d, a, b = BRep_Tool.CurveOnSurface(edge, f)
            pc.append((c2d, a, b, BRepAdaptor_Surface(f)))
        gap, ang, dk = [], [], []
        for fr in fracs:
            t = t0 + fr * (t1 - t0)
            p_edge = np.array(curve.Value(t).Coord())
            tangent = np.array(curve.DN(t, 1).Coord())
            tangent /= max(np.linalg.norm(tangent), 1e-300)
            pts, nrm, kap = [], [], []
            for (c2d, a, b, ad), f in zip(pc, (f1, f2), strict=True):
                uv = c2d.Value(a + fr * (b - a))
                u, v = uv.X(), uv.Y()
                pts.append(np.array(ad.Value(u, v).Coord()))
                nrm.append(face_normal_at(f, u, v))
                kap.append(_normal_curvature_across(f, u, v, tangent))
            gap.append(
                max(np.linalg.norm(pts[0] - pts[1]), *(np.linalg.norm(q - p_edge) for q in pts))
            )
            ang.append(np.degrees(np.arccos(np.clip(float(np.dot(nrm[0], nrm[1])), -1.0, 1.0))))
            dk.append(abs(kap[0] - kap[1]))
        dk_arr = np.array(dk)
        g2max = float(np.nanmax(dk_arr)) if np.isfinite(dk_arr).any() else float("nan")
        g2mean = float(np.nanmean(dk_arr)) if np.isfinite(dk_arr).any() else float("nan")
        amax = float(np.max(ang))
        if amax > g1_tol_deg:
            cls = "C0"
        elif not np.isfinite(g2max) or g2max > g2_tol:
            cls = "G1"
        else:
            cls = "G2"
        report.edges.append(
            EdgeContinuity(
                ei,
                (faces.FindIndex(f1), faces.FindIndex(f2)),
                n_samples,
                float(np.max(gap)),
                float(np.mean(gap)),
                amax,
                float(np.mean(ang)),
                g2max,
                g2mean,
                cls,
            )
        )
    return report


def mesh_normal_jump(mesh: MeshGT) -> dict[str, dict[str, float]]:
    """Angle between triangle normals across mesh edges between different B-Rep faces.

    Keys are ``"fa-fb"`` (1-based face ids, ``fa < fb``); values hold the edge count and
    the max / mean / median angle in degrees. Needs welded vertices (as
    ``occ_utils.tessellate`` produces) and consistently oriented triangles.
    """
    tri = mesh.triangles
    v = mesh.vertices
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    he = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    owner = np.tile(np.arange(len(tri)), 3)
    key = np.sort(he, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    inv_s, own_s = inv[order], owner[order]
    pairs = np.nonzero(cnt[inv_s] == 2)[0][::2]  # edges used by exactly two triangles
    ta, tb = own_s[pairs], own_s[pairs + 1]
    fa, fb = mesh.face_ids[ta], mesh.face_ids[tb]
    cross = fa != fb
    ta, tb, fa, fb = ta[cross], tb[cross], fa[cross], fb[cross]
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n[ta], n[tb]), -1.0, 1.0)))
    out: dict[str, dict[str, float]] = {}
    lo, hi = np.minimum(fa, fb), np.maximum(fa, fb)
    for a, b in sorted({(int(x), int(y)) for x, y in zip(lo, hi, strict=True)}):
        sel = (lo == a) & (hi == b)
        out[f"{a}-{b}"] = {
            "n_mesh_edges": int(sel.sum()),
            "max_deg": float(ang[sel].max()),
            "mean_deg": float(ang[sel].mean()),
            "median_deg": float(np.median(ang[sel])),
        }
    return out

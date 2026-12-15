"""Exact per-mesh-edge classes from the B-Rep ground truth of a synthetic part.

Classes: 0 interior (both triangles from one face), 1 sharp (faces meet with measured C0),
2 tangent (faces meet with measured G1), -1 excluded (no B-Rep edge found between the faces).
The B-Rep continuity is the generator's *measured* value (normals at 9 points per edge),
never the kernel's encoded flag.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.TopoDS import topods
from rsbench import occ_utils as ou
from scipy.spatial import cKDTree

INTERIOR, SHARP, TANGENT, EXCLUDED = 0, 1, 2, -1
CLASS_NAMES = {INTERIOR: "interior", SHARP: "sharp", TANGENT: "tangent"}


def _sample_edge(shape_edge, n: int = 256) -> np.ndarray:
    c = BRepAdaptor_Curve(shape_edge)
    u0, u1 = c.FirstParameter(), c.LastParameter()
    pts = []
    for u in np.linspace(u0, u1, n):
        p = c.Value(float(u))
        pts.append((p.X(), p.Y(), p.Z()))
    return np.array(pts)


def _pair_table(part):
    """(fa, fb) -> list of (edge_index, class, dihedral, min_angle, max_angle)."""
    table: dict[tuple[int, int], list] = {}
    for e, det in zip(part.gt.edges, part.edge_details, strict=True):
        if len(e.faces) != 2 or e.continuity not in ("C0", "G1"):
            continue
        a, b = sorted(e.faces)
        cls = SHARP if e.continuity == "C0" else TANGENT
        table.setdefault((a, b), []).append(
            (
                e.index,
                cls,
                e.dihedral_deg,
                det.get("min_normal_angle_deg"),
                det.get("max_normal_angle_deg"),
            )
        )
    return table


def fillet_facets_across(part, mesh) -> dict[int, int]:
    """Number of facets across each fillet face (cylinder u-rows, torus v-rows); exact params."""
    out: dict[int, int] = {}
    for f in part.gt.faces:
        if f.role != "fillet" or f.surface_type not in ("cylinder", "torus"):
            continue
        tri = mesh.triangles[mesh.face_ids == f.index]
        if len(tri) == 0:
            continue
        pts = mesh.vertices[np.unique(tri)]
        p = f.params
        ax = np.asarray(p["axis"], float)
        ax /= np.linalg.norm(ax)
        if f.surface_type == "cylinder":
            q = pts - np.asarray(p["origin"], float)
            e1 = np.cross(ax, [1.0, 0.0, 0.0])
            if np.linalg.norm(e1) < 0.1:
                e1 = np.cross(ax, [0.0, 1.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(ax, e1)
            ang = np.arctan2(q @ e2, q @ e1)
        else:
            q = pts - np.asarray(p["center"], float)
            z = q @ ax
            rho_vec = q - np.outer(z, ax)
            rho = np.linalg.norm(rho_vec, axis=1)
            ang = np.arctan2(z, rho - p["major_radius"])
        mean = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
        d = np.sort(np.angle(np.exp(1j * (ang - mean))))
        rows = 1 + int((np.diff(d) > 1e-4).sum())
        out[f.index] = max(rows - 1, 1)
    return out


def edge_ground_truth(part, mesh, table) -> dict[str, np.ndarray]:
    """Per mesh edge: class, B-Rep dihedral (deg), min dihedral, facets across, faces."""
    fa = mesh.face_ids[table.tri[:, 0]]
    fb = mesh.face_ids[table.tri[:, 1]]
    n = table.n_edges
    cls = np.full(n, EXCLUDED, dtype=np.int8)
    dih = np.full(n, np.nan)
    dmin = np.full(n, np.nan)
    same = fa == fb
    cls[same] = INTERIOR
    pairs = _pair_table(part)
    lo, hi = np.minimum(fa, fb), np.maximum(fa, fb)
    diff_idx = np.nonzero(~same)[0]
    shape_edges = None
    keys = lo[diff_idx] * 100000 + hi[diff_idx]
    for key in np.unique(keys):
        sel = diff_idx[keys == key]
        a, b = int(key // 100000), int(key % 100000)
        recs = pairs.get((a, b))
        if not recs:
            continue
        classes = {r[1] for r in recs}
        if len(classes) == 1 and len(recs) == 1:
            r = recs[0]
            cls[sel] = r[1]
            dih[sel] = r[2]
            dmin[sel] = r[3] if r[3] is not None else np.nan
            continue
        if len(classes) == 1:
            cls[sel] = recs[0][1]
            dih[sel] = np.nanmean([r[2] for r in recs if r[2] is not None] or [np.nan])
            continue
        # mixed continuity between the same face pair: nearest sampled B-Rep edge decides
        if shape_edges is None:
            em = ou.edge_map(part.shape)
            shape_edges = em
        pts, owner = [], []
        for k, r in enumerate(recs):
            s = _sample_edge(topods.Edge(shape_edges.FindKey(r[0])))
            pts.append(s)
            owner.append(np.full(len(s), k))
        tree = cKDTree(np.concatenate(pts))
        _, nn = tree.query(table.midpoint[sel])
        which = np.concatenate(owner)[nn]
        for k, r in enumerate(recs):
            m = sel[which == k]
            cls[m] = r[1]
            dih[m] = r[2] if r[2] is not None else np.nan
            dmin[m] = r[3] if r[3] is not None else np.nan
    across = np.full(n, np.nan)
    fill = fillet_facets_across(part, mesh)
    for fi, k in fill.items():
        sel = (fa == fi) | (fb == fi)
        across[sel & (cls != SHARP)] = k
    return {
        "cls": cls,
        "dihedral_deg": dih,
        "dihedral_min_deg": dmin,
        "facets_across": across,
        "face_a": fa,
        "face_b": fb,
    }

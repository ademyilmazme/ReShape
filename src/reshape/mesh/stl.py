"""STL input of Mode 2 (deformed geometry as a triangle mesh): reading, coordinate quantisation
and an estimate of the faceting (chordal) error, which bounds how closely a smooth B-Rep can
match the facets and therefore enters the floor."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from .bodies import count_bodies

SHARP_RAD = np.radians(15.0)  # dihedral angles above this are feature edges, not curvature


@dataclass(frozen=True, slots=True)
class StlMesh:
    vertices: np.ndarray  # (n, 3) float64, mm, duplicate vertices merged
    triangles: np.ndarray  # (m, 3) int64
    normals: np.ndarray  # (m, 3) unit triangle normals
    name: str
    sha256: str
    size_bytes: int
    binary: bool
    quantisation_mm: float  # largest float32 rounding of a coordinate (binary STL), else 0
    sagitta_mm: float  # estimated chordal error of the faceting (feature edges excluded)
    watertight: bool = False  # every edge shared by exactly two triangles
    winding_consistent: bool = False
    n_bodies: int = 1  # separate bodies of a closed mesh (``bodies``)
    flipped: bool = False  # triangles reversed so that the enclosed volume is positive
    facet_sag: np.ndarray | None = None  # (m,) per-facet chordal estimate (1.1)
    vertex_normals: np.ndarray | None = None  # (n, 3) area-weighted unit normals (1.1)
    feature_points: np.ndarray | None = None  # (k, 3) points along feature edges (1.1)

    @property
    def n_triangles(self) -> int:
        return len(self.triangles)

    def summary(self) -> dict:
        return {"file": self.name, "sha256": self.sha256, "size_bytes": self.size_bytes,
                "binary": self.binary, "n_vertices": int(len(self.vertices)),
                "n_triangles": int(self.n_triangles), "quantisation_mm": self.quantisation_mm,
                "watertight": self.watertight, "winding_consistent": self.winding_consistent,
                "n_bodies": self.n_bodies,
                "flipped_to_outward": self.flipped,
                "sagitta_estimate_mm": self.sagitta_mm,
                "sagitta_method": "99.5th percentile over adjacent facets (0 < dihedral < 15 "
                                  "deg) of d_perp * angle / 8 (estimated)",
                "sagitta_max_mm": (float(self.facet_sag.max()) if self.facet_sag is not None
                                   and len(self.facet_sag) else None)}  # fmt: skip


def _is_binary(data: bytes) -> bool:
    if len(data) < 84:
        return False
    n = int.from_bytes(data[80:84], "little")
    return len(data) == 84 + 50 * n


def _adjacent_sagitta(m: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """Per adjacent facet pair below ``SHARP_RAD``: the pair and ``d_perp * angle / 8``."""
    ang = m.face_adjacency_angles
    keep = ang < SHARP_RAD
    fa = m.face_adjacency[keep]
    e = m.vertices[m.face_adjacency_edges[keep]]
    t = e[:, 1] - e[:, 0]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
    d = m.triangles_center[fa[:, 1]] - m.triangles_center[fa[:, 0]]
    d_perp = np.linalg.norm(d - (d * t).sum(1, keepdims=True) * t, axis=1)
    return fa, d_perp * ang[keep] / 8.0


def facet_sagitta(m: trimesh.Trimesh) -> np.ndarray:
    """Per facet (1.1): the largest chordal estimate over its smooth adjacencies (0 when it has
    none): how far the surface the facet approximates may bulge away from it."""
    out = np.zeros(len(m.faces))
    if len(m.face_adjacency):
        fa, s = _adjacent_sagitta(m)
        np.maximum.at(out, fa[:, 0], s)
        np.maximum.at(out, fa[:, 1], s)
    return out


FEATURE_RAD = np.radians(30.0)  # dihedral angle of a mesh feature edge (Mode 2 edge anchors)


def feature_points(m: trimesh.Trimesh, spacing: float) -> np.ndarray:
    """Points every ``spacing`` along the mesh edges whose dihedral angle exceeds
    ``FEATURE_RAD`` (sharp edges of the deformed part)."""
    if not len(m.face_adjacency):
        return np.zeros((0, 3))
    e = m.vertices[m.face_adjacency_edges[m.face_adjacency_angles > FEATURE_RAD]]
    if not len(e):
        return np.zeros((0, 3))
    n = np.maximum(1, np.ceil(np.linalg.norm(e[:, 1] - e[:, 0], axis=1) / spacing)).astype(int)
    t = np.concatenate([np.linspace(0.0, 1.0, k + 1) for k in n])
    a = np.repeat(e[:, 0], n + 1, axis=0)
    b = np.repeat(e[:, 1], n + 1, axis=0)
    return a + t[:, None] * (b - a)


def _sagitta(m: trimesh.Trimesh) -> float:
    """Estimated chordal error: for adjacent facets at a small dihedral angle the surface they
    approximate bends by about that angle over their centroid distance across the shared edge,
    which gives a sagitta of ``d_perp * angle / 8``."""
    if len(m.face_adjacency) == 0:
        return 0.0
    ang = m.face_adjacency_angles
    keep = ang < SHARP_RAD
    if not keep.any():
        return 0.0
    fa = m.face_adjacency[keep]
    e = m.vertices[m.face_adjacency_edges[keep]]
    t = e[:, 1] - e[:, 0]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
    d = m.triangles_center[fa[:, 1]] - m.triangles_center[fa[:, 0]]
    d_perp = np.linalg.norm(d - (d * t).sum(1, keepdims=True) * t, axis=1)
    s = d_perp * ang[keep] / 8.0
    s = s[ang[keep] > 1e-9]
    # a high percentile, not the maximum: a few shallow creases between large facets are
    # feature edges, not curvature, and would otherwise dominate the estimate
    return float(np.percentile(s, 99.5)) if len(s) else 0.0


def mesh_sagitta(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """``StlMesh.sagitta_mm`` of a mesh held as arrays (as ``read_stl`` returns them): the same
    estimate for a mesh that is no longer a file (the Retopology workspace's network)."""
    m = trimesh.Trimesh(np.asarray(vertices, float), np.asarray(triangles, np.int64),
                        process=False)  # fmt: skip
    return _sagitta(m)


def read_stl(path: str | Path, unit_factor: float = 1.0) -> StlMesh:
    """Read an ASCII or binary STL (coordinates times ``unit_factor`` give mm)."""
    path = Path(path)
    data = path.read_bytes()
    m = trimesh.load(path, file_type="stl", force="mesh", process=True)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"{path.name}: no triangles")
    if unit_factor != 1.0:
        m.apply_scale(unit_factor)
    binary = _is_binary(data)
    # zero-area triangles (a tessellated sphere pole) and duplicates are not surface: drop them
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    watertight, winding = bool(m.is_watertight), bool(m.is_winding_consistent)
    flipped = False
    if watertight and winding and m.volume < 0:
        m.invert()
        flipped = True
    v = np.asarray(m.vertices, float)
    quant = float(np.abs(v).max() * 2.0**-24) if binary else 0.0
    return StlMesh(
        vertices=v,
        triangles=np.asarray(m.faces, np.int64),
        normals=np.asarray(m.face_normals, float),
        name=path.name,
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        binary=binary,
        quantisation_mm=quant,
        sagitta_mm=_sagitta(m),
        watertight=watertight,
        winding_consistent=winding,
        n_bodies=count_bodies(m) if watertight and winding else 1,
        flipped=flipped,
        facet_sag=facet_sagitta(m),
        vertex_normals=np.asarray(m.vertex_normals, float),
        feature_points=feature_points(m, max(float(np.median(m.edges_unique_length)) / 4, 1e-3)),
    )


SMALL_EXTENT_MM = 1.0  # a mesh smaller than this across is suspected to be in other units


def extent_issue(stl: StlMesh, stage: str = "read_mesh"):
    """``UNITS.MESH_EXTENT_SMALL`` when the mesh's bounding-box diagonal is below
    ``SMALL_EXTENT_MM`` (in mm, after the unit factor); else ``None``. Nothing is converted."""
    from ..core.issues import Issue, Severity

    v = stl.vertices
    diag = float(np.linalg.norm(v.max(0) - v.min(0))) if len(v) else 0.0
    if diag >= SMALL_EXTENT_MM:
        return None
    return Issue(
        "UNITS.MESH_EXTENT_SMALL", Severity.WARNING, stage,
        f"the mesh is {diag:.3g} mm across: if the STL is in metres (Ansys Mechanical and other "
        "SI tools), declare the unit factor 1000", measured=diag, limit=SMALL_EXTENT_MM, unit="mm",
    )  # fmt: skip


__all__ = [
    "SMALL_EXTENT_MM",
    "StlMesh",
    "extent_issue",
    "facet_sagitta",
    "feature_points",
    "mesh_sagitta",
    "read_stl",
]

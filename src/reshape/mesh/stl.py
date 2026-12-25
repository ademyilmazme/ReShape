"""STL input of Mode 2 (deformed geometry as a triangle mesh): reading, coordinate quantisation
and an estimate of the faceting (chordal) error, which bounds how closely a smooth B-Rep can
match the facets and therefore enters the floor."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from .bodies import count_bodies

SHARP_RAD = np.radians(15.0)  # dihedral angles above this are feature edges, not curvature

#: Length units an STL header may state, and their factors to mm.
UNIT_FACTORS = {"um": 1e-3, "mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8}
_UNIT_NAMES = {
    "um": "um", "micron": "um", "microns": "um", "micrometer": "um", "micrometre": "um",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "in": "in", "inch": "in", "inches": "in", "ft": "ft", "foot": "ft", "feet": "ft",
}  # fmt: skip
#: What is stated, up to where it ends; and the word after it, if one follows.
_UNIT_TEXT = re.compile(
    rb"\bunits?\s*[=:]\s*[\"']?\s*([A-Za-z]+)(?=[\s\0\"'<>()\[\],;.]|$)[\s\0]*(\w*)", re.IGNORECASE
)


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
    stated_unit: str | None = None  # the unit the file's header states (key of UNIT_FACTORS)

    @property
    def n_triangles(self) -> int:
        return len(self.triangles)

    def summary(self) -> dict:
        return {"file": self.name, "sha256": self.sha256, "size_bytes": self.size_bytes,
                "binary": self.binary, "n_vertices": int(len(self.vertices)),
                "n_triangles": int(self.n_triangles), "quantisation_mm": self.quantisation_mm,
                "watertight": self.watertight, "winding_consistent": self.winding_consistent,
                "n_bodies": self.n_bodies, "stated_unit": self.stated_unit,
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


def stated_unit(data: bytes, binary: bool) -> str | None:
    """The length unit an STL's header states (``Design1<stl unit=MM>``, as Ansys SpaceClaim and
    Discovery write it), as a key of ``UNIT_FACTORS``; ``None`` when it states none, as most
    files. Only an explicit ``unit = ...`` counts: a name (``Unit: M12 Flange``, ``Unit: In Line
    Pump``) or a size is no statement, nor is a word that the end of the header may cut off."""
    size = 80 if binary else 200
    found = _UNIT_TEXT.search(data[:size].split(b"\n", 1)[0] if not binary else data[:size])
    if not found or found.end(1) == size:
        return None
    name, more = (word.decode("ascii").lower() for word in found.groups())
    if more and len(name) <= 2 and name != "mm":
        return None  # the short words begin names too
    return _UNIT_NAMES.get(name)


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
        stated_unit=stated_unit(data, binary),
    )


SMALL_EXTENT_MM = 1.0  # a mesh smaller than this across is suspected to be in other units
LARGE_EXTENT_MM = 1e5  # so is one larger than 100 m


def unit_issues(stl: StlMesh, unit_factor: float = 1.0, stage: str = "read_mesh") -> list:
    """Warnings about the mesh's length unit (``unit_factor``: the declared factor to mm, already
    applied to ``stl``): ``UNITS.DECLARED_MISMATCH`` when the file's header states another unit,
    else ``UNITS.MESH_EXTENT_SMALL`` or ``UNITS.MESH_EXTENT_LARGE`` when the mesh is less than
    ``SMALL_EXTENT_MM`` or more than ``LARGE_EXTENT_MM`` across. Nothing is converted."""
    from ..core.issues import Issue, Severity

    v = stl.vertices
    diag = float(np.linalg.norm(v.max(0) - v.min(0))) if len(v) else 0.0
    stated = UNIT_FACTORS.get(stl.stated_unit or "")
    if stated is not None and abs(stated - unit_factor) > 1e-9 * stated:
        return [Issue(
            "UNITS.DECLARED_MISMATCH", Severity.WARNING, stage,
            f"the STL header states the unit {stl.stated_unit} (factor {stated:g} to mm), but the "
            f"factor {unit_factor:g} was used: the mesh is {diag:.3g} mm across",
            measured=float(unit_factor), limit=stated)]  # fmt: skip
    if diag < SMALL_EXTENT_MM:
        return [Issue(
            "UNITS.MESH_EXTENT_SMALL", Severity.WARNING, stage,
            f"the mesh is {diag:.3g} mm across: if the STL is in metres (Ansys Mechanical and "
            "other SI tools), declare the unit factor 1000",
            measured=diag, limit=SMALL_EXTENT_MM, unit="mm")]  # fmt: skip
    if diag > LARGE_EXTENT_MM:
        return [Issue(
            "UNITS.MESH_EXTENT_LARGE", Severity.WARNING, stage,
            f"the mesh is {diag / 1000:.4g} m across with the unit factor {unit_factor:g}: if the "
            "STL is in mm, use the unit factor 1",
            measured=diag, limit=LARGE_EXTENT_MM, unit="mm")]  # fmt: skip
    return []


__all__ = [
    "LARGE_EXTENT_MM",
    "SMALL_EXTENT_MM",
    "UNIT_FACTORS",
    "StlMesh",
    "facet_sagitta",
    "feature_points",
    "mesh_sagitta",
    "read_stl",
    "stated_unit",
    "unit_issues",
]

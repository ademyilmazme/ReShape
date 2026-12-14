"""Part generation, ground-truth assembly and file output."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopoDS import TopoDS_Shape

from .. import occ_utils as ou
from ..manifest import (
    DATA_ROOT,
    MANIFEST_ROOT,
    sha256_file,
    split_of,
    stable_fraction,
    write_manifest,
)
from ..types import FeatureGT, MeshGT, PartGT
from .families import FAMILIES, Built
from .groundtruth import build_edges, build_faces

GENERATOR_VERSION = "1.0"
FAR_OFFSET_MM = 1.0e4
SYNTH_ROOT = DATA_ROOT / "synthetic"

# name -> (linear deflection mm, angular deflection rad, relative)
DEFAULT_VARIANTS: dict[str, tuple[float, float, bool]] = {
    "coarse": (0.1, 0.5, False),
    "medium": (0.02, 0.3, False),
    "fine": (0.005, 0.1, False),
    "rel_medium": (0.001, 0.3, True),
}
# the far-from-origin variant re-uses this tessellation, translated in float64
FAR_BASE = "medium"
FAR_NAME = "far"


def exact_volume(shape: TopoDS_Shape, eps: float = 1e-10) -> float:
    """Volume by adaptive Gauss integration (default GProp order is ~1e-6 for B-splines)."""
    props = GProp_GProps()
    brepgprop.VolumeProperties(shape, props, eps, False, False)
    return props.Mass()


def exact_area(shape: TopoDS_Shape, eps: float = 1e-10) -> float:
    props = GProp_GProps()
    brepgprop.SurfaceProperties(shape, props, eps, False)
    return props.Mass()


@dataclass
class Part:
    gt: PartGT
    shape: TopoDS_Shape
    edge_details: list[dict[str, Any]]
    expected_volume: float | None
    notes: list[str] = field(default_factory=list)


def part_seed(family: str, index: int, base_seed: int = 0) -> int:
    return int(stable_fraction(f"{family}:{index}:{base_seed}", "reshape-synth-seed") * 2**31)


def part_id_of(family: str, index: int, base_seed: int = 0) -> str:
    return f"{family}_{index:03d}_s{part_seed(family, index, base_seed)}"


def generate_part(family: str, index: int, base_seed: int = 0) -> Part:
    """Build one part and extract its exact ground truth. Deterministic in the arguments."""
    seed = part_seed(family, index, base_seed)
    built: Built = FAMILIES[family](index, np.random.default_rng(seed))
    m = built.model
    shape = m.shape
    pid = part_id_of(family, index, base_seed)
    faces = build_faces(shape, m.face_roles(), m.face_features())
    edges, details = build_edges(shape)
    features = [
        FeatureGT(rec.feature_id, rec.kind, rec.params, m.group_indices(rec.group))
        for rec in m.features
    ]
    # faces not created by any feature belong to the base body (stock / initial solid)
    base = tuple(f.index for f in faces if f.feature_id is None)
    if base:
        for f in faces:
            if f.feature_id is None:
                f.feature_id = "base_body"
        features.insert(0, FeatureGT("base_body", "base", {}, base))
    lo, hi = ou.bounding_box(shape)
    gt = PartGT(
        part_id=pid,
        family=family,
        params=built.params,
        faces=faces,
        edges=edges,
        features=features,
        volume_mm3=exact_volume(shape),
        area_mm2=exact_area(shape),
        bbox_min=tuple(float(x) for x in lo),
        bbox_max=tuple(float(x) for x in hi),
        seed=seed,
        notes=list(built.notes),
    )
    return Part(gt, shape, details, built.expected_volume, list(built.notes))


def face_signature(shape: TopoDS_Shape) -> list[tuple[str, float]]:
    from OCC.Core.TopoDS import topods

    fm = ou.face_map(shape)
    sig = []
    for i in range(1, fm.Size() + 1):
        f = topods.Face(fm.FindKey(i))
        props = GProp_GProps()
        brepgprop.SurfaceProperties(f, props)
        sig.append((ou.surface_type(f), props.Mass()))
    return sig


def step_roundtrip_ok(shape: TopoDS_Shape, path: Path) -> bool:
    """True if the face order (area per index, type up to torus/revolution) survives STEP."""
    a, b = face_signature(shape), face_signature(ou.read_step(path))
    return len(a) == len(b) and all(
        (x[0] == y[0] or {x[0], y[0]} == {"torus", "revolution"})
        and abs(x[1] - y[1]) <= 1e-6 * max(1.0, x[1])
        for x, y in zip(a, b, strict=True)
    )


def part_to_json(part: Part) -> dict[str, Any]:
    doc = asdict(part.gt)
    doc["split"] = split_of(part.gt.part_id)
    doc["valid"] = ou.is_valid(part.shape)
    doc["expected_volume_mm3"] = part.expected_volume
    doc["edge_details"] = part.edge_details
    doc["generator_version"] = GENERATOR_VERSION
    doc["conventions"] = {
        "face_index": "1-based, occ_utils.face_map order of part.step as read by read_step",
        "normals": "outward",
        "dihedral_deg": "angle between outward face normals at the edge midpoint (0 = tangent)",
        "continuity": "measured from normals along the edge; G2 is not measured",
    }
    return doc


def _fix_step_timestamp(path: Path) -> None:
    """Reset the STEP timestamp and product counter so bytes and checksum are reproducible."""
    data = path.read_bytes()
    pattern = rb"'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d'"
    data = re.sub(pattern, b"'2000-01-01T00:00:00'", data, count=1)
    # OCCT numbers the product names per process ("... translator 8.0 7"); reset the counter
    data = re.sub(rb"(STEP translator \d+\.\d+) \d+'", rb"\1 1'", data)
    path.write_bytes(data)


def _write_mesh(mesh: MeshGT, out: Path, name: str, offset: np.ndarray | None = None) -> list[str]:
    verts = mesh.vertices if offset is None else mesh.vertices + offset
    stl, npz = out / f"mesh_{name}.stl", out / f"mesh_{name}.npz"
    ou.write_stl_binary(mesh, stl, vertices=verts)
    np.savez_compressed(
        npz,
        vertices=verts,
        triangles=mesh.triangles.astype(np.int32),
        face_ids=mesh.face_ids.astype(np.int32),
        linear_deflection_mm=mesh.linear_deflection_mm,
        angular_deflection_rad=mesh.angular_deflection_rad,
        relative=mesh.relative,
        offset=np.zeros(3) if offset is None else offset,
    )
    return [stl.name, npz.name]


def write_part(
    part: Part,
    root: Path = SYNTH_ROOT,
    variants: dict[str, tuple[float, float, bool]] | None = None,
    far: bool = True,
) -> dict[str, Any]:
    """Write ``part.step``, ``gt.json`` and mesh variants; return a manifest record."""
    variants = DEFAULT_VARIANTS if variants is None else variants
    out = root / part.gt.part_id
    out.mkdir(parents=True, exist_ok=True)
    ou.write_step(part.shape, out / "part.step")
    _fix_step_timestamp(out / "part.step")
    (out / "gt.json").write_text(json.dumps(part_to_json(part), indent=1, default=_np_default))
    mesh_files: dict[str, Any] = {}
    medium: MeshGT | None = None
    for name, (lin, ang, rel) in variants.items():
        mesh = ou.tessellate(part.shape, lin, ang, relative=rel)
        _write_mesh(mesh, out, name)
        mesh_files[name] = {
            "linear_deflection": lin,
            "angular_deflection_rad": ang,
            "relative": rel,
            "n_triangles": int(len(mesh.triangles)),
        }
        if name == FAR_BASE:
            medium = mesh
    if far:
        base = medium
        if base is None:
            lin, ang, rel = DEFAULT_VARIANTS[FAR_BASE]
            base = ou.tessellate(part.shape, lin, ang, relative=rel)
        _write_mesh(base, out, FAR_NAME, np.full(3, FAR_OFFSET_MM))
        mesh_files[FAR_NAME] = {"offset_mm": [FAR_OFFSET_MM] * 3, "base": FAR_BASE}
    gt = part.gt
    return {
        "step_roundtrip_ok": step_roundtrip_ok(part.shape, out / "part.step"),
        "part_id": gt.part_id,
        "family": gt.family,
        "params": gt.params
        if len(json.dumps(gt.params, default=_np_default)) < 400
        else "see gt.json",
        "seed": gt.seed,
        "split": split_of(gt.part_id),
        "n_faces": len(gt.faces),
        "n_edges": len(gt.edges),
        "volume_mm3": gt.volume_mm3,
        "area_mm2": gt.area_mm2,
        "expected_volume_mm3": part.expected_volume,
        "step_sha256": sha256_file(out / "part.step"),
        "meshes": mesh_files,
    }


def _np_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def generate_catalogue(
    per_family: int = 3,
    families: list[str] | None = None,
    variants: dict[str, tuple[float, float, bool]] | None = None,
    out: Path = SYNTH_ROOT,
    base_seed: int = 0,
    manifest_path: Path | None = None,
    log=print,
) -> dict[str, Any]:
    """Generate the catalogue and write its manifest. Failures are recorded, not raised."""
    names = families or list(FAMILIES)
    records, failures, timings = [], [], {}
    for fam in names:
        t0 = time.perf_counter()
        for i in range(per_family):
            try:
                part = generate_part(fam, i, base_seed)
                if not ou.is_valid(part.shape):
                    raise RuntimeError("BRepCheck reports an invalid shape")
                records.append(write_part(part, out, variants))
            except Exception as exc:  # noqa: BLE001 - report every failure and go on
                failures.append(
                    {"family": fam, "index": i, "error": f"{type(exc).__name__}: {exc}"}
                )
                log(f"FAILED {fam} {i}: {exc}")
        timings[fam] = round(time.perf_counter() - t0, 2)
        log(f"{fam}: {per_family} parts in {timings[fam]} s")
    payload = {
        "generator_version": GENERATOR_VERSION,
        "per_family": per_family,
        "base_seed": base_seed,
        "families": names,
        "variants": {k: list(v) for k, v in (variants or DEFAULT_VARIANTS).items()},
        "far_offset_mm": FAR_OFFSET_MM,
        "n_parts": len(records),
        "failures": failures,
        "timings_s": timings,
        "parts": records,
    }
    write_manifest(manifest_path or MANIFEST_ROOT / "synthetic_catalogue.json", payload)
    return payload

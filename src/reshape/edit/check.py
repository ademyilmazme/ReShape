"""Check Geometry of the CAD repair workspace (report 31): the edited solid checked again, each
finding with the faces or edges it concerns (for highlighting).

- **validity**: ``BRepCheck_Analyzer`` with the faulty entities; one solid per body;
- **closure**: free (open) and non-manifold edges (``kernel.checks.closure_report``);
- **small faces** and **short edges** below the tolerance; the largest entity tolerance;
- **self-intersection**: S4 as Mode 1 checks a solid without a reference
  (``recon.reconstruct.solid_checks``: planar polygonal faces decided exactly, the other faces
  by the time-capped frozen rule, report 35), on request;
- **deviation from the run's target mesh** (Modes 1 and 2), as Mode 1 measures it: the mesh
  vertices to the B-Rep exactly, area samples of the B-Rep to the mesh exactly, and the share of
  points above the tolerance.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..kernel.checks import analyzer_report, closure_report, solid_report, tolerance_report
from ..kernel.edit_graph import FaceGraph, face_graph
from ..kernel.queries import BRepDistance
from ..kernel.sampling import area_samples
from ..kernel.shapes import ShapeHandle
from ..mesh.spatial import TriangleIndex
from ..recon.reconstruct import solid_checks
from ..reference.estimate import sample_spacing
from .select import small_faces

MAX_MESH_POINTS = 20_000  # mesh vertices measured exactly (a deterministic subset beyond)


def _index_of(ids, prefix_letter: str) -> list[int]:
    return [int(e.split(":")[1][len(prefix_letter):]) - 1 for e in ids]


def target_deviation(handle: ShapeHandle, vertices: np.ndarray, triangles: np.ndarray,
                     tol_mm: float) -> dict[str, Any]:  # fmt: skip
    """Two-sided deviation of ``handle`` from a triangle mesh: largest distances both ways and
    the share of points above ``tol_mm``."""
    V = np.asarray(vertices, float)
    sel = np.linspace(0, len(V) - 1, MAX_MESH_POINTS).astype(np.int64) \
        if len(V) > MAX_MESH_POINTS else np.arange(len(V))  # fmt: skip
    d1 = BRepDistance(handle).distance(V[sel]).distance
    P, _n, _f = area_samples(handle, sample_spacing(handle))
    d2 = TriangleIndex(V, np.asarray(triangles, np.int64)).nearest(P).distance
    share = max(float((d1 > tol_mm).mean()) if len(d1) else 0.0,
                float((d2 > tol_mm).mean()) if len(d2) else 0.0)  # fmt: skip
    return {"mesh_to_cad_mm": float(d1.max(initial=0.0)),
            "cad_to_mesh_mm": float(d2.max(initial=0.0)),
            "max_mm": float(max(d1.max(initial=0.0), d2.max(initial=0.0))),
            "share_above_tolerance": share, "n_mesh_points": int(len(sel)),
            "n_cad_samples": int(len(P))}  # fmt: skip


def _reason(r: Any) -> str:
    """One S4 reason as text (a string, or a record naming the faces and how)."""
    if not isinstance(r, dict):
        return str(r)
    where = r.get("pair") or r.get("face") or r.get("faces")
    how = r.get("how") or ", ".join(r.get("notes") or ()) or "open"
    return f"faces {where}: {how}" if where is not None else how


def check_geometry(handle: ShapeHandle, tol_mm: float = 0.1, *, self_intersection: bool = True,
                   mesh: tuple[np.ndarray, np.ndarray] | None = None,
                   graph: FaceGraph | None = None) -> dict[str, Any]:  # fmt: skip
    """The findings (each ``{"check", "status", "message", "faces", "edges"}``, status ``pass``,
    ``warning``, ``fail`` or ``inconclusive``) and the solid's figures."""
    g = graph or face_graph(handle)
    out: list[dict[str, Any]] = []

    def add(check, status, message, faces=(), edges=()):
        out.append({"check": check, "status": status, "message": message,
                    "faces": [int(k) for k in faces], "edges": [int(j) for j in edges]})  # fmt: skip

    an = analyzer_report(handle)
    bad_f = [k for k in _index_of([e for e in an.statuses if ":F" in e], "F")]
    bad_e = [k for k in _index_of([e for e in an.statuses if ":E" in e], "E")]
    add("validity", "pass" if an.valid else "fail",
        "valid B-Rep" if an.valid else f"{len(an.statuses)} entities are not valid", bad_f, bad_e)
    cl = closure_report(handle)
    open_e = _index_of(cl.free_edges, "E")
    nm_e = _index_of(cl.non_manifold_edges, "E")
    add("closure", "pass" if not (open_e or nm_e) else "fail",
        "closed" if not (open_e or nm_e) else
        f"{len(open_e)} open and {len(nm_e)} non-manifold edges", (), open_e + nm_e)  # fmt: skip
    sr = solid_report(handle)
    solid_ok = sr.n_solids >= 1 and all(sr.shells_closed) and sr.volume_mm3 > 0 \
        and sr.far_point_outside and not sr.n_loose  # fmt: skip
    add("solids", "pass" if solid_ok else "fail",
        f"{sr.n_solids} solid(s), volume {sr.volume_mm3:.6g} mm^3"
        + ("" if solid_ok else f" ({sr.n_loose} loose in a cavity)" if sr.n_loose else
           " (open shell, reversed or inside out)"))
    small = small_faces(g, tol_mm)
    add("small_faces", "pass" if not small else "warning",
        f"{len(small)} faces narrower than {tol_mm:g} mm" if small else "none", small)
    short = [j for j in range(g.n_edges) if 0 < g.edge_length[j] < tol_mm]
    add("short_edges", "pass" if not short else "warning",
        f"{len(short)} edges shorter than {tol_mm:g} mm" if short else "none", (), short)
    tol = tolerance_report(handle).max_mm
    add("entity_tolerance", "pass" if tol <= 0.25 * tol_mm else "warning" if tol <= tol_mm
        else "fail", f"largest entity tolerance {tol:.3g} mm")  # fmt: skip
    if self_intersection:  # Mode 1's check of a solid without a reference (report 35: planar
        # faces exact; before, a 5 000-face faceted vane took 3 GB in 3 minutes in the frozen rule)
        s4 = next(c for c in solid_checks(handle) if c["id"] == "S4")
        why = "; ".join(_reason(r) for r in (s4["details"].get("reasons") or ())[:3])
        add("self_intersection", s4["status"],
            {"pass": "no self-intersection", "fail": "self-intersection confirmed",
             "inconclusive": "self-intersection not decided" + (f" ({why})" if why else "")
             }.get(s4["status"], s4["status"]))  # fmt: skip
    figures: dict[str, Any] = {"faces": g.n_faces, "edges": g.n_edges, "solids": sr.n_solids,
                               "volume_mm3": float(sr.volume_mm3),
                               "max_tolerance_mm": tol}  # fmt: skip
    if mesh is not None:
        dev = target_deviation(handle, mesh[0], mesh[1], tol_mm)
        figures["deviation"] = dev
        add("deviation", "pass" if dev["max_mm"] <= tol_mm else "warning"
            if dev["share_above_tolerance"] <= 0.05 else "fail",
            f"deviation from the target mesh {dev['max_mm']:.3g} mm "
            f"({100 * dev['share_above_tolerance']:.2f} % of points above {tol_mm:g} mm)")  # fmt: skip
    worst = "fail" if any(f["status"] == "fail" for f in out) else "inconclusive" if any(
        f["status"] == "inconclusive" for f in out) else "warning" if any(
        f["status"] == "warning" for f in out) else "pass"  # fmt: skip
    return {"status": worst, "findings": out, "figures": figures}


__all__ = ["check_geometry", "target_deviation"]

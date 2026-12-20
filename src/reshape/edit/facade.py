"""The CAD repair workspace behind ``reshape.api`` (report 31): plain paths and dicts in and out,
so a front end calls them in a worker process (``edit_cad``, ``check_cad``, ``cad_topology``) or
in its own (the selection helpers on a face graph)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

EDIT_OPERATIONS = ("merge_faces", "remove_extra_edges", "remove_small_faces", "delete_faces",
                   "stitch", "split_face", "simplify", "fix_inexact_edges", "remove_short_edges",
                   "fill", "fair", "untrim")  # fmt: skip


def _path(value: str | os.PathLike[str], what: str) -> Path:
    if not isinstance(value, str | os.PathLike):
        raise TypeError(f"{what} must be a path, got {type(value).__name__}")
    return Path(value)


def _solid(source: str | os.PathLike[str]):
    from ..kernel import read_brep, read_step

    p = _path(source, "source")
    return read_brep(p) if p.suffix.lower() in (".brep", ".brp") else read_step(p).handle


def cad_topology(source: str | os.PathLike[str], out: str | os.PathLike[str] | None = None
                 ) -> dict[str, Any]:  # fmt: skip
    """The face graph of a solid (STEP or BREP; faces and edges 0-based in ``TopExp`` map
    order): per face type, area, perimeter, centre and fillet radius, kind and convexity (no
    fillet: ``None``); per edge faces, length, the angle between the faces' normals (degrees),
    convexity, vertices, midpoint. For the selection helpers below. With ``out``, the solid as
    read is written there as BREP (the first version of an edit: a front end shows that file,
    so its face numbering is the one the operations use)."""
    from ..kernel import write_brep
    from ..kernel.edit_blends import blend_table
    from ..kernel.edit_graph import face_graph

    h = _solid(source)
    if out is not None:
        write_brep(h, Path(out))
    g = face_graph(h)
    return {**g.to_dict(), **blend_table(h, g)}


def edit_cad(operation: str, source: str | os.PathLike[str], out: str | os.PathLike[str], *,
             faces=None, edges=None, tolerance_mm: float = 0.10, method: str = "auto",
             angle_deg: float = 30.0, point=None, normal=None, step: bool = True,
             split_mode: str = "plane", point2=None, ray=None, ray2=None
             ) -> dict[str, Any]:  # fmt: skip
    """One editing operation of the CAD repair workspace on the solid in ``source`` (STEP or
    BREP); the edited solid is written to ``out`` (BREP) when the operation succeeds.

    ``operation``: ``merge_faces`` (``faces``, ``method`` auto/exact/analytic/freeform),
    ``remove_extra_edges`` (``edges`` or all), ``remove_small_faces`` (``faces`` or all below the
    tolerance), ``delete_faces`` (``faces``; extended neighbours, else filled), ``stitch``,
    ``split_face`` (``faces[0]``; ``split_mode`` ``plane``: through ``point`` with ``normal``,
    ``two_points``: through ``point`` and ``point2``, ``iso_u``/``iso_v``: along the iso line of
    the face through ``point``; ``ray``/``ray2``: a click's view line ``(x, y, z, dx, dy, dz)``
    instead of ``point``/``point2``, the point it picked on the face), ``simplify``
    (``faces`` or all freeform faces as analytic surfaces), ``fix_inexact_edges`` (``edges`` or
    all inexact ones), ``remove_short_edges`` (shorter than the tolerance), ``fill`` (``faces``
    removed and every open loop closed by a new face; none: an open shell's missing faces).
    Returns the outcome (``ok``, ``message``, ``method``, face and edge counts before and after,
    ``change_mm``, ``valid``, ``max_tolerance_mm``, ``changed_faces``, ``warnings``), ``out``,
    ``step`` (with ``step``: the result also as STEP next to ``out``) and the result's ``graph``
    (``cad_topology``)."""
    from .. import edit
    from ..kernel import write_brep, write_step

    if operation not in EDIT_OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}; one of {', '.join(EDIT_OPERATIONS)}")
    h = _solid(source)
    tol = float(tolerance_mm)
    if operation == "merge_faces":
        res, o = edit.merge_faces(h, faces or (), tol, method)
    elif operation == "remove_extra_edges":
        res, o = edit.remove_extra_edges(h, edges, tol, float(angle_deg))
    elif operation == "remove_small_faces":
        res, o = edit.remove_small_faces(h, faces, tol)
    elif operation == "delete_faces":
        res, o = edit.delete_faces(h, faces or (), tol)
    elif operation == "stitch":
        res, o = edit.stitch(h, tol)
    elif operation == "simplify":
        res, o = edit.simplify(h, faces or None, tol)
    elif operation == "fix_inexact_edges":
        res, o = edit.fix_inexact_edges(h, edges or None, tol)
    elif operation == "remove_short_edges":
        res, o = edit.remove_short_edges(h, tol)
    elif operation == "fill":
        res, o = edit.fill(h, faces or (), tol)
    elif operation == "fair":
        res, o = edit.fair(h, faces or None, tol)
    elif operation == "untrim":
        res, o = edit.untrim(h, faces or (), tol)
    else:
        from ..kernel.edit_split import face_ray_point

        k = int(list(faces)[0]) if faces else -1
        if ray is not None and k >= 0:
            point = _picked(face_ray_point(h, k, ray), point)
        if ray2 is not None and k >= 0:
            point2 = _picked(face_ray_point(h, k, ray2), point2)
        if k < 0 or point is None or (split_mode == "plane" and normal is None):
            raise ValueError("split_face needs a face, a point and (for a plane) a normal")
        res, o = edit.split_face(h, k, point, normal, tol, mode=split_mode, point2=point2)
    d = o.to_dict()
    graph = d["detail"].pop("graph", None)
    d["graph"] = graph.to_dict() if graph is not None else None
    d["out"] = d["step"] = None
    if res is not None:
        write_brep(res, Path(out))
        d["out"] = str(out)
        if step:
            write_step(res, Path(out).with_suffix(".step"))
            d["step"] = str(Path(out).with_suffix(".step"))
    return d


def _picked(hit, fallback):
    return fallback if hit is None else hit.tolist()


def check_cad(source: str | os.PathLike[str], *, tolerance_mm: float = 0.10,
              self_intersection: bool = True, target_mesh: str | os.PathLike[str] | None = None,
              mesh_unit_factor: float = 1.0) -> dict[str, Any]:  # fmt: skip
    """Check Geometry: validity, closure, solids, small faces, short edges, entity tolerances,
    self-intersection (S4) and, with ``target_mesh`` (an STL), the deviation from it; each
    finding names its faces and edges. ``status``: the worst finding."""
    from ..mesh.stl import read_stl
    from .check import check_geometry

    mesh = None
    if target_mesh is not None:
        stl = read_stl(_path(target_mesh, "target_mesh"), float(mesh_unit_factor))
        mesh = (stl.vertices, stl.triangles)
    return check_geometry(_solid(source), float(tolerance_mm),
                          self_intersection=bool(self_intersection), mesh=mesh)  # fmt: skip


def select_tangent_faces(graph: dict[str, Any], seeds, angle_deg: float = 30.0) -> list[int]:
    """Faces reached from ``seeds`` across edges whose normals turn by at most ``angle_deg``."""
    from .select import tangent_faces

    return tangent_faces(graph, seeds, float(angle_deg))


def select_small_faces(graph: dict[str, Any], tolerance_mm: float = 0.10) -> list[int]:
    """Faces narrower than the tolerance (``2 area / perimeter``) or smaller than its square."""
    from .select import small_faces

    return small_faces(graph, float(tolerance_mm))


def select_similar(graph: dict[str, Any], kind: str, indices) -> list[int]:
    """``indices`` (faces when ``kind`` is ``"face"``, else edges) and every face or edge like
    one of them: faces of the same surface type, area and perimeter; edges of the same length,
    sharpness and face types (within 1 %)."""
    from .select import similar_edges, similar_faces

    return similar_faces(graph, indices) if kind == "face" else similar_edges(graph, indices)


def select_fillets(graph: dict[str, Any], max_radius_mm: float = 5.0, cliffs: bool = False
                   ) -> list[int]:  # fmt: skip
    """The fillet faces (edge blends and the corner patches where they meet, as recognised by
    the curvature test of ``kernel.edit_blends``) of radius up to ``max_radius_mm``; with
    ``cliffs`` also the fillets with one tangent side."""
    from .select import fillet_faces

    return fillet_faces(graph, float(max_radius_mm), bool(cliffs))


def select_extra_edges(graph: dict[str, Any], angle_deg: float = 30.0) -> list[int]:
    """Edges Remove Extra Edges would consider: smooth edges between two faces and runs of
    edges between the same faces (never an edge sharper than ``angle_deg``)."""
    from .select import edge_chains, smooth_edges

    runs = {j for chain, _ in edge_chains(graph, None, float(angle_deg)) for j in chain}
    return sorted(runs | set(smooth_edges(graph, float(angle_deg))))


__all__ = ["EDIT_OPERATIONS", "cad_topology", "check_cad", "edit_cad", "select_extra_edges",
           "select_similar", "select_small_faces", "select_tangent_faces"]  # fmt: skip

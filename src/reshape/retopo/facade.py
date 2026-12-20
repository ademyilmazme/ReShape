"""File-based entry points of the Retopology workspace (``reshape.api``; report 34). A session
lives in a folder: ``vNNN.json``/``.npz`` the network versions (``network.save``), ``fits/`` the
cached patch fits, ``vNNN.brep`` the solids built. Every function reads its inputs from files
and writes its outputs to files, so the GUI runs them in worker processes, as the CAD repair
workspace does.

Contract of the modules behind it:

- ``edit.from_segmentation(V, T, tol_mm, origin, cancel)`` -> Network (Mode 1's segmentation);
  ``edit.merge_regions``, ``edit.split_region``, ``edit.assign_triangles``, ``edit.add_corner``,
  ``edit.move_corner``, ``edit.remove_corner``, ``edit.set_spec``, ``edit.set_continuity`` ->
  Network (a new one; the input is not changed);
- ``curves.pick(net, origin, direction)`` -> dict or None; ``curves.path(net, a, b, region)`` ->
  mesh vertex ids;
- ``fit.fit_regions(net, regions, cache_dir)`` -> {region: RegionFit};
- ``build.build_solid(net, fits)`` -> (ShapeHandle or None, info);
  ``build.deviation(net, handle)`` -> per mesh vertex distance (mm).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from .network import DEFAULT_TOL_MM, Network, check, curves, load, save, topology_vertices

EDIT_OPERATIONS = ("merge_regions", "split_region", "assign_triangles", "add_corner",
                   "move_corner", "remove_corner", "set_spec", "set_continuity")  # fmt: skip


def network_view(net: Network) -> dict[str, Any]:
    """What a front end draws: mesh, labels, curves (chains, regions, continuity), topology
    vertices, per region its spec, area and triangle count, and the broken invariants."""
    tri = net.vertices[net.triangles]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    regions = []
    for r in net.regions().tolist():
        sel = net.labels == r
        s = net.spec(r)
        regions.append({"region": r, "kind": s.kind, "locked": s.locked,
                        "triangles": int(sel.sum()), "area": float(area[sel].sum())})  # fmt: skip
    cs = [{"key": list(c.key), "regions": list(c.regions), "chain": c.chain.tolist(),
           "closed": c.closed, "continuity": net.continuity.get(c.regions, "auto")}
          for c in curves(net)]  # fmt: skip
    return {"vertices": net.vertices, "triangles": net.triangles, "labels": net.labels,
            "regions": regions, "curves": cs,
            "topology_vertices": sorted(topology_vertices(net)), "corners": sorted(net.corners),
            "tol_mm": net.tol_mm, "problems": check(net)}  # fmt: skip


def start(
    mesh_file: str | os.PathLike[str],
    folder: str | os.PathLike[str],
    *,
    tolerance_mm: float = DEFAULT_TOL_MM,
    unit_factor: float = 1.0,
) -> dict[str, Any]:
    """A new session in ``folder`` from a closed STL: Mode 1's segmentation at ``tolerance_mm``
    as version 0. Returns the view and the version file."""
    from ..mesh import read_stl
    from .edit import from_segmentation

    stl = read_stl(Path(mesh_file), unit_factor)
    if not (stl.watertight and stl.winding_consistent):
        raise ValueError("the mesh is not closed and consistently oriented")
    net = from_segmentation(stl.vertices, stl.triangles, float(tolerance_mm),
                            origin=str(mesh_file))  # fmt: skip
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = save(net, folder / "v000")
    return {**network_view(net), "file": str(out)}


def edit(
    network_file: str | os.PathLike[str],
    out_file: str | os.PathLike[str],
    operation: str,
    **args: Any,
) -> dict[str, Any]:
    """One edit (``EDIT_OPERATIONS``) of the network in ``network_file``, written to
    ``out_file`` when the result keeps every invariant. Returns ``ok``, ``message``, the view."""
    from . import edit as ed

    if operation not in EDIT_OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}; one of {', '.join(EDIT_OPERATIONS)}")
    net = load(network_file)
    try:
        new = getattr(ed, operation)(net, **args)
    except ValueError as exc:  # an edit that is not possible says why
        return {"ok": False, "message": str(exc), **network_view(net)}
    problems = check(new)
    if problems:
        return {"ok": False, "message": "; ".join(problems), **network_view(net)}
    out = save(new, out_file)
    return {"ok": True, "message": "done", "file": str(out), **network_view(new)}


def pick(network_file: str | os.PathLike[str], origin, direction) -> dict[str, Any] | None:
    """The mesh point under a view ray: triangle, region, point, nearest mesh vertex."""
    from .curves import pick as _pick

    return _pick(load(network_file), np.asarray(origin, float), np.asarray(direction, float))


def path(network_file: str | os.PathLike[str], a: int, b: int, region: int | None = None
         ) -> list[int]:  # fmt: skip
    """The mesh vertices of a curve on the mesh from vertex ``a`` to ``b`` (inside ``region``)."""
    from .curves import path as _path

    return _path(load(network_file), int(a), int(b), region).tolist()


def build(
    network_file: str | os.PathLike[str], out_brep: str | os.PathLike[str], *, regions=None
) -> dict[str, Any]:
    """Fit the regions (``regions``: only those refitted; the others from the session's cache),
    build the solid, measure it. Returns per region its fit, the solid's checks, the continuity
    across every curve, and the deviation of every mesh vertex from the solid."""
    from ..kernel import write_brep
    from .build import build_solid, deviation
    from .fit import fit_regions

    net = load(network_file)
    cache = Path(network_file).parent / "fits"
    fits = fit_regions(net, None if regions is None else [int(r) for r in regions], cache)
    handle, info = build_solid(net, fits)
    out: dict[str, Any] = {"fits": {int(r): f.to_dict() for r, f in fits.items()}, **info}
    if handle is not None:
        write_brep(handle, Path(out_brep))
        out["brep"] = str(out_brep)
        out["deviation"] = deviation(net, handle)
    return out


__all__ = ["EDIT_OPERATIONS", "build", "edit", "network_view", "path", "pick", "start"]

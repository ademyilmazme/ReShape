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

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..recon.network import (
    DEFAULT_TOL_MM,
    History,
    Network,
    check,
    curves,
    edge_pairs,
    load,
    save,
    topology_vertices,
)

REPORT = ".report.json"  # the report of a build, beside the solid and beside an exported STEP file
EDIT_OPERATIONS = ("merge_regions", "split_region", "assign_triangles", "add_corner",
                   "move_corner", "remove_corner", "set_spec", "set_continuity")  # fmt: skip


def network_view(net: Network) -> dict[str, Any]:
    """What a front end draws: mesh, labels, curves (chains, regions, continuity), topology
    vertices, per region its spec, area and triangle count, and the broken invariants."""
    tri = net.vertices[net.triangles]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ids, inv = np.unique(net.labels, return_inverse=True)
    counts = np.bincount(inv, minlength=len(ids))
    areas = np.bincount(inv, weights=area, minlength=len(ids))
    regions = []
    for r, n, a in zip(ids.tolist(), counts.tolist(), areas.tolist(), strict=True):
        s = net.spec(r)
        regions.append({"region": r, "kind": s.kind, "locked": s.locked, "triangles": int(n),
                        "area": float(a)})  # fmt: skip
    stops = topology_vertices(net)
    cs = [{"key": list(c.key), "regions": list(c.regions), "chain": c.chain.tolist(),
           "closed": c.closed, "continuity": net.continuity.get(c.regions, "auto")}
          for c in curves(net, stops)]  # fmt: skip
    return {"vertices": net.vertices, "triangles": net.triangles, "labels": net.labels,
            "regions": regions, "curves": cs, "topology_vertices": sorted(stops),
            "corners": sorted(net.corners), "tol_mm": net.tol_mm,
            "problems": check(net)}  # fmt: skip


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
    from .fit import fit_regions, seed_segmentation

    stl = read_stl(Path(mesh_file), unit_factor)
    if not (stl.watertight and stl.winding_consistent):
        raise ValueError("the mesh is not closed and consistently oriented")
    if stl.n_bodies > 1:
        raise ValueError(f"the mesh holds {stl.n_bodies} separate bodies: save each as a file")
    found: list = []
    net = from_segmentation(stl.vertices, stl.triangles, float(tolerance_mm),
                            origin=str(mesh_file), regions=found)  # fmt: skip
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    reg = found[0]  # Mode 1's own fits of its regions: an untouched region is not refitted
    seed_segmentation(net, reg.labels, reg.fits, reg.errors, folder / "fits")
    fits = fit_regions(net, None, folder / "fits")  # the pieces of split regions fitted too
    out = save(net, folder / "v000")
    summary = {int(r): {k: v for k, v in f.to_dict().items() if k not in ("surface", "parameters")}
               for r, f in fits.items()}  # fmt: skip
    return {**network_view(net), "file": str(out), "fits": summary}


def apply(net: Network, operation: str, **args: Any) -> tuple[Network | None, str]:
    """One edit (``EDIT_OPERATIONS``) of ``net`` in memory (an interactive front end calls this
    in its own process: the edits are fast array operations). Returns the new network and
    ``"done"``, or ``None`` and why the edit is not possible or would break an invariant."""
    from . import edit as ed

    if operation not in EDIT_OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}; one of {', '.join(EDIT_OPERATIONS)}")
    try:
        new = getattr(ed, operation)(net, **args)
    except ValueError as exc:  # an edit that is not possible says why
        return None, str(exc)
    problems = check(new)
    return (None, "; ".join(problems)) if problems else (new, "done")


def edit(network_file: str | os.PathLike[str], out_file: str | os.PathLike[str],
         operation: str, **args: Any) -> dict[str, Any]:  # fmt: skip
    """``apply`` on files: the network in ``network_file`` edited and written to ``out_file``
    when the edit is possible. Returns ``ok``, ``message``, the view."""
    net = load(network_file)
    new, message = apply(net, operation, **args)
    if new is None:
        return {"ok": False, "message": message, **network_view(net)}
    out = save(new, out_file)
    return {"ok": True, "message": message, "file": str(out), **network_view(new)}


def brush(net: Network, triangle: int, point, radius_mm: float) -> np.ndarray:
    """The triangles of a brush stroke: those with a corner within ``radius_mm`` of ``point``,
    edge-connected to ``triangle`` through such triangles (never across the mesh to another
    sheet that happens to be near)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    V, T = net.vertices, net.triangles
    near_v = np.linalg.norm(V - np.asarray(point, float), axis=1) <= float(radius_mm)
    inside = near_v[T].any(axis=1)
    inside[int(triangle)] = True
    ids = np.nonzero(inside)[0]
    pos = np.full(len(T), -1)
    pos[ids] = np.arange(len(ids))
    _, tri = edge_pairs(net)
    keep = inside[tri[:, 0]] & inside[tri[:, 1]]
    a, b = pos[tri[keep, 0]], pos[tri[keep, 1]]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(ids), len(ids)))
    _, comp = connected_components(graph, directed=False)
    return ids[comp == comp[pos[int(triangle)]]]


def cut(net: Network, picks, region: int, *, first_on_boundary: bool = True,
        last_on_boundary: bool = True) -> tuple[Network, list[int]]:  # fmt: skip
    """A curve drawn through ``picks`` (``(point, triangle)`` on the mesh) inside ``region``,
    projected exactly: the network with its mesh refined along the curve (untouched triangles
    keep their indices), and the curve's mesh vertices (``retopo.cut``). Raises ``ValueError``
    when the curve leaves the region."""
    from .cut import cut_curve

    return cut_curve(net, picks, int(region), first_on_boundary=first_on_boundary,
                     last_on_boundary=last_on_boundary)  # fmt: skip


def export_step(brep_file: str | os.PathLike[str], step_file: str | os.PathLike[str]) -> str:
    """The solid a ``build`` wrote, as STEP. The file is read again and compared with the solid, as
    that of a Mode 1 run is. What was found (``roundtrip``) goes beside it with the report of the
    build (``NAME.report.json``)."""
    from ..kernel import read_brep
    from ..validation import check_step_roundtrip, evaluate_strict

    solid = read_brep(Path(brep_file))
    own = evaluate_strict(solid, None, criteria=("S1", "S2", "S3"), expected_solids=1)
    sound = [c.id for c in own.criteria if c.passed]  # what the solid fails is not the file's fault
    back = check_step_roundtrip(solid, Path(step_file), criteria=(*sound, "S5"))
    report = Path(brep_file).with_suffix(REPORT)
    said = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
    said["roundtrip"] = back.to_dict()
    text = json.dumps(said, indent=1)
    Path(step_file).with_suffix(REPORT).write_text(text, encoding="utf-8")
    return str(step_file)


def _report(net: Network, out: dict[str, Any]) -> dict[str, Any]:
    """What a build found, as a file can hold it: without the surfaces and with the deviation of
    the mesh vertices summed up."""
    kept = {k: v for k, v in out.items() if k not in ("fits", "deviation", "brep")}
    fits = {r: {k: v for k, v in f.items() if k not in ("surface", "parameters")}
            for r, f in out["fits"].items()}  # fmt: skip
    said: dict[str, Any] = {"mesh": net.origin, "target_mm": net.tol_mm, **kept, "fits": fits}
    if len(d := np.asarray(out.get("deviation", ()), float)):
        said["deviation"] = {"max_mm": float(d.max()), "p95_mm": float(np.percentile(d, 95)),
                             "share_above_target": float(np.mean(d > net.tol_mm))}  # fmt: skip
    return said


def _net(source: Network | str | os.PathLike[str]) -> Network:
    return source if isinstance(source, Network) else load(source)


def pick(source: Network | str | os.PathLike[str], origin, direction) -> dict[str, Any] | None:
    """The mesh point under a view ray (``source``: a network or its file): triangle, region,
    point, nearest mesh vertex, nearest boundary and topology vertex."""
    from .curves import pick as _pick

    return _pick(_net(source), np.asarray(origin, float), np.asarray(direction, float))


def path(source: Network | str | os.PathLike[str], a: int, b: int, region: int | None = None
         ) -> list[int]:  # fmt: skip
    """The mesh vertices of a curve on the mesh from vertex ``a`` to ``b`` (inside ``region``)."""
    from .curves import path as _path

    return _path(_net(source), int(a), int(b), region).tolist()


def smooth(source: Network | str | os.PathLike[str], chain) -> np.ndarray:
    """A chain of mesh vertices as a smooth curve on the mesh (for display)."""
    from .curves import smooth as _smooth

    net = _net(source)
    return _smooth(net, np.asarray(chain, np.int64), net.tol_mm)


def fit(network_file: str | os.PathLike[str], regions=None) -> dict[int, dict[str, Any]]:
    """Fit ``regions`` (default all) alone, without building the solid: per region its fit
    (kind, errors, accepted or why not). Fits are cached in the session's ``fits`` folder."""
    from .fit import fit_regions

    net = load(network_file)
    cache = Path(network_file).parent / "fits"
    fits = fit_regions(net, None if regions is None else [int(r) for r in regions], cache,
                       only=regions is not None)  # fmt: skip
    return {int(r): f.to_dict() for r, f in fits.items()}


def build(
    network_file: str | os.PathLike[str], out_brep: str | os.PathLike[str], *, regions=None
) -> dict[str, Any]:
    """Fit the regions (``regions``: only those refitted; the others from the session's cache),
    build the solid, measure it. Returns per region its fit, the solid's checks, the continuity
    across every curve, and the deviation of every mesh vertex from the solid; the same without
    the arrays is written beside ``out_brep`` (``.report.json``)."""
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
    text = json.dumps(_report(net, out), indent=1)
    Path(out_brep).with_suffix(REPORT).write_text(text, encoding="utf-8")
    return out


__all__ = ["EDIT_OPERATIONS", "History", "apply", "brush", "build", "cut", "edit", "export_step",
           "fit",
           "load", "network_view", "path", "pick", "save", "smooth", "start"]  # fmt: skip

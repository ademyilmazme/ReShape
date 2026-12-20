"""Merge Faces in parts (report 31, section 4c): a selection one surface cannot hold, merged as
a few patches that meet along curves. The counterpart of a direct modeller's multi-patch
replace. For a tube-like selection (an airfoil between its end caps, the case that needs it),
the parts are its two sides: the faces whose outward normals point to either side of the
camber plane (span axis and chord). The sides meet at the leading and trailing edges, so a
trailing edge crease stays an edge. Two routes (``merge_in_parts``):

- **shared seam** (report 33 item 28): both sides fitted first (Merge Faces' refits), one
  smooth curve per seam path lying on both fits (``edit.seamfit``), each side's surface held
  to those curves, and the two faces rebuilt at once with the curves as their common edges
  (``kernel.edit_seam``). The seam chain of mesh edges, whose chords lay off both fits by their
  sagitta, is gone;
- **side by side** (the fallback): each part merged by Merge Faces, the original seam chain
  kept between them and joined into one curve per run afterwards (Remove Extra Edges' runs).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..kernel.build import make_surface
from ..kernel.checks import vertex_positions
from ..kernel.edit_graph import FaceGraph, face_graph
from ..kernel.edit_seam import rebuild_sides
from ..kernel.edit_split import face_normals
from ..kernel.shapes import ShapeHandle
from .refit import refit
from .seamfit import curve_samples, held_to_curves, seam_curve, seam_paths

MIN_PART = 0.05  # a side must hold this share of the selection's area
AGREE_SHARE = 0.5  # shared seam: its curve within this share of the tolerance of both fits


def _components(faces: set[int], adj: dict[int, list[int]]) -> list[set[int]]:
    seen: set[int] = set()
    out = []
    for f0 in faces:
        if f0 in seen:
            continue
        comp, stack = {f0}, [f0]
        while stack:
            f = stack.pop()
            for h in adj[f]:
                if h in faces and h not in comp:
                    comp.add(h)
                    stack.append(h)
        seen |= comp
        out.append(comp)
    return out


def blade_sides(graph: FaceGraph, faces, normals: np.ndarray) -> list[list[int]] | None:
    """The two sides of a tube-like selection ``faces`` (0-based; ``normals``: their outward unit
    normals, in the same order): the span axis is the direction the normals avoid (smallest
    eigenvector of their area-weighted second moment), the chord the longest extent of the
    face centres across it; a face goes to the side its normal points to across the camber
    plane. Islands of a side inside the other join it. ``None`` when the selection does not
    part into two connected sides of fair size."""
    faces = [int(k) for k in faces]
    n = np.asarray(normals, float)
    ok = np.all(np.isfinite(n), axis=1)
    if ok.sum() < 4:
        return None
    area = graph.area[faces]
    m2 = (n[ok] * area[ok, None]).T @ n[ok]
    span = np.linalg.eigh(m2)[1][:, 0]
    c = graph.centre[faces] - np.average(graph.centre[faces], axis=0, weights=area)
    c -= np.outer(c @ span, span)
    chord = np.linalg.eigh(c.T @ (c * area[:, None]))[1][:, -1]
    camber = np.cross(span, chord)
    up = np.where(ok, n @ camber, 0.0) > 0.0
    sel = set(faces)
    adj: dict[int, list[int]] = defaultdict(list)
    for fs in graph.edge_faces:
        if len(fs) == 2 and fs[0] in sel and fs[1] in sel:
            adj[fs[0]].append(fs[1])
            adj[fs[1]].append(fs[0])
    side = {f: bool(u) for f, u in zip(faces, up, strict=True)}
    for _ in range(10):  # each side one connected piece: smaller pieces change sides
        moved = False
        for flag in (True, False):
            comps = _components({f for f in faces if side[f] is flag}, adj)
            comps.sort(key=lambda s: -float(graph.area[list(s)].sum()))
            for comp in comps[1:]:
                for f in comp:
                    side[f] = not flag
                moved = True
        if not moved:
            break
    parts = [sorted(f for f in faces if side[f] is flag) for flag in (True, False)]
    total = float(area.sum())
    if any(not p or float(graph.area[p].sum()) < MIN_PART * total for p in parts):
        return None
    if any(len(_components(set(p), adj)) != 1 for p in parts):
        return None
    return parts


def _locate(g: FaceGraph, sig: np.ndarray) -> list[int] | None:
    """Faces of ``g`` with the (area, centre) signatures ``sig`` (unchanged faces), or ``None``
    when one is missing."""
    have = np.c_[g.area, g.centre]
    out = []
    for s in sig:
        hit = np.flatnonzero(
            np.abs(have - s).max(axis=1) <= 1e-6 * max(1.0, float(np.abs(s).max()))
        )
        if not len(hit):
            return None
        out.append(int(hit[0]))
    return out


def merge_in_parts(h: ShapeHandle, faces, tol_mm: float, shared_seam: bool = True,
                   graph: FaceGraph | None = None):  # fmt: skip
    """``(solid or None, reason, info)``: the selection ``faces`` merged as its two sides
    (``blade_sides``) by the shared-seam route (``shared_seam``) or side by side (module
    notes); ``graph``: the face graph of ``h`` when the caller has it. ``info``: the parts'
    face counts, how each was fitted, the route and how many seam edges were joined."""
    gb = face_graph(h) if graph is None else graph
    faces = sorted({int(k) for k in faces})
    parts = blade_sides(gb, faces, face_normals(h, faces))
    if parts is None:
        return None, "the selection does not part into two sides", {}
    if shared_seam:
        return _shared_seam(h, gb, parts, tol_mm)
    return _side_by_side(h, gb, parts, tol_mm)


def _shared_seam(h: ShapeHandle, gb: FaceGraph, parts, tol_mm: float):
    """Both sides fitted, held to one curve per seam path, rebuilt together (module notes)."""
    from .operations import _sharp_sides

    info: dict = {"parts": [len(p) for p in parts], "methods": [], "route": "shared seam"}
    paths = seam_paths(gb.edge_faces, gb.edge_vertices, *parts)
    if paths is None:
        return None, "the seam between the sides is not simple paths", info
    if any(_sharp_sides(gb, p) > 1 for p in parts):
        return None, "a side has sharp edges inside it", info
    fits = []
    for p in parts:
        fit, why = refit(h, p, tol_mm, "auto")
        if fit is None:
            fit, why = refit(h, p, tol_mm, "auto", dense=True)
        if fit is None or fit.kind != "bspline" or fit.params["surface"].closure:
            what = why or (fit.kind if fit is not None else "no fit")
            return None, f"a side is not one freeform patch ({what})", info
        fits.append(fit)
    surfaces = [f.params["surface"] for f in fits]
    V = vertex_positions(h)
    curves = []
    for path in paths:
        got = seam_curve(V[path.vertices], surfaces, tol_mm)
        if got is None:
            return None, "no seam curve on both sides' fits", info
        if got[1] > AGREE_SHARE * tol_mm:  # held to it, the sides would bend off their data
            return None, (f"the seam curve between the two sides' fits lies up to "
                          f"{got[1]:.3g} mm off them: they disagree along the seam"
                          ), info  # fmt: skip
        curves.append(got[0])
    Y = np.concatenate([curve_samples(c) for c in curves])
    held, gaps = [], []
    for fit, surf in zip(fits, surfaces, strict=True):
        got = held_to_curves(surf, Y, tol_mm)
        if got is None:
            return None, "a side could not be held to the seam", info
        held.append(make_surface("bspline", {"surface": got[0]}, fit.points))
        gaps.append(got[1])
        info["methods"].append(f"B-spline {fit.detail.get('poles')} poles, vertex distance "
                               f"{got[2]:.3g} mm")  # fmt: skip
    seams = [(c.poles, c.knots, c.degree, p.start, p.end)
             for c, p in zip(curves, paths, strict=True)]  # fmt: skip
    out, why = rebuild_sides(h, parts, held, seams, tol_mm)
    if out is None:
        return None, why, info
    info["seam_edges_joined"] = sum(len(p.edges) for p in paths) - len(paths)
    info["seam_gap_mm"] = max(gaps)
    return out, "", info


def _side_by_side(h: ShapeHandle, gb: FaceGraph, parts, tol_mm: float):
    """Each side merged by Merge Faces (without parts), the seam between them joined into
    curves afterwards."""
    from .operations import merge_faces, remove_extra_edges

    sigs = [np.c_[gb.area[p], gb.centre[p]] for p in parts]
    cur, methods = h, []
    for sig in sigs:
        g = face_graph(cur)
        here = _locate(g, sig)
        if here is None:
            return None, "a part changed while the other was merged", {}
        nxt, o = merge_faces(cur, here, tol_mm, "auto", in_parts=False)
        if nxt is None:
            return None, f"part {len(methods) + 1} of 2: {o.message}", {"methods": methods}
        cur = nxt
        methods.append(o.method)
    g = face_graph(cur)
    new = set(range(g.n_faces)) - {k for k in range(g.n_faces) if _known(gb, g, k)}
    seam = [j for j, fs in enumerate(g.edge_faces) if len(fs) == 2 and set(fs) <= new]
    joined = 0
    if seam:
        nxt, o = remove_extra_edges(cur, seam, tol_mm)
        if nxt is not None:
            cur, joined = nxt, o.edges_before - o.edges_after
    return cur, "", {"parts": [len(p) for p in parts], "methods": methods,
                     "route": "side by side", "seam_edges_joined": joined}  # fmt: skip


def _known(gb: FaceGraph, g: FaceGraph, k: int) -> bool:
    s = np.r_[g.area[k], g.centre[k]]
    have = np.c_[gb.area, gb.centre]
    return bool((np.abs(have - s).max(axis=1) <= 1e-6 * max(1.0, float(np.abs(s).max()))).any())


__all__ = ["blade_sides", "merge_in_parts"]

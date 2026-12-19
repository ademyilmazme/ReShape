"""Merge Faces in parts (report 31, section 4c): a selection one surface cannot hold, merged as
a few patches that meet along curves. The counterpart of a direct modeller's multi-patch
replace. For a tube-like selection (an airfoil between its end caps, the case that needs it),
the parts are its two sides: the faces whose outward normals point to either side of the
camber plane (span axis and chord). The sides meet at the leading and trailing edges, so a
trailing edge crease stays an edge. Each part is merged by Merge Faces' own refits; the seam
between the patches is then joined into one curve per run (Remove Extra Edges' edge runs).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..kernel.edit_graph import FaceGraph, face_graph
from ..kernel.edit_split import face_normals
from ..kernel.shapes import ShapeHandle

MIN_PART = 0.05  # a side must hold this share of the selection's area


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


def merge_in_parts(h: ShapeHandle, faces, tol_mm: float):
    """``(solid or None, reason, info)``: the selection ``faces`` merged as its two sides
    (``blade_sides``), each by Merge Faces (without parts), the seam between them joined into
    curves. ``info``: the parts' face counts and methods."""
    from .operations import merge_faces, remove_extra_edges

    gb = face_graph(h)
    faces = sorted({int(k) for k in faces})
    parts = blade_sides(gb, faces, face_normals(h, faces))
    if parts is None:
        return None, "the selection does not part into two sides", {}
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
                     "seam_edges_joined": joined}  # fmt: skip


def _known(gb: FaceGraph, g: FaceGraph, k: int) -> bool:
    s = np.r_[g.area[k], g.centre[k]]
    have = np.c_[gb.area, gb.centre]
    return bool((np.abs(have - s).max(axis=1) <= 1e-6 * max(1.0, float(np.abs(s).max()))).any())


__all__ = ["blade_sides", "merge_in_parts"]

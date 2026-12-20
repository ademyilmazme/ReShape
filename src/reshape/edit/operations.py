"""The editing operations of the CAD repair workspace (report 31). Each takes a solid and a
selection and returns the edited solid (or ``None``) with an ``EditOutcome``: what was done, the
face and edge counts before and after, the largest distance between the edited geometry before
and after (``change_mm``: measured, never assumed), validity, the largest entity tolerance and
the faces of the result that are new (for highlighting).

Merge Faces tries, in order (``method="auto"``): the exact merge of faces on one surface
(``ShapeUpgrade_UnifySameDomain``); the largest selected face's own surface for all of them
(slivers absorbed, the large face unchanged); the simplest analytic surface; one B-spline
(closed round a tube); the selection's two sides (``edit.parts``). A refit never spans faces
that sharp edges part into regions (an intended edge would be rounded off). The fit's own
budget is a search budget (``refit.SEARCH_FACTORS``); the measured change decides: within the
tolerance, or above it at no more than ``LOCAL_FRACTION`` of the points (with a warning).
Sharp edges (normals turning by more than the angle) are never removed by Remove Extra Edges.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..core.tolerance import LOCAL_FRACTION
from ..kernel.build import make_surface
from ..kernel.checks import analyzer_report, closure_report, genus, tolerance_report
from ..kernel.edit_graph import FaceGraph, face_graph
from ..kernel.edit_ops import (
    merge_edge_chains,
    rebuild_faces,
    sew_shape,
    split_face_by_plane,
    unify_same_domain,
)
from ..kernel.edit_surface import face_surface, sample_faces, surface_distance
from ..kernel.feature_geom import confined_change, defeature
from ..kernel.queries import BRepDistance
from ..kernel.shapes import ShapeHandle
from .refit import refit
from .select import SHARP_DEG, edge_chains, small_faces

SAMPLE_SHARE = 0.1  # sampling of the change: tessellation chord error, share of the tolerance
SAME = 1e-6  # relative match of a face (area, centre) or edge (midpoint) across versions
MAX_SMALL = 200  # small faces removed one by one at most (each is a solid rebuild)
MAX_RUNS = 200  # runs of edges joined one by one at most


@dataclass(frozen=True, slots=True)
class EditOutcome:
    operation: str
    ok: bool
    message: str
    method: str = ""
    faces_before: int = 0
    faces_after: int = 0
    edges_before: int = 0
    edges_after: int = 0
    change_mm: float | None = None
    valid: bool | None = None
    max_tolerance_mm: float | None = None
    changed_faces: tuple[int, ...] = ()
    warnings: tuple[str, ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {}
        for name in self.__slots__:
            v = getattr(self, name)
            out[name] = list(v) if isinstance(v, tuple) else v
        return out


# -- matching across versions and measuring ------------------------------------------------------


def _scale(*arrays: np.ndarray) -> float:
    return SAME * max(1.0, *(float(np.abs(a).max(initial=1.0)) for a in arrays))


def same_faces(before: FaceGraph, after: FaceGraph) -> np.ndarray:
    """Per face of ``after``: the face of ``before`` with the same type, area and centre, or -1."""
    sb, sa = np.c_[before.area, before.centre], np.c_[after.area, after.centre]
    eps = _scale(sb, sa)
    tb = np.array(before.face_type)
    out = np.full(after.n_faces, -1, np.int64)
    for k in range(after.n_faces):
        hit = np.flatnonzero((np.abs(sb - sa[k]).max(axis=1) <= eps) & (tb == after.face_type[k]))
        if len(hit):
            out[k] = hit[0]
    return out


def carry_edges(before: FaceGraph, edges, after: FaceGraph) -> list[int]:
    """Edges of ``after`` at the midpoint of one of ``edges`` of ``before`` (a selection carried
    over to an edited solid; an edge that was rebuilt is not)."""
    mb = before.edge_mid[np.asarray(list(edges), np.int64)]
    if not len(mb):
        return []
    eps = _scale(mb, after.edge_mid)
    return [j for j in range(after.n_edges)
            if (np.abs(mb - after.edge_mid[j]).max(axis=1) <= eps).any()]  # fmt: skip


def change_mm(before: ShapeHandle, old_faces, after: ShapeHandle, new_faces, tol_mm: float,
              old_inside=None) -> tuple[float, float]:  # fmt: skip
    """Largest distance from points of the edited faces before to the result and back, and the
    share of those points farther than ``tol_mm`` (the larger direction): the vertices of a
    tessellation (chord error ``SAMPLE_SHARE * tol_mm``; they lie on their faces) and points
    inside its triangles projected onto the faces; of the faces before only ``old_inside``
    (default: all) are sampled inside."""
    h = max(SAMPLE_SHARE * tol_mm, 1e-4)
    out, share = 0.0, 0.0
    pairs = []
    if len(old_faces):
        pairs.append((sample_faces(before, old_faces, h, inside=old_inside), after))
    if len(new_faces):
        pairs.append((sample_faces(after, new_faces, h), before))
    for P, other in pairs:
        if not len(P):
            continue
        d = BRepDistance(other).distance(P).distance
        out = max(out, float(d.max()))
        share = max(share, float((d > tol_mm).mean()))
    return out, share


def _run_key(g: FaceGraph, run) -> frozenset:
    return frozenset(tuple(np.round(g.edge_mid[j], 6)) for j in run[0])


def _runs_one_by_one(cur: ShapeHandle, g0: FaceGraph, keep, angle_deg: float, tol_mm: float):
    """Each run merged on its own on the current solid (a closed run, if it fails whole, as two
    halves on either side of its start); a run that fails is skipped (known by its edges'
    midpoints, which do not move while other runs are merged). ``(solid or None, reason,
    info)``."""
    failed: set[frozenset] = set()
    info = {"merged": 0, "exact": 0, "not_fitted": 0, "deviation_mm": 0.0}
    why = "no run of edges could be joined"
    for _ in range(MAX_RUNS):
        g = face_graph(cur)
        pool = None if keep is None else carry_edges(g0, keep, g)
        runs = [r for r in edge_chains(g, pool, angle_deg, g.edge_tangents)
                if _run_key(g, r) not in failed]  # fmt: skip
        if not runs:
            break
        run = max(runs, key=lambda r: len(r[0]))
        nxt, why1, got = merge_edge_chains(cur, [run], tol_mm)
        if nxt is None and _closed(g, run):
            nxt, why1, got = merge_edge_chains(cur, _halves(g, run), tol_mm)
        if nxt is None:
            failed.add(_run_key(g, run))
            info["not_fitted"] += 1
            why = why1 or why
            continue
        cur = nxt
        info["merged"] += 1
        info["exact"] += got.get("exact", 0)
        info["deviation_mm"] = max(info["deviation_mm"], got["deviation_mm"])
    return (cur, "", info) if info["merged"] else (None, why, info)


def _closed(g: FaceGraph, run) -> bool:
    chain, fwd = run
    start = g.edge_vertices[chain[0]][0 if fwd[0] else 1]
    end = g.edge_vertices[chain[-1]][1 if fwd[-1] else 0]
    return len(chain) > 1 and start == end


def _halves(g: FaceGraph, run) -> list:
    if not _closed(g, run):
        return [run]
    chain, fwd = run
    m = len(chain) // 2
    return [(chain[:m], fwd[:m]), (chain[m:], fwd[m:])]


def _touched(g: FaceGraph, edges) -> list[int]:
    return sorted({f for j in edges for f in g.edge_faces[j]})


def _outcome(op: str, before: ShapeHandle, gb: FaceGraph, after: ShapeHandle | None, why: str,
             old_faces, tol_mm: float, method: str = "", *, removed: bool = False,
             intended: bool = False, **detail
             ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """The outcome of an edit. The change is measured both ways (``change_mm``); a planar face
    before is sampled at its vertices only unless faces were ``removed``: the inside of a flat
    face is the chord between its vertices, and where the planar faces are the facets of a mesh
    (a faceted solid) their distance to a smooth refit is the mesh's own chordal error, which
    Mode 1's accuracy measure (mesh vertices to the B-Rep) and facet test do not count either.
    An ``intended`` change (faces the user deletes, a hole filled) is measured and reported, not
    held to the tolerance; the result must still be one valid solid. The deviation from the
    target mesh is measured by Check Geometry after every edit."""
    base = EditOutcome(op, False, why or "not possible", method, gb.n_faces, gb.n_faces,
                       gb.n_edges, gb.n_edges, detail=detail)  # fmt: skip
    if after is None:
        return None, base
    g0, g1 = genus(before), genus(after)
    if not intended and g0 is not None and g1 is not None and g0 != g1:
        return None, replace(base, message=f"the edit would change the solid's genus (holes "
                                            f"through it) from {g0} to {g1}")  # fmt: skip
    ga = face_graph(after)
    new = [int(k) for k in np.flatnonzero(same_faces(gb, ga) < 0)]
    old = sorted(set(int(k) for k in old_faces) | set(_vanished(gb, ga)))
    inside = old if removed else [k for k in old if gb.face_type[k] != "plane"]
    ch, share = change_mm(before, old, after, new, tol_mm, inside)
    if ch > tol_mm and share > LOCAL_FRACTION and not intended:
        return None, replace(base, message=f"the edit would move the geometry by up to {ch:.3g} mm,"
                                            f" more than the tolerance {tol_mm:g} mm at "
                                            f"{100 * share:.1f} % of the points (not local)",
                             change_mm=ch)  # fmt: skip
    tol = tolerance_report(after).max_mm
    tol0 = tolerance_report(before).max_mm
    if tol > tol_mm and tol > 1.01 * tol0:  # an edge would need more than the tolerance (S6)
        return None, replace(base, message=f"an edge or vertex would need a tolerance of "
                                            f"{tol:.3g} mm, above the tolerance {tol_mm:g} mm "
                                            f"(before: {tol0:.3g} mm)", change_mm=ch)  # fmt: skip
    warn = [f"an edge needs a tolerance of {tol:.3g} mm "
            + (f"(within {tol_mm:g} mm)" if tol <= tol_mm else f"(as before: {tol0:.3g} mm)")] \
        if tol > 0.25 * tol_mm else []  # fmt: skip
    if ch > tol_mm and intended:
        warn.insert(0, f"intended change: the geometry changes by up to {ch:.3g} mm where faces "
                       f"were removed or filled ({100 * share:.1f} % of the points above "
                       f"{tol_mm:g} mm)")  # fmt: skip
    elif ch > tol_mm:  # acceptance policy: above the tolerance only locally, with a warning
        warn.insert(0, f"local deviation: the geometry moves by up to {ch:.3g} mm, above the "
                       f"tolerance {tol_mm:g} mm at {100 * share:.2f} % of the points")  # fmt: skip
    valid = bool(analyzer_report(after).valid and not closure_report(after).free_edges)
    return after, replace(base, ok=True, message="done", faces_after=ga.n_faces,
                          edges_after=ga.n_edges, change_mm=ch, valid=valid,
                          max_tolerance_mm=tol, changed_faces=tuple(new), warnings=tuple(warn),
                          detail={**detail, "graph": ga})  # fmt: skip


def _vanished(gb: FaceGraph, ga: FaceGraph) -> list[int]:
    kept = set(same_faces(gb, ga).tolist())
    return [k for k in range(gb.n_faces) if k not in kept]


# -- Merge Faces ---------------------------------------------------------------------------------


def _absorb(h: ShapeHandle, gb: FaceGraph, faces: list[int], tol_mm: float):
    """All faces onto the largest one's own surface, when they lie on it within the tolerance."""
    big = max(faces, key=lambda k: gb.area[k])
    surf = face_surface(h, big)
    P = sample_faces(h, [k for k in faces if k != big], max(SAMPLE_SHARE * tol_mm, 1e-4))
    if len(P) and float(surface_distance(surf, P).max()) > tol_mm:
        return None, "the other faces are not on the largest face's surface"
    return rebuild_faces(h, faces, surf, tol_mm)


def merge_faces(h: ShapeHandle, faces, tol_mm: float, method: str = "auto", *,
                in_parts: bool = True) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Faces ``faces`` (0-based, two or more) as one face (see the module notes); ``method``:
    ``auto``, ``exact``, ``join``, ``analytic``, ``freeform`` or ``parts``. ``join`` (and
    ``auto`` after ``exact``) joins B-spline faces whose surfaces share whole boundaries into one
    B-spline of their own poles (``kernel.edit_join``). ``parts`` (and ``auto`` when one surface
    cannot hold them, with ``in_parts``) merges a tube-like selection as its two sides
    (``edit.parts``)."""
    faces = sorted({int(k) for k in faces})
    gb = face_graph(h)
    op = "merge_faces"
    if len(faces) < 2:
        return _outcome(op, h, gb, None, "select two or more faces", faces, tol_mm)
    if method == "parts":
        return _merge_parts(h, gb, faces, tol_mm, [])
    tried = []
    if method in ("auto", "exact"):
        out, why = unify_same_domain(h, faces=faces)
        merged = gb.n_faces - len(out.index.faces) if out is not None else 0
        # Auto wants one face: a partial exact merge (some of the faces on one surface) goes on
        # to the refits; Exact delivers whatever lies on common surfaces
        if merged == len(faces) - 1 or (method == "exact" and merged > 0):
            what = ("exact: faces on one surface (UnifySameDomain)" if merged == len(faces) - 1
                    else f"exact: {merged} faces joined their neighbours on common surfaces")  # fmt: skip
            return _outcome(op, h, gb, out, "", faces, tol_mm, what)
        tried.append(f"exact: {why or 'the faces are not all on one surface'}")
        if method == "exact":
            return _outcome(op, h, gb, None, "; ".join(tried), faces, tol_mm)
    if method in ("auto", "join"):
        from ..kernel.edit_join import join_faces_surface

        surf, why = join_faces_surface(h, faces, tol_mm)
        if surf is not None:
            out, why = rebuild_faces(h, faces, surf, tol_mm)
            got = _outcome(op, h, gb, out, why, faces, tol_mm,
                           "joined exactly: one B-spline of the faces' own poles")  # fmt: skip
            if got[0] is not None:
                return got
            why = got[1].message
        tried.append(f"exact join: {why}")
        if method == "join":
            return _outcome(op, h, gb, None, "; ".join(tried), faces, tol_mm)
    if method == "auto":
        out, why = _absorb(h, gb, faces, tol_mm)
        if out is not None:
            got = _outcome(op, h, gb, out, "", faces, tol_mm, "onto the largest face's surface")
            if got[0] is not None:
                return got
            why = got[1].message
        tried.append(f"largest face's surface: {why}")
    sides = _sharp_sides(gb, faces)
    if sides > 1:  # one surface would round off an intended sharp edge
        tried.append(f"the faces form {sides} regions that meet at sharp edges (normals turning "
                     f"by more than {SHARP_DEG:g} degrees): merge each region apart")  # fmt: skip
        return _outcome(op, h, gb, None, "; ".join(tried), faces, tol_mm)
    kind = method if method in ("analytic", "freeform") else "auto"
    got = _one_surface(h, gb, faces, tol_mm, kind, False)
    if got[0] is None and method == "auto":  # the mesh's insides as data too (``refit.dense``)
        dense = _one_surface(h, gb, faces, tol_mm, kind, True)
        got = dense if dense[0] is not None else got
    if got[0] is None and method == "auto" and in_parts:
        return _merge_parts(h, gb, faces, tol_mm, [*tried, f"one surface: {got[1].message}"])
    if got[0] is None:
        msg = "; ".join([*tried, got[1].message])
        if "not valid" in got[1].message or "do not close" in got[1].message:
            msg += ("; the refitted surface holds the faces, but no valid solid was bounded by "
                    "the selection's boundary: select faces left out inside it (Tangent fills "
                    "enclosed islands), or merge it in parts")  # fmt: skip
        got = (None, replace(got[1], message=msg))
    return got


def _one_surface(h: ShapeHandle, gb: FaceGraph, faces: list[int], tol_mm: float, kind: str,
                 dense: bool) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """The faces refitted as one surface (``refit``; ``dense``: on the subdivided mesh) and
    rebuilt, with the outcome."""
    fit, why = refit(h, faces, tol_mm, kind, dense=dense)
    if fit is None:
        return _outcome("merge_faces", h, gb, None, why, faces, tol_mm)
    out, why = rebuild_faces(h, faces, make_surface(fit.kind, fit.params, fit.points), tol_mm)
    what = f"refit: {fit.kind}, largest vertex distance {fit.max_resid:.3g} mm"
    if fit.detail:
        what += f" ({fit.detail.get('route')}, {fit.detail.get('poles')} poles)"
    if dense:
        what += ", on the subdivided mesh"
    return _outcome("merge_faces", h, gb, out, why, faces, tol_mm, what, fit=dict(fit.detail))


def _sharp_sides(g: FaceGraph, faces: list[int], share: float = 0.05) -> int:
    """How many regions of more than ``share`` of the area the selection falls into when it is
    joined across its smooth edges only (normals turning by at most ``SHARP_DEG``): more than
    one means sharp edges separate them. Scattered steep edges of a coarse faceted surface do
    not part it (Tangent selection reaches across round them)."""
    sel = set(faces)
    adj: dict[int, list[int]] = {k: [] for k in faces}
    for j, fs in enumerate(g.edge_faces):
        if len(fs) == 2 and fs[0] in sel and fs[1] in sel and g.edge_angle[j] <= SHARP_DEG:
            adj[fs[0]].append(fs[1])
            adj[fs[1]].append(fs[0])
    total, seen, big = float(g.area[faces].sum()), set(), 0
    for f0 in faces:
        if f0 in seen:
            continue
        comp, stack = {f0}, [f0]
        while stack:
            for nb in adj[stack.pop()]:
                if nb not in comp:
                    comp.add(nb)
                    stack.append(nb)
        seen |= comp
        big += float(g.area[list(comp)].sum()) > share * total
    return big


def _merge_parts(h: ShapeHandle, gb: FaceGraph, faces: list[int], tol_mm: float, tried: list
                 ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Merge in parts (``edit.parts``): the shared-seam route, then side by side when it does
    not apply or its result fails the edit's tests (change, tolerances, validity)."""
    from .parts import merge_in_parts

    for shared in (True, False):
        out, why, info = merge_in_parts(h, faces, tol_mm, shared_seam=shared, graph=gb)
        if out is None:
            tried = [*tried, f"in parts ({info.get('route', 'side by side')}): {why}"]
            if not info:  # no two sides: the other route has none either
                break
        what = (f"in {len(info.get('parts', []))} parts, {info.get('route', '')} "
                f"({', '.join(info.get('methods', []))}); "
                f"{info.get('seam_edges_joined', 0)} seam edges joined")  # fmt: skip
        got = _outcome("merge_faces", h, gb, out, "; ".join(tried), faces, tol_mm, what, **info)
        if got[0] is not None:
            return got
        if out is not None:
            tried = [*tried, f"in parts ({info.get('route')}): {got[1].message}"]
    return _outcome("merge_faces", h, gb, None, "; ".join(tried), faces, tol_mm)


# -- Remove Extra Edges -------------------------------------------------------------------------


def remove_extra_edges(h: ShapeHandle, edges=None, tol_mm: float = 0.1,
                       angle_deg: float = SHARP_DEG) -> tuple[ShapeHandle | None, EditOutcome]:
    """Edges that shape nothing removed: first exactly (faces on one surface merged across them,
    edges on one curve joined: ``UnifySameDomain``; never across a sharp edge), then every run of
    edges between the same two faces turning smoothly from edge to edge, as one curve within the
    tolerance (a sharp boundary stays sharp: only the vertices along it go). ``edges`` (0-based):
    only these, else all."""
    gb = face_graph(h)
    pool = list(range(gb.n_edges)) if edges is None else sorted({int(j) for j in edges})
    # removing an edge between two faces merges them: never across a sharp edge; joining a run
    # of edges along one boundary keeps the edge (sharp or not) and drops only its vertices
    cand = [j for j in pool if np.isnan(gb.edge_angle[j]) or gb.edge_angle[j] <= angle_deg]
    cur, steps = h, []
    out, _ = unify_same_domain(h, edges=cand) if cand else (None, "")
    if out is not None and len(out.index.edges) < gb.n_edges:
        steps.append(f"exact: {gb.n_edges - len(out.index.edges)} edges")
        cur = out
    g = face_graph(cur) if cur is not h else gb
    keep = None if edges is None else carry_edges(gb, pool, g)
    runs = edge_chains(g, keep, angle_deg, g.edge_tangents)
    why = ""
    if runs:
        out, why, info = merge_edge_chains(cur, runs, tol_mm)
        if out is None:  # one run spoils the pass (a closed curve round a closed B-spline face,
            # a wire that would cross itself): the runs one at a time, failures skipped
            out, why, info = _runs_one_by_one(cur, g, keep, angle_deg, tol_mm)
        if out is not None:
            steps.append(f"{info['merged']} runs of edges as one curve each ("
                         f"{info.get('exact', 0)} joined exactly; largest distance "
                         f"{info['deviation_mm']:.3g} mm)")  # fmt: skip
            cur = out
    if cur is h:
        return _outcome("remove_extra_edges", h, gb, None, why or "no extra edges found", [],
                        tol_mm)  # fmt: skip
    return _outcome("remove_extra_edges", h, gb, cur, "", _touched(gb, pool), tol_mm,
                    "; ".join(steps))


# -- Remove Small Faces, Delete Face ---------------------------------------------------------------


def _rim_sign(g: FaceGraph, faces) -> int:
    """+1 when every edge between the faces and the rest is convex (a depression: removing it
    adds material), -1 when every one is concave (a protrusion), else 0."""
    sel = set(faces)
    signs = {int(g.edge_convex[j]) for j, fs in enumerate(g.edge_faces)
             if len(fs) == 2 and (fs[0] in sel) != (fs[1] in sel)}  # fmt: skip
    return 1 if signs == {1} else (-1 if signs == {-1} else 0)


def delete_faces(h: ShapeHandle, faces, tol_mm: float = 0.1
                 ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Faces removed and the gap closed by extending their neighbours
    (``BRepAlgoAPI_Defeaturing``); where they cannot be extended, by a new face over each hole
    (a plane or a patch tangent to the faces round it: ``edit_heal.fill_loops``). The change is
    intended: measured and reported, not held to the tolerance; but a result whose volume
    changes more than the region of the faces can hold is refused (``confined_change``)."""
    from ..kernel.edit_heal import fill_loops

    gb = face_graph(h)
    faces = sorted({int(k) for k in faces})
    if not faces:
        return _outcome("delete_faces", h, gb, None, "select faces to delete", faces, tol_mm)
    sign = _rim_sign(gb, faces)
    out, why = defeature(h, faces, sign)
    how, info = "neighbours extended (Defeaturing)", {}
    if out is None:
        from ..kernel.edit_blends import blend_faces
        from .heal import smooth_midpoints

        if set(faces) <= {b.face for b in blend_faces(h, gb, float("inf"))}:
            # a patch over the hole a fillet leaves only rounds the edge again
            return _outcome("delete_faces", h, gb, None, f"{why}; the faces are fillets and "
                            "their neighbours could not be extended to the sharp edge",
                            faces, tol_mm)  # fmt: skip
        out, why2, info = fill_loops(h, faces, tol_mm, smooth_midpoints(gb, faces))
        if out is not None:  # the patches, too, may change only the region of the faces
            ok, why2 = confined_change(h, faces, out, sign)
            out = out if ok else None
        how = f"filled: {info.get('planes', 0)} planes, {info.get('patches', 0)} patches"
        why = f"{why}; fill: {why2}" if out is None else ""
    return _outcome("delete_faces", h, gb, out, why, faces, tol_mm, how, removed=True,
                    intended=True, **info)  # fmt: skip


def remove_small_faces(h: ShapeHandle, faces=None, tol_mm: float = 0.1
                       ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Small and sliver faces (``select.small_faces``, or ``faces``) removed: all at once by
    ``Defeaturing``; else one by one, each by ``Defeaturing`` or merged with its largest smooth
    neighbour (Merge Faces)."""
    gb = face_graph(h)
    targets = small_faces(gb, tol_mm) if faces is None else sorted({int(k) for k in faces})
    op = "remove_small_faces"
    if not targets:
        return _outcome(op, h, gb, None, f"no face narrower than {tol_mm:g} mm", [], tol_mm)
    out, _ = defeature(h, targets)
    if out is not None:
        got = _outcome(op, h, gb, out, "", targets, tol_mm, "all at once (Defeaturing)",
                       removed=True)
        if got[0] is not None:
            return got
    cur, g, done, left = h, gb, 0, 0
    sig = np.c_[gb.area, gb.centre][targets]
    for s in sig[np.argsort(sig[:, 0])][:MAX_SMALL]:
        here = np.flatnonzero((np.abs(np.c_[g.area, g.centre] - s).max(axis=1)
                               <= _scale(s, g.centre)))  # fmt: skip
        if not len(here):
            continue
        k = int(here[0])
        nxt, _ = defeature(cur, [k])
        if nxt is None:
            nb = _smooth_neighbour(g, k)
            if nb is not None:
                nxt, _ = merge_faces(cur, [k, nb], tol_mm)
        if nxt is None:
            left += 1
            continue
        cur, g, done = nxt, face_graph(nxt), done + 1
    if not done:
        return _outcome(op, h, gb, None, "no small face could be removed", targets, tol_mm)
    return _outcome(op, h, gb, cur, "", targets, tol_mm, f"{done} removed one by one, {left} kept",
                    removed=True, n_removed=done, n_kept=left)


def _smooth_neighbour(g: FaceGraph, k: int) -> int | None:
    best, area = None, -1.0
    for j, fs in enumerate(g.edge_faces):
        if len(fs) == 2 and k in fs and not np.isnan(g.edge_angle[j]):
            o = fs[0] if fs[1] == k else fs[1]
            if g.edge_angle[j] <= SHARP_DEG and g.area[o] > area:
                best, area = o, float(g.area[o])
    return best


# -- Stitch, Split ---------------------------------------------------------------------------------


def stitch(h: ShapeHandle, tol_mm: float = 0.1) -> tuple[ShapeHandle | None, EditOutcome]:
    """Faces sewn within the tolerance (gaps closed, coincident edges joined) into one solid."""
    gb = face_graph(h)
    out, why, info = sew_shape(h, tol_mm)
    return _outcome("stitch", h, gb, out, why, [], tol_mm, "sewn (BRepBuilderAPI_Sewing)", **info)


SPLIT_MODES = ("plane", "two_points", "iso_u", "iso_v")


def split_face(h: ShapeHandle, face: int, point, normal=None, tol_mm: float = 0.1, *,
               mode: str = "plane", point2=None
               ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Face ``face`` (0-based) split: ``mode`` ``plane``, along its section with the plane
    through ``point`` with ``normal``; ``two_points``, along the plane through ``point`` and
    ``point2`` that contains the face's normal between them; ``iso_u`` / ``iso_v``, along the iso
    line of its surface through ``point`` (u or v constant). Only that face may change, and it
    must be divided."""
    from ..kernel.edit_split import face_normal_at, split_face_by_iso

    gb = face_graph(h)
    op, k = "split_face", int(face)
    if mode not in SPLIT_MODES:
        raise ValueError(f"mode must be one of {SPLIT_MODES}, got {mode!r}")
    p = np.asarray(point, float)
    if mode == "plane":
        out, why = split_face_by_plane(h, k, p, normal)
        how = "by a plane through the point"
    elif mode == "two_points":
        q = np.asarray(point2 if point2 is not None else p, float)
        n = face_normal_at(h, k, 0.5 * (p + q))
        cut = None if n is None else np.cross(q - p, n)
        if cut is None or float(np.linalg.norm(cut)) <= 1e-9 * max(1.0, float(np.abs(p).max())):
            return _outcome(op, h, gb, None, "pick two different points on the face", [k], tol_mm)
        out, why = split_face_by_plane(h, k, p, cut / np.linalg.norm(cut))
        how = "through two points"
    else:
        out, why = split_face_by_iso(h, k, p, mode[-1])
        how = f"along the {mode[-1]}-iso line through the point"
    if out is not None:
        ga = face_graph(out)
        if ga.n_faces <= gb.n_faces:
            out, why = None, "the cut does not divide the face"
        elif _unmatched(gb, ga, k, tol_mm):
            out, why = None, "the cut would change other faces too"
    return _outcome(op, h, gb, out, why, [k], tol_mm, f"split {how}")


def _unmatched(gb: FaceGraph, ga: FaceGraph, k: int, tol_mm: float) -> list[int]:
    """Faces of ``gb`` other than ``k`` with no face of ``ga`` of the same type, area and centre
    within the tolerance (an edge split at a new vertex and re-approximated moves a face's
    boundary by far less than the tolerance, and its area by far less than tolerance times
    perimeter)."""
    tb, ta = np.array(gb.face_type), np.array(ga.face_type)
    out = []
    for j in range(gb.n_faces):
        if j == k:
            continue
        da = np.abs(ga.area - gb.area[j]) <= max(0.01 * gb.area[j], tol_mm * gb.perimeter[j])
        dc = np.linalg.norm(ga.centre - gb.centre[j], axis=1) <= 10.0 * tol_mm
        if not (da & dc & (ta == tb[j])).any():
            out.append(j)
    return out


__all__ = [
    "EditOutcome",
    "carry_edges",
    "change_mm",
    "delete_faces",
    "merge_faces",
    "remove_extra_edges",
    "remove_small_faces",
    "same_faces",
    "SPLIT_MODES",
    "split_face",
    "stitch",
]

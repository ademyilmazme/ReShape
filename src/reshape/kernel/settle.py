"""``surfnet.settle`` on the converted copy of a reference: read, change, check (report 39).

The reference itself is never touched. The changes are written to a copy of the converted shape and
kept only where the kernel finds no face invalid that was valid before; otherwise the edges of
such a face stay as they were, with their vertices. A face whose trimming curves now pass the end
of its surface gets the same surface continued that far. Tolerances are proven afterwards.

How far edges lie from their faces is reported for all of them: also for those that stay, seams
among them, and where nothing could be changed.

``solved_trims`` does the same for the trimming curves alone, on the faces of a solved network."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_FORWARD
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

from ..geometry.bcurve import Curve
from ..geometry.bspline import Patch, extend_domain
from ..surfnet import Skeleton
from ..surfnet.settle import (
    GAIN,
    N_LOOK,
    NEAR_MM,
    PAST,
    FaceUse,
    FileEdge,
    Memory,
    Settled,
    continued,
    in_step,
    measured,
    reach,
    settle,
)
from .certify import pcurve_form
from .checks import vertex_positions
from .convert import NurbsModel, box_shift, edge_curves, patch_to_geom, stored_pcurves
from .guard import occ_guard
from .pcurves import measure_tolerances
from .realize import curve_to_geom, invalid_faces, trim_to_geom
from .shapes import ShapeHandle

ROUNDS = 4  # of leaving out the edges of faces that became invalid; then nothing is changed
NOTED_MM = 1e-4  # an edge farther from its faces is reported, worth a move or not: how far it may
# be depends on the target of the run, 0.000125 mm at the finest one (``morph_path.APART_SHARE``)


def _on_face(model: NurbsModel, e: int, k: int) -> list[FaceUse]:
    """Edge ``e`` on face ``k`` (a seam twice), its trimming curves in the period of the patch."""
    pcs, (a, b) = stored_pcurves(model.edge(e), model.face(k))
    out = []
    for pc in pcs:

        def at(t: np.ndarray, pc=pc) -> np.ndarray:
            return np.array([pc.Value(float(x)).Coord() for x in t]).reshape(-1, 2)

        shift = box_shift(at(np.linspace(a, b, 33)), model.patches[k], model.periods[k])
        form = pcurve_form(pc)
        out.append(FaceUse(k, model.patches[k], lambda t, at=at, shift=shift: at(t) + shift,
                           np.empty(0) if form is None else form.breaks()))  # fmt: skip
    return out


def _file_edges(
    model: NurbsModel, reference: ShapeHandle
) -> tuple[dict[int, FileEdge], set[int], dict[int, float]]:
    """The edges between two different faces, with the tolerances of the file; the vertices that
    stay: those of seams, poles, open edges and edges of more than two faces; and how far these
    edges, which stay as well, are from their faces."""
    idx, ref = model.handle.index, reference.index
    edges: dict[int, FileEdge] = {}
    fixed: set[int] = set()
    stay: dict[int, float] = {}
    of_vertex = [float(BRep_Tool.Tolerance(ref.vertex(v))) for v in ref.vertices]
    faces: dict[int, float] = {}  # the farthest an edge of a face may move, or is from its image
    for e, ec in edge_curves(model).items():
        if ec.curve is None:
            fixed |= {ec.v0, ec.v1}
            continue
        on = idx.edge_faces[e]
        tol = float(BRep_Tool.Tolerance(ref.edge(ref.edges[e])))
        uses = tuple(use for k in dict.fromkeys(on) for use in _on_face(model, e, k))
        edge = FileEdge(ec.curve, ec.a, ec.b, ec.v0, ec.v1, uses, tol)
        if len(on) != 2 or on[0] == on[1]:
            fixed |= {ec.v0, ec.v1}
            stay[e] = measured(edge)
            continue
        edges[e] = edge
        t = np.linspace(ec.a, ec.b, N_LOOK)
        P = ec.curve.evaluate(t)
        for use in uses:
            gap = np.linalg.norm(use.patch.evaluate(*use.trim(t).T) - P, axis=1).max()
            faces[use.face] = max(faces.get(use.face, 0.0), tol, of_vertex[ec.v0],
                                  of_vertex[ec.v1], float(gap))  # fmt: skip
    patches = {k: continued(model.patches[k], model.periods[k], mm) if mm > NEAR_MM
               else model.patches[k] for k, mm in faces.items()}  # fmt: skip
    for e, edge in edges.items():
        uses = tuple(replace(use, patch=patches[use.face]) for use in edge.uses)
        edges[e] = replace(edge, uses=uses)
    return edges, fixed, stay


def _written(
    model: NurbsModel, new: Settled, needs: dict[int, tuple[list, float]]
) -> tuple[ShapeHandle, dict[int, Patch]]:
    """A copy of the converted shape with the changes and their tolerances, and the patches of the
    faces that had to be continued. ``needs``: per edge the curves it was measured with in an
    earlier round, and the tolerance they need."""
    work = model.handle.copy_for_update()
    idx, bld, loc = work.index, BRep_Builder(), TopLoc_Location()
    for v, p in new.vertices.items():
        vert = idx.vertex(idx.vertices[v])
        bld.UpdateVertex(vert, gp_Pnt(*map(float, p)), BRep_Tool.Tolerance(vert))
    changed = sorted(set(new.curves) | {e for e, _ in new.trims})
    for e in changed:
        edge = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
        a, b = BRep_Tool.Range(edge)
        tol = BRep_Tool.Tolerance(edge)
        if e in new.curves:
            bld.UpdateEdge(edge, curve_to_geom(new.curves[e]), loc, tol)
        for k in idx.edge_faces[e]:
            if (e, k) in new.trims:
                bld.UpdateEdge(edge, trim_to_geom(new.trims[(e, k)]), idx.face(idx.faces[k]), tol)
        bld.Range(edge, a, b)
        bld.SameRange(edge, True)
        bld.SameParameter(edge, True)
    renewed: dict[int, list[int]] = {}
    for e, k in sorted(new.trims):
        renewed.setdefault(k, []).append(e)
    longer = {k: patch for k, on in renewed.items()
              if (patch := _holding(idx, k, on, model.patches[k])) is not None}  # fmt: skip
    curves = {e: [new.curves.get(e), *(new.trims.get((e, k)) for k in idx.edge_faces[e])]
              for e in changed}  # fmt: skip
    known = {
        e: needs[e][1]
        for e, on in curves.items()
        if e in needs and all(a is b for a, b in zip(needs[e][0], on, strict=True))
    }
    measure_tolerances(work, changed, new.vertices, known)
    needs.update({e: (on, known[e]) for e, on in curves.items()})
    return work, longer


def _holding(idx, k: int, renewed: list[int], patch: Patch) -> Patch | None:
    """Continue the surface of face ``k`` to where the ``renewed`` trimming curves reach; ``None``
    when it holds them. All its edges keep their trimming curves."""
    face = idx.face(idx.faces[k])
    lo, hi = np.array([patch.u_range, patch.v_range]).T
    past = PAST * (hi - lo)
    least, most = lo.copy(), hi.copy()

    def trims(e: int):
        edge = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
        return edge, *stored_pcurves(edge, face)

    for e in renewed:
        _, pcs, (a, b) = trims(e)
        for form in filter(None, map(pcurve_form, pcs)):
            if (form.poles < lo - past).any() or (form.poles > hi + past).any():
                p, q = form.reach(a, b)
                least, most = np.minimum(least, p), np.maximum(most, q)
    if (least >= lo - past).all() and (most <= hi + past).all():
        return None
    lo, hi = np.where(least < lo - past, least, lo), np.where(most > hi + past, most, hi)
    uses = [trims(e) for e, faces in enumerate(idx.edge_faces) if k in faces]
    new = extend_domain(patch, *np.column_stack([lo, hi]).ravel().tolist())
    surface, bld, loc = patch_to_geom(new), BRep_Builder(), TopLoc_Location()
    bld.UpdateFace(face, surface, loc, BRep_Tool.Tolerance(face))
    for edge, pcs, (a, b) in uses:
        bld.UpdateEdge(edge, *pcs, surface, loc, BRep_Tool.Tolerance(edge))
        bld.Range(edge, a, b)
    return new


def settle_edges(model: NurbsModel, reference: ShapeHandle) -> NurbsModel:
    """The converted shape with its loose edges on their faces and their trimming curves in step,
    and what was changed and what is left (``settled``: empty where every edge is within
    ``NOTED_MM`` of its faces and nothing was changed)."""
    with occ_guard("settle_edges"):
        edges, fixed, gaps = _file_edges(model, reference)
        X = vertex_positions(model.handle)
        ref = reference.index
        tol = {v: float(BRep_Tool.Tolerance(ref.vertex(ref.vertices[v]))) for v in range(len(X))}
        memory, needs = Memory(), {}
        for _ in range(ROUNDS):
            new = settle(edges, X, tol, fixed, memory)
            gaps = {e: look.gap for e, look in memory.look.items()} | gaps  # all, the first time
            if not (new.curves or new.trims):
                why = "" if new.agreed else "the moves of edges that meet did not come to rest"
                return replace(model, settled=_report(model, new, X, gaps, why))
            work, longer = _written(model, new, needs)
            around = {k for e in (*new.curves, *(e for e, _ in new.trims))
                      for k in work.index.edge_faces[e]}  # fmt: skip
            spoiled = invalid_faces(work, around)
            spoiled = set(spoiled) - set(invalid_faces(model.handle, spoiled))
            if not spoiled:
                patches = tuple(longer.get(k, p) for k, p in enumerate(model.patches))
                return replace(model, handle=work, patches=patches,
                               settled=_report(model, new, X, gaps))  # fmt: skip
            for e in [e for e, x in edges.items() if spoiled & {u.face for u in x.uses}]:
                fixed |= {edges[e].v0, edges[e].v1}
                del edges[e]
        why = f"faces were still invalid after {ROUNDS} rounds of leaving edges out"
        return replace(model, settled=_report(model, Settled(), X, gaps, why))


def solved_trims(
    model: NurbsModel, skeleton: Skeleton, morphed: Sequence[Patch], faces: Collection[int]
) -> tuple[dict[tuple[int, int], Curve], dict[int, tuple[float, float]], dict[int, np.ndarray]]:
    """New trimming curves, by edge and face, for the solved ``faces`` that miss their edges, how
    far these faces are from their edges with the old ones and with the new ones, and the ranges
    ``(u0, u1, v0, v1)`` of surfaces that have to go on a little: only for faces whose largest gap
    falls (``GAIN``).

    A face is solved for the points of its edges at the parameters the reference has them at.
    What it misses there can lie along the surface, and is no gap then: the edge is on the face,
    beside its trimming curve (SimJEB 268, face 16: 0.0316 mm apart, and 0.0082 mm from the
    surface). Seams, poles and their vertices keep what they have."""
    idx, edges, fixed = model.handle.index, {}, set()
    with occ_guard("solved_trims"):
        for e, ec in edge_curves(model).items():
            on = idx.edge_faces[e]
            if not (mine := [k for k in dict.fromkeys(on) if k in faces]):
                continue
            if ec.curve is None or len(on) != 2 or on[0] == on[1]:
                fixed |= {ec.v0, ec.v1}
                continue
            s = skeleton.edges[e]
            uses = tuple(replace(u, patch=morphed[k]) for k in mine for u in _on_face(model, e, k))
            edges[e] = FileEdge(s.curve, s.a, s.b, s.v0, s.v1, uses, 0.0)
        trims, gaps = in_step(edges, skeleton.vertices, fixed)
    most = {}
    for (_, k), (old, new) in gaps.items():
        most[k] = max(most.get(k, (0.0, 0.0))[0], old), max(most.get(k, (0.0, 0.0))[1], new)
    most = {k: (old, new) for k, (old, new) in most.items() if new < GAIN * old}
    trims, longer = {use: c for use, c in trims.items() if use[1] in most}, {}
    for (_, k), trim in trims.items():
        lo, hi = longer.get(k, np.array([morphed[k].u_range, morphed[k].v_range]).T)
        least, far = reach(trim)
        past = PAST * (hi - lo)
        if (least < lo - past).any() or (far > hi + past).any():
            longer[k] = np.array([np.minimum(lo, least), np.maximum(hi, far)])
    return trims, most, {k: box.T.ravel() for k, box in longer.items()}


def _report(
    model: NurbsModel, new: Settled, X: np.ndarray, gaps: dict[int, float], given_up: str = ""
) -> dict[str, Any]:
    """What was changed and what is left; ``gaps``: how far every edge was from its faces."""
    apart = {e: (g, g) for e, g in gaps.items()} | new.gap_mm
    left = sorted(((g, e) for e, (_, g) in apart.items()), reverse=True)
    if not (new.curves or new.trims or (left and left[0][0] > NOTED_MM)):
        return {}
    names, curves = model.handle.index.edges, edge_curves(model) if new.curves else {}
    moved = 0.0
    for e, c in new.curves.items():
        t = np.linspace(curves[e].a, curves[e].b, 65)
        d = np.linalg.norm(c.evaluate(t) - curves[e].curve.evaluate(t), axis=1)
        moved = max(moved, float(d.max()))
    return {
        "edges_moved": len(new.curves),
        "edge_move_max_mm": moved,
        "vertices_moved": len(new.vertices),
        "vertex_move_max_mm": max(
            (float(np.linalg.norm(p - X[v])) for v, p in new.vertices.items()), default=0.0),
        "trimming_curves_renewed": len(new.trims),
        "gap_before_max_mm": max((g for g, _ in apart.values()), default=0.0),
        "gap_after_max_mm": left[0][0] if left else 0.0,
        "largest_left_mm": {names[e]: g for g, e in left if g > NOTED_MM},  # all of them
        "given_up": given_up,  # why nothing was changed though it was tried
    }  # fmt: skip


__all__ = ["settle_edges", "solved_trims"]

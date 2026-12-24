"""Reference topology looked at before anything is computed on it (report 39).

A reference whose shell is open cannot give a solid, whatever the morph does. ``join_open_edges``
handles the one case that is a matter of bookkeeping only: two open edges that are the same curve
within the tolerances the file already states, stored twice instead of shared (SimJEB 630: edges
123 and 186, 0.19 mm long, less than 1e-11 mm apart, on the only two faces with a free boundary).
They become one edge, a closed shell becomes a solid, and no tolerance is raised beyond the ones
of the two edges and their ends, whatever another edge of the part states. A part keeps the
solids of its file, however many there are and whatever cavities they have; one without a solid gets
those its closed shells are the borders of. Any other opening is a missing or incompatible piece of
the reference and is reported, not closed."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCC.Core.BRepLib import breplib
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SHAPE, TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shell, TopoDS_Solid
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .checks import (
    analyzer_report,
    closure_report,
    entity_tolerances,
    tolerance_report,
    vertex_positions,
)
from .guard import occ_guard
from .queries import bounding_box
from .shapes import ShapeHandle
from .shells import nested_solids, sheets

N_COMPARE = 65  # points of an edge compared with another edge
MAX_OPEN = 400  # more open edges are a surface model, not a slip in a solid


def open_edges(handle: ShapeHandle) -> list[int]:
    """0-based edges with a single face use that are neither degenerate nor a seam."""
    idx = handle.index
    return [e for e, faces in enumerate(idx.edge_faces)
            if len(faces) == 1 and not idx.flags[(e, faces[0])].degenerate
            and not idx.flags[(e, faces[0])].seam]  # fmt: skip


def _points(handle: ShapeHandle, e: int) -> np.ndarray:
    edge = handle.index.edge(handle.index.edges[e])
    a, b = BRep_Tool.Range(edge)
    curve = BRepAdaptor_Curve(edge)
    return np.array([curve.Value(float(t)).Coord() for t in np.linspace(a, b, N_COMPARE)])


def _to_chain(P: np.ndarray, Q: np.ndarray) -> float:
    """Largest distance of the points ``P`` from the polyline ``Q``."""
    a, d = Q[:-1], np.diff(Q, axis=0)
    s = np.einsum("pij,ij->pi", P[:, None] - a[None], d) / np.maximum((d**2).sum(1), 1e-300)
    foot = a[None] + np.clip(s, 0.0, 1.0)[..., None] * d[None]
    return float(np.linalg.norm(P[:, None] - foot, axis=2).min(1).max())


def same_curve_pairs(handle: ShapeHandle) -> tuple[list[tuple[int, int, float]], list[int]]:
    """``(pairs, others)``: open edges that coincide with exactly one other open edge within the
    larger of their two tolerances, with their distance, and the remaining open edges."""
    free = open_edges(handle)
    idx = handle.index
    if not free or len(free) > MAX_OPEN:
        return [], free
    P = {e: _points(handle, e) for e in free}
    tol = {e: BRep_Tool.Tolerance(idx.edge(idx.edges[e])) for e in free}
    lo = np.array([P[e].min(0) for e in free])
    hi = np.array([P[e].max(0) for e in free])
    match: dict[int, list[tuple[int, float]]] = {}
    for i, e in enumerate(free):
        for j in range(i + 1, len(free)):
            f, limit = free[j], max(tol[e], tol[free[j]])
            if max(np.abs(lo[i] - lo[j]).max(), np.abs(hi[i] - hi[j]).max()) > 2.0 * limit:
                continue
            ends = min(np.linalg.norm(P[e][[0, -1]] - q, axis=1).max()
                       for q in (P[f][[0, -1]], P[f][[-1, 0]]))  # fmt: skip
            # the chords leave their curves alike; the ends decide between arcs of one circle
            gap = float(max(ends, _to_chain(P[e], P[f]), _to_chain(P[f], P[e])))
            if gap <= limit:
                match.setdefault(e, []).append((f, gap))
                match.setdefault(f, []).append((e, gap))
    pairs = [(e, m[0][0], m[0][1]) for e, m in sorted(match.items())
             if len(m) == 1 and e < m[0][0] and len(match[m[0][0]]) == 1]  # fmt: skip
    used = {e for p in pairs for e in p[:2]}
    return pairs, [e for e in free if e not in used]


def _each(shape, kind, outside=TopAbs_SHAPE) -> list:
    """The sub-shapes of a kind; those within one of the kind ``outside`` are left out."""
    out, ex = [], TopExp_Explorer(shape, kind, outside)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _with_solids(given, sew: BRepBuilderAPI_Sewing):
    """The sewn shape, which has no solids, with those of ``given``: each of the shells its
    own faces are in now, those of its cavities too, on the side of them it was on. ``None`` when a
    face cannot be told from the sewn ones. Where ``given`` has no solids: those that its shells are
    the borders of, once all of them are closed and no two of them meet."""
    sewn, solids, bld = sew.SewedShape(), _each(given, TopAbs_SOLID), BRep_Builder()
    shells, faces, home = _each(sewn, TopAbs_SHELL), TopTools_IndexedMapOfShape(), {}
    for face in _each(sewn, TopAbs_FACE, TopAbs_SHELL):  # a ball comes back without its shell
        shell = TopoDS_Shell()
        bld.MakeShell(shell)
        bld.Add(shell, face)
        shell.Closed(BRep_Tool.IsClosed(shell))
        shells.append(shell)
    if not solids:
        closed = all(BRep_Tool.IsClosed(shell) for shell in shells)
        bodies = nested_solids(shells) if closed else None
        return sewn if bodies is None else _together(bodies)
    for i, shell in enumerate(shells):
        for f in _each(shell, TopAbs_FACE):
            home[faces.Add(f)] = i, f.Orientation()
    out, used = [], set()
    for old in solids:
        way: dict[int, int] = {}  # of the shells: positive where the faces look the same way
        for f in _each(old, TopAbs_FACE):
            if (at := faces.FindIndex(sew.ModifiedSubShape(f))) not in home:
                return None
            i, now = home[at]
            way[i] = way.get(i, 0) + (1 if now == f.Orientation() else -1)
        solid = TopoDS_Solid()
        bld.MakeSolid(solid)
        for i, same in way.items():
            bld.Add(solid, shells[i] if same > 0 else shells[i].Reversed())
        breplib.OrientClosedSolid(solid)
        out.append(solid)
        used |= way.keys()
    return _together(out + [shell for i, shell in enumerate(shells) if i not in used])


def _together(shapes: list):
    if len(shapes) == 1:
        return shapes[0]
    whole, bld = TopoDS_Compound(), BRep_Builder()
    bld.MakeCompound(whole)
    for x in shapes:
        bld.Add(whole, x)
    return whole


def _joint_raised(old: ShapeHandle, new: ShapeHandle, pairs) -> bool:
    """Does the shared edge of a pair, or a vertex at its ends, state more than the larger
    tolerance of the two edges and of their ends did?"""
    V, W = vertex_positions(old), vertex_positions(new)
    before, after = entity_tolerances(old), entity_tolerances(new)
    tol = np.array([before[v] for v in old.index.vertices])
    got = np.array([after[v] for v in new.index.vertices])
    middle = np.array([_points(new, e)[N_COMPARE // 2] for e in range(len(new.index.edges))])
    for a, b, _ in pairs:
        P = [_points(old, e) for e in (a, b)]
        stated = max(before[old.index.edges[e]] for e in (a, b))
        ends = np.vstack([p[[0, -1]] for p in P])
        apart = np.linalg.norm(V[:, None] - ends[None], axis=2).min(axis=1)
        limit = max(stated, tol[apart <= 2.0 * stated].max(initial=0.0))
        limit = limit * (1 + 1e-9) + 1e-9
        near = np.linalg.norm(W[:, None] - ends[None], axis=2).min(axis=1) <= 2.0 * limit
        shared = np.flatnonzero(
            np.linalg.norm(middle - P[0][N_COMPARE // 2], axis=1) <= 2.0 * limit
        )
        edges = [after[new.index.edges[e]] for e in shared]
        if max([*edges, got[near].max(initial=0.0)]) > limit:
            return True
    return False


def join_open_edges(
    handle: ShapeHandle, stated: Callable[[], ShapeHandle] | None = None
) -> tuple[ShapeHandle, dict[str, Any]]:
    """``(handle, report)``: the reference with its doubled edges shared, or the same handle when
    there is nothing to join or the joined shape is not better in every respect checked here:
    the same faces, as many solids, closed shells, none of them newly without a solid, valid, no
    larger tolerance at a joint or anywhere. ``stated`` gives the same shape with the solids of its
    file (``read_step`` without ``repair_solids``): in ``handle`` the shell with a doubled edge has
    lost its solid, and nothing tells the wall of its cavity from a body inside it. What is in no
    solid there is a surface, and may have doubled edges as well."""
    idx = handle.index
    n_open = len(open_edges(handle))
    report: dict[str, Any] = {"open_edges": n_open, "joined": [], "left_open": []}
    if not n_open:
        return handle, report
    pairs, others = same_curve_pairs(handle)
    report["left_open"] = [idx.edges[e] for e in others[:50]]
    if not pairs or others:
        report["note"] = "open edges without a counterpart: the reference has an opening"
        return handle, report
    gap = max(g for *_, g in pairs)
    given, lost = (handle, True) if stated is None else (stated(), False)
    with occ_guard("join_open_edges"):
        sew = BRepBuilderAPI_Sewing(max(1.5 * gap, 1e-6))
        sew.SetSameParameterMode(False)
        work = given.copy_for_update().shape  # the given shape is never changed
        sew.Add(work)
        sew.Perform()
        shape = _with_solids(work, sew)
    if shape is None:
        report["note"] = "joining the doubled edges does not keep the faces of the reference"
        return handle, report
    new = ShapeHandle.from_shape(shape, f"joined:{handle.origin}", prefix=idx.prefix)
    before, after = tolerance_report(handle), tolerance_report(new)
    solids = given.index.counts["solids"]
    same = (
        len(new.index.faces) == len(idx.faces)
        and (not solids or new.index.counts["solids"] == solids)
        and sheets(new.shape, closed=lost) <= sheets(given.shape, closed=lost)
        and new.index.surface_type_counts() == idx.surface_type_counts()
        and bool(np.allclose(bounding_box(new).lo, bounding_box(handle).lo, atol=1e-6))
        and bool(np.allclose(bounding_box(new).hi, bounding_box(handle).hi, atol=1e-6))
    )
    closure = closure_report(new)
    closed = not closure.free_edges and not closure.non_manifold_edges
    raised = after.max_mm > before.max_mm * (1 + 1e-9) + 1e-9
    if not same or not closed or raised or not analyzer_report(new).valid:
        report["note"] = "joining the doubled edges does not close the reference"
        return handle, report
    if _joint_raised(handle, new, pairs):
        report["note"] = "one edge for both would need a larger tolerance than the two state"
        return handle, report
    report["joined"] = [
        {"edges": [idx.edges[a], idx.edges[b]], "distance_mm": g} for a, b, g in pairs
    ]
    return new, report


__all__ = ["join_open_edges", "open_edges", "same_curve_pairs"]

"""Where the outline of a face crosses itself (report 42).

The kernel names edges that cross, but not where that lies within the tolerance of a vertex. A
corner is where fitted surfaces meet, up to 0.1 mm beside its mesh vertex, and on a fine mesh that
may be beyond the next points of its edges. These then turn back at once and cross, 0.02 to 0.1 mm
from a corner whose tolerance is 0.05 mm. The face is valid for the kernel, and yet no mesher can
triangulate it: of 32 such faces of a turbine blade thirteen got no triangles at all, and one got
four for 6.7 mm^2.

So the trimming curves are looked at themselves, as polygons (``outline``). Loops at a corner of
0.007 mm did no harm, but one of 0.006 mm did; those of less than ``LOOP`` of the sewing tolerance
are left alone.

A cone goes on beyond its apex, turned round. The two halves of a flat one are close together there,
and an edge that passes the apex may be nearer to the wrong one: its trimming curve jumps over
(``past_apex``)."""

from __future__ import annotations

from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepCheck import BRepCheck_Wire
from OCC.Core.BRepTools import breptools
from OCC.Core.GeomAbs import GeomAbs_Cone
from OCC.Core.TopAbs import TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Edge, topods

from .buildface import state_gaps
from .checks import face_status
from .outline import Use, trim_outline

LOOP = 0.1  # of the sewing tolerance: smaller loops are none
MOST = 2_000_000  # pairs of segments looked at together
INSIDE = 1e-9  # share of a segment: a crossing closer than this to its end is that end
SAME_MM = 1e-6  # two curves this close at one parameter are one


def crossed(face, most_mm: float) -> list | None:
    """The edges where the wires of the face cross themselves in the surface's parameters, as far as
    the kernel names them; ``None`` when no wire does. ``most_mm``: for ``state_gaps``."""
    if "UnorientableShape" not in face_status(face):
        return None
    state_gaps(face, most_mm)
    if "UnorientableShape" not in face_status(face):
        return None
    out, ex = [], TopExp_Explorer(face, TopAbs_WIRE)
    while ex.More():
        pair = TopoDS_Edge(), TopoDS_Edge()
        if BRepCheck_Wire(topods.Wire(ex.Current())).SelfIntersect(face, *pair):
            out += [e for e in pair if not e.IsNull()]
        ex.Next()
    return out


def past_apex(face) -> bool:
    """Is a border of the face partly on the half of its cone beyond the apex? The kernel finds
    nothing wrong with that, but the face goes over itself there, and the border has a jump: 0.4 mm
    from its edge on a turbine blade, in a millionth of its length."""
    on = BRepAdaptor_Surface(face, False)
    if on.GetType() != GeomAbs_Cone:
        return False
    S, cone = trim_outline(face, breptools.UVBounds(face))[0], on.Cone()
    return bool(len(S)) and float(
        (cone.RefRadius() + S[..., 1] * np.sin(cone.SemiAngle())).min()) < -SAME_MM  # fmt: skip


def segment_crossings(S: np.ndarray) -> np.ndarray:
    """The pairs of the plane segments ``S`` ``(n, 2, 2)`` that cross between their ends, and where
    on the first: rows ``(i, j, share of i)`` with ``i < j``."""
    out = [np.zeros((0, 3))]
    lo, hi = S.min(axis=1), S.max(axis=1)
    size = np.maximum(hi.max(axis=0) - lo.min(axis=0), 1e-300)
    k = int(((hi - lo) / size).sum(axis=0).argmin())  # the way in which they overlap the least
    order = np.argsort(lo[:, k], kind="stable")
    lo, hi, X = lo[order], hi[order], S[order]
    n = np.searchsorted(lo[:, k], hi[:, k], side="right") - np.arange(len(S)) - 1
    total, a = np.cumsum(n), 0
    while a < len(S):
        b = int(np.searchsorted(total, (total[a - 1] if a else 0) + MOST, side="right"))
        c = n[a : max(a + 1, b)]
        i = np.repeat(np.arange(a, a + len(c)), c)
        j = i + 1 + np.arange(len(i)) - np.repeat(np.cumsum(c) - c, c)
        a += len(c)
        ok = (lo[i, 1 - k] <= hi[j, 1 - k]) & (lo[j, 1 - k] <= hi[i, 1 - k])
        i, j = i[ok], j[ok]
        r, s, w = X[i, 1] - X[i, 0], X[j, 1] - X[j, 0], X[j, 0] - X[i, 0]
        d = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
        one = np.where(d == 0.0, 1.0, d)
        t = (w[:, 0] * s[:, 1] - w[:, 1] * s[:, 0]) / one
        u = (w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0]) / one
        ok = (d != 0.0) & (np.minimum(t, u) > INSIDE) & (np.maximum(t, u) < 1.0 - INSIDE)
        i, j, t, u = order[i[ok]], order[j[ok]], t[ok], u[ok]
        out.append(np.c_[np.minimum(i, j), np.maximum(i, j), np.where(i < j, t, u)])
    return np.concatenate(out)


def crossings(face, sew_mm: float) -> list[tuple[Any, Any]]:
    """The pairs of edges of the face whose trimming curves cross, but where they only make a loop
    at their corner that is no larger than ``LOOP`` of the sewing tolerance ``sew_mm``; an edge with
    itself where it makes a larger one."""
    S, _sag, uses = trim_outline(face, breptools.UVBounds(face))
    if not len(S):
        return []
    surface, of = BRep_Tool.Surface(face), np.full(len(S), -1)
    for k, use in enumerate(uses):
        of[use.first : use.last] = k

    def at(q: np.ndarray) -> np.ndarray:
        return np.array(surface.Value(float(q[0]), float(q[1])).Coord())

    found = set()
    for i, j, t in segment_crossings(S).tolist():
        i, j = int(i), int(j)
        pair = int(of[i]), int(of[j])  # (in this order: the segments follow the edges)
        if min(pair) < 0 or pair in found:  # (across the gap at a corner; known)
            continue
        x = at(S[i, 0] + t * (S[i, 1] - S[i, 0]))
        if _loop(S, uses, i, j, *pair, x, at) > LOOP * sew_mm:
            found.add(pair)
    return [(uses[p].edge, uses[q].edge) for p, q in sorted(found)]


def _loop(S: np.ndarray, uses: list[Use], i: int, j: int, p: int, q: int, x: np.ndarray,
          at) -> float:  # fmt: skip
    """How far the outline gets from the crossing ``x`` of segment ``i`` (of the use ``p``) with
    ``j`` (of ``q``) on the way from there to there: along one curve, or over a corner of both. The
    shorter way, ``inf`` without one."""
    a, b = uses[p], uses[q]
    ways = []
    if p == q:
        ways.append(S[i + 1 : j + 1, 0])
        if a.before[0] == p:  # (a closed one: also over its start)
            ways.append(np.r_[S[a.first : i + 1, 0], S[j:a.last, 1]])
    else:
        for (other, end), mine in ((a.before, S[a.first : i + 1, 0]), (a.after, S[i : a.last, 1])):
            if other == q:
                ways.append(np.r_[mine, S[b.first : j + 1, 0] if end == 0 else S[j : b.last, 1]])
    return min((max(float(np.linalg.norm(at(e) - x)) for e in way) for way in ways), default=np.inf)


def whose(edge, own: list, edges: dict) -> list:
    """Which of the vertex chains ``own`` of a region ``edge`` of its face is made of (``edges``: by
    chain). The kernel's repair of a face cuts edges where they cross and where the seam is; the
    parts keep the curve and its parameters."""
    curve, a, b = BRep_Tool.Curve(edge)
    middle, out = 0.5 * (a + b), []
    for k in own if curve is not None else ():
        if edges[k].IsSame(edge):
            return [k]
        c, first, last = BRep_Tool.Curve(edges[k])
        if first <= middle <= last and c.Value(middle).Distance(curve.Value(middle)) < SAME_MM:
            out.append(k)
    return out


__all__ = ["crossed", "crossings", "past_apex", "segment_crossings", "whose"]

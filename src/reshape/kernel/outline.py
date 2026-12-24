"""The trimming curves of a face as polygons in (u, v) that close up (S4, 1.1).

Each segment has a bound of its curve's distance from it (``curvehull``). The outline only decides
which patches of the surface are examined, never a distance: a patch is kept when a point of its
rectangle lies inside (even-odd rule) or a segment, grown by its bound, meets it.

The even-odd rule means nothing for an outline that is open. Two curves of a valid face meet at
their vertex only within its tolerance (SimJEB 515, face 78, re-imported: 1e-4 apart in v), and the
strip between their ends, right across the face, then changes sides: patches 0.046 mm beyond the
face were examined as part of it, or a strip of the face itself was examined by nobody. So the ends
that meet at a vertex are joined by a segment. That is right as long as the segment stays at the
vertex; where it does not (curves in different periods, a wire that is not sewn) there is no
outline, and all of the surface is examined.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .curvehull import bezier_pieces, lines, parameters, pcurve_spline

PCURVE_SAMPLES = 768  # of a pcurve without a Bezier form, uniform in its parameter
TRIM_SAG_REL = 2e-5  # largest distance of the trimming polygon, of the (u, v) ranges
# ... and in mm: the domain test grows the polygon by its sag, so two faces that continue each
# other overlap by as much, which must stay well below ``sharedband.TIGHT_MM``
TRIM_SAG_MM = 5e-5
# ... and less towards the ends of a trimming curve. Two edges that leave a corner in one direction
# are r^2 / 2R apart at the distance r, and so are two faces that share nothing but the corner:
# polygons 5e-5 mm off overlap up to 0.025 mm from it (SimJEB 268, report 39). Per r^2, in 1/mm:
TRIM_OPENS = 0.002  # half of what ``sharedband.opening`` asks for
TRIM_LEAST_MM = 2.5e-4  # r counts as this at least: half of ``sharedband.TIGHT_MM``
CLOSE_GAP_REL = 1e-3  # ends of two curves this close, of the (u, v) ranges, are one corner
NEAR_POINTS = 9  # of a longer segment that has to stay at its vertex


class Use(NamedTuple):
    """One trimming curve of a face."""

    edge: Any  # whose curve it is (``bezier.face_patches``: its index)
    first: int  # its segments of the outline
    last: int  # ... to before this one
    params: np.ndarray  # the curve's own parameters at their ends (nan: not known)
    before: tuple[int, int]  # the use that goes on at its first end, and at which end of that
    after: tuple[int, int]  # ... at its last end


def trim_outline(face, bounds) -> tuple[np.ndarray, np.ndarray, list[Use]]:
    """Segments ``(n, 2, 2)`` along the trimming curves, one curve after the other, and across the
    gaps at their vertices, how far each may lie from its curve, and the curves; all empty when
    the curves do not close up."""
    nothing = np.zeros((0, 2, 2)), np.zeros(0), []
    curves, edges, corner, corners = [], [], [], TopTools_IndexedMapOfShape()
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        edge = topods.Edge(exp.Current())
        exp.Next()
        if edge.Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED):
            continue  # a line drawn on the face: it bounds nothing
        ends = topexp.FirstVertex(edge), topexp.LastVertex(edge)
        curves.append(BRep_Tool.CurveOnSurface(edge, face))
        if curves[-1][0] is None or ends[0].IsNull() or ends[1].IsNull():
            return nothing
        edges.append(edge)
        corner += [corners.Add(v) for v in ends]
    if not curves:
        return nothing
    surface = BRep_Tool.Surface(face)
    parts = _segments(curves, _tolerance(surface, bounds))
    ends = np.array([p for X, *_ in parts for p in (X[0], X[-1])])
    scale = np.maximum([bounds[1] - bounds[0], bounds[3] - bounds[2]], 1e-12)
    met = _across(ends, np.array(corner), scale, surface, corners)
    if met is None:
        return nothing
    across, mate = met
    segs = [np.stack([X[:-1], X[1:]], axis=1) for X, *_ in parts] + [across]
    at = np.cumsum([0] + [len(sag) for _, sag, _ in parts]).tolist()
    uses = [Use(e, at[n], at[n + 1], t, divmod(mate[2 * n], 2), divmod(mate[2 * n + 1], 2))
            for n, (e, (_, _, t)) in enumerate(zip(edges, parts, strict=True))]  # fmt: skip
    sag = np.concatenate([sag for _, sag, _ in parts] + [np.zeros(len(across))])
    return np.concatenate(segs), sag, uses


def _across(ends, corner, scale, surface, corners) -> tuple[np.ndarray, list[int]] | None:
    """Segments ``(m, 2, 2)`` between the ends of curves that meet at one vertex, the nearest two
    first, and which end each one meets. ``None`` when an end is left over or a segment leaves
    its vertex."""
    out, mate = [], [0] * len(ends)
    order = np.argsort(corner, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(corner[order])) + 1):
        left = list(group)
        if len(left) % 2:
            return None
        while left:
            gap = np.abs((ends[left][:, None] - ends[left][None]) / scale).max(axis=2)
            np.fill_diagonal(gap, np.inf)
            i, j = divmod(int(gap.argmin()), len(left))
            p, q = ends[left[i]], ends[left[j]]
            if gap[i, j] > CLOSE_GAP_REL:
                vertex = topods.Vertex(corners.FindKey(int(corner[left[i]])))
                if not _stays(p, q, surface, BRep_Tool.Tolerance(vertex)):
                    return None
            if gap[i, j] > 0.0:
                out.append((p, q))
            mate[left[i]], mate[left[j]] = int(left[j]), int(left[i])
            left = [x for n, x in enumerate(left) if n not in (i, j)]
    return np.array(out, float).reshape(-1, 2, 2), mate


def _stays(p: np.ndarray, q: np.ndarray, surface, tol: float) -> bool:
    """Whether the straight way from ``p`` to ``q`` stays at one place of the surface: within the
    vertex, or along a side that collapses to a point."""
    s = np.linspace(0.0, 1.0, NEAR_POINTS)[:, None]
    X = np.array([surface.Value(*map(float, x)).Coord() for x in p + s * (q - p)])
    return bool(np.linalg.norm(X - X[0], axis=1).max() <= 2.0 * tol)


def _segments(curves: list[tuple], tol: np.ndarray) -> list[tuple]:
    """Per pcurve ``(curve, first, last)`` points along it, the segments between them within
    ``tol`` of it (per direction); per segment how far the pcurve may lie from it, in (u, v)
    units: a bound (``curvehull``), or the measured midpoint deviation, doubled, of a pcurve that
    has no Bezier form with positive weights; and the pcurve's own parameters at the points."""
    forms: list = [None] * len(curves)
    splines = {}
    for i, c in enumerate(curves):
        try:
            splines[i] = pcurve_spline(*c)
        except RuntimeError, ValueError:
            continue
    for i, P in zip(splines, bezier_pieces(list(splines.values())), strict=True):
        forms[i] = P
    found = iter(lines([P for P in forms if P is not None], tol, TRIM_OPENS * TRIM_SAG_MM,
                       TRIM_LEAST_MM / TRIM_SAG_MM))  # fmt: skip
    out = []
    for i, ((c2d, f, last), form) in enumerate(zip(curves, forms, strict=True)):
        if form is not None:
            line = next(found)
            out.append((line.points, line.sag, parameters(c2d, (f, last), splines[i], line.place)))
            continue
        t = np.linspace(f, last, 2 * PCURVE_SAMPLES + 1)
        x = np.array([[q.X(), q.Y()] for q in (c2d.Value(float(s)) for s in t)])
        mid = 0.5 * (x[:-2:2] + x[2::2])
        out.append((x[::2], 2.0 * np.linalg.norm(x[1::2] - mid, axis=1), t[::2]))
    return out


def _tolerance(surface, bounds) -> np.ndarray:
    """``TRIM_SAG_MM`` in units of u and of v (by the fastest parameter speed of a grid of
    points), at most ``TRIM_SAG_REL`` of the ranges."""
    u0, u1, v0, v1 = bounds
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    speed = np.zeros(2)
    for u in np.linspace(u0, u1, 7):
        for v in np.linspace(v0, v1, 7):
            surface.D1(float(u), float(v), p, du, dv)
            speed = np.maximum(speed, (du.Magnitude(), dv.Magnitude()))
    rel = TRIM_SAG_REL * np.array([max(u1 - u0, 1e-12), max(v1 - v0, 1e-12)])
    return np.minimum(rel, TRIM_SAG_MM / np.maximum(speed, 1e-12))


__all__ = ["Use", "trim_outline"]

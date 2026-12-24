"""Freeform faces that follow the edges they share (report 39, priorities 1 to 3).

Every region of a mesh is fitted by itself. A B-spline surface holds the vertices of its region and
is free between them: over the long triangles of a coarse mesh it may be a quarter of a millimetre
off there. Its intersection with a neighbour at a small angle ``a`` is then off by ``e / sin(a)``.
An interpolation of the mesh vertices along the edge is far closer to the part (its error falls
with the fourth power of their distance), so the assembly takes that curve where the angle is small
(``kernel.edgecurve``). The face did not know of it: 0.25 mm between the two on ABC 1349, stated as
the tolerance of the edge.

So the edges of the solid that was built are the authoritative ones, read back from it, and the
freeform faces that stay away from them by more than their budget are corrected to follow them
(``surfnet.conform``): by the least change, bounded at the vertices of the region by the tolerance
of its fit and between them by the chord error the mesh allows. A face within its budgets keeps
its surface, and so does every analytic face: edges lie on these already. Seams and split lines
(both sides are the same surface) are lines of the surface itself and ask for nothing; an edge to
facets is their polyline, and the face only may not leave it any further.

The caller builds the solid again on the same corners and edges with the new surfaces and keeps
the better one."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..geometry.bspline import Patch, extend_domain, feet
from ..geometry.nets import clamped
from ..kernel import ShapeHandle, vertex_positions
from ..kernel.network import ShapeEdge, shape_edges
from ..surfnet import Clearance, Data, EdgeInput, Status, Trace, conform
from ..surfnet.clearance import graded
from .blame import faces_of_regions
from .bsurface import C0, FreeformSurface
from .groupspline import BSPLINE

BUDGET_SHARE = 0.25  # of the fit tolerance: how far a face may stay from its edge
AIM = 0.9  # of that: a corrected face keeps this distance at the samples, the budget between them
STEP_MM, MOST = 1.0, 257  # samples of an edge are this close, or as many as this
LEAST = 33
MAX_DATA = 6_000  # points of a region that hold its surface
AT_END = 1e-9  # a foot this close to the end of the parameter range may lie beyond it
BEYOND = 0.25  # share of the parameter range a surface is continued at most
FOOT_MM = 1e-6


def _patch(fs: FreeformSurface) -> Patch:
    ones = np.ones(fs.poles.shape[:2])
    return clamped(Patch(fs.poles, ones, fs.uknots, fs.vknots, fs.p, fs.q))


def _surface(patch: Patch, fs: FreeformSurface, seeds: np.ndarray) -> FreeformSurface:
    """``patch`` as the freeform surface of the same region, on the unit square."""
    (a, b), (c, d) = patch.u_range, patch.v_range
    uv = (seeds - [a, c]) / [b - a, d - c]
    out = replace(fs, poles=patch.poles, uknots=(patch.uknots - a) / (b - a),
                  vknots=(patch.vknots - c) / (d - c), seed_uv=uv, cache={},
                  closure=C0 if fs.closed else "")  # fmt: skip
    return replace(out, seed_uv=out.newton(fs.seed_xyz, uv)[0], cache={})


def _samples(x: ShapeEdge, length: float) -> tuple[np.ndarray, np.ndarray]:
    """Parameters of an edge a face is held at, and which of them (every second one) are only
    looked at."""
    n = int(np.clip(np.ceil(length / STEP_MM), LEAST, MOST))
    t = graded(x.a, x.b, n, length)
    if x.form.kind == "bspline":
        inner = x.form.knots[(x.form.knots > x.a) & (x.form.knots < x.b)]
        t = np.unique(np.r_[t, inner])
    t = np.sort(np.r_[t, 0.5 * (t[1:] + t[:-1])])
    return t, np.arange(len(t)) % 2 == 1


def _continued(patch: Patch, X: np.ndarray, uv: np.ndarray, closed: bool):
    """The patch continued to where points lie beyond its ends, and their feet on it."""
    uv, dist, S, Su, Sv = feet(patch, X, uv, stop_mm=FOOT_MM)
    box = np.array([patch.u_range, patch.v_range])
    size = box[:, 1] - box[:, 0]
    want = box.copy()
    r = X - S
    for k, D in ((0, Su), (1, Sv)):
        if k == 0 and closed:
            continue
        past = (r * D).sum(axis=1) / np.maximum((D * D).sum(axis=1), 1e-300)
        for end, side in ((0, -1.0), (1, 1.0)):
            at = (np.abs(uv[:, k] - box[k, end]) <= AT_END * size[k]) & (side * past > 0.0) \
                & (dist > FOOT_MM)  # fmt: skip
            if at.any():
                far = min(1.5 * float(np.abs(past[at]).max()), BEYOND * size[k])
                want[k, end] += side * far
    if np.array_equal(want, box):
        return patch, uv
    patch = extend_domain(patch, *want[0], *want[1])
    return patch, feet(patch, X, uv, stop_mm=FOOT_MM)[0]


def _held(V: np.ndarray, tris: np.ndarray, fs: FreeformSurface, tol_mm: float, chord_mm: float):
    """The points that hold a region's surface: ``(its vertices, feet, tolerances)``, the feet and
    the tolerances of the middles of its triangles after those of the vertices. The vertices are
    measured; between them nothing is, and the surface may move by what the mesh leaves open."""
    P = V[np.unique(tris)]
    P = P[:: max(1, int(np.ceil(len(P) / MAX_DATA)))]
    M = V[tris].mean(axis=1)
    M = M[:: max(1, int(np.ceil(len(M) / MAX_DATA)))]
    uv = fs.closest(np.r_[P, M])[0]
    tol = np.r_[np.full(len(P), tol_mm), np.full(len(M), chord_mm)]
    return P, uv, tol


def _away(uses, tol_mm: float) -> set[int]:
    """The faces (0-based) that an edge of theirs may leave by more than their budget."""
    return {int(u.face.rpartition("F")[2]) - 1 for u in uses
            if u.bound.upper_mm > BUDGET_SHARE * tol_mm}  # fmt: skip


def excess(uses, tol_mm: float) -> float:
    """By how much the uses of a solid's edges may be over their budgets, added up."""
    return sum(max(0.0, u.bound.upper_mm - BUDGET_SHARE * tol_mm) for u in uses)


def strays(handle: ShapeHandle, uses, V, T, labels, fits, tol_mm: float) -> list[int]:
    """The regions whose freeform faces do not follow the edges of ``handle``."""
    away, free = _away(uses, tol_mm), [r for r, (k, _g) in fits.items() if k == BSPLINE]
    if not away or not free:
        return []
    of = faces_of_regions(handle, V, T, labels, sorted(fits))
    return [r for r in free if r in of and of[r][0] in away]


def follow(
    handle: ShapeHandle,
    uses,
    V: np.ndarray,
    T: np.ndarray,
    labels: np.ndarray,
    fits: dict[int, tuple[str, dict]],
    *,
    tol_mm: float,
    chord_mm: float = 0.0,
    exact: bool = False,
) -> tuple[dict[int, tuple[str, dict]], list[dict[str, Any]]]:
    """``fits`` with the freeform surfaces corrected whose faces of ``handle`` leave an edge by
    more than their budget (module docstring), and what was done to each. ``uses``: the bound of
    every edge use (``kernel.certify.boundary_spans``); ``exact``: the vertices of the mesh lie on
    the part itself, so a face is held as close to them as to its edges, if it can be."""
    budget = BUDGET_SHARE * tol_mm
    free = [r for r, (k, _g) in fits.items() if k == BSPLINE]
    away = _away(uses, tol_mm)
    if not free or not away:
        return fits, []
    face_of = {r: k for r, (k, _) in faces_of_regions(handle, V, T, labels, sorted(fits)).items()}
    groups: dict[int, list[int]] = {}  # the regions of one surface (a split one has two)
    for r in sorted(free):
        groups.setdefault(id(fits[r][1]["surface"]), []).append(r)
    edges = fitted = clear = None
    out, notes = dict(fits), []
    for group in groups.values():
        faces = {face_of[r] for r in group if r in face_of}
        if not faces & away:
            continue
        if edges is None:
            edges, fitted = shape_edges(handle), set(face_of.values())
            clear = Clearance({e: EdgeInput(e, x.faces, x.a, x.b, x.v0, x.v1, x, x)
                               for e, x in edges.items()}, vertex_positions(handle))  # fmt: skip
        got = _corrected(edges, clear, faces, fitted, fits[group[0]][1]["surface"], V,
                         T[np.isin(labels, group)], budget, tol_mm, chord_mm,
                         budget if exact else tol_mm)  # fmt: skip
        if got is None:
            continue
        surface, box, note = got
        notes.append({"regions": group, **note})
        if surface is None:
            continue
        for r in group:
            g = {**fits[r][1], "surface": surface}
            if g.get("u_range") is not None:
                g["u_range"] = tuple(np.clip((np.array(g["u_range"]) - box[0]) / box[1], 0, 1))
            if "split" in g:
                g["split"] = {**g["split"], "u": (g["split"]["u"] - box[0]) / box[1]}
            out[r] = (BSPLINE, g)
    return out, notes


def _corrected(edges, clear: Clearance, faces: set[int], fitted: set[int], fs: FreeformSurface,
               V, tris, budget: float, tol_mm: float, chord_mm: float, hold_mm: float):  # fmt: skip
    """One surface made to follow the edges of its ``faces``: ``(surface or None, the start and
    length of the old u range in the new one, note)``; ``None`` when no edge asks for it."""
    parts = []
    for e, x in edges.items():
        others = set(x.faces) - faces
        if len(others) == len(x.faces) or not others:  # not its own, or a line of the surface
            continue
        t, check = _samples(x, clear.length(e))
        eps = AIM * clear.budget(e, t, budget)
        parts.append((e, x.evaluate(t), eps, check, bool(others & fitted)))
    if not parts:
        return None
    X = np.concatenate([p[1] for p in parts])
    # (a swept surface is known between the vertices as well: ``recon.swept``)
    P, uv, tol = _held(V, tris, fs, hold_mm, tol_mm + (0.0 if fs.swept else chord_mm))
    patch, on = _continued(_patch(fs), X, fs.closest(X)[0], fs.closed)
    miss = np.linalg.norm(patch.evaluate(on[:, 0], on[:, 1]) - X, axis=1)
    traces, at = [], 0
    for e, x, eps, check, shared in parts:
        here = slice(at, at := at + len(x))
        eps = eps if shared else np.maximum(eps, miss[here])  # (beside facets: no farther)
        traces.append(Trace(e, on[here], x, eps, check))
    rest = np.zeros((len(uv), 3))
    rest[: len(P)] = P - patch.evaluate(uv[: len(P), 0], uv[: len(P), 1])
    done = conform(patch, patch, traces, Data(uv, rest, tol), least=True)
    if done.status is not Status.CORRECTED and hold_mm < tol_mm:
        tol[: len(P)] = tol_mm
        done = conform(patch, patch, traces, Data(uv, rest, tol), least=True)
    info = done.info
    note = {"status": str(done.status), "gap_before_mm": info["gap_before_mm"],
            "gap_after_mm": info["gap_after_mm"], "poles_before": info["poles_before"],
            "poles_after": info["poles_after"], "refused": info.get("refused")}  # fmt: skip
    a, b = done.solved.u_range
    if done.solved is patch and np.array_equal([*patch.u_range, *patch.v_range], [0, 1, 0, 1]):
        return None if done.status is Status.WITHIN else (None, (a, b - a), note)
    return _surface(done.solved, fs, fs.seed_uv), (a, b - a), note


__all__ = ["excess", "follow", "strays"]

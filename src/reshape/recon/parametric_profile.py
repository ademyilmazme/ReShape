"""Base features of ``recon.parametric``: extrusion and revolution profiles from a B-Rep.

A profile is built from surfaces, not from edges (the edges of a reconstructed solid are
B-spline approximations): every profile element is the exact trace of a face's surface in the
sketch plane (a plane gives a line, a cylinder parallel to the extrusion a circle; in a
meridian half-plane a plane across the axis gives a horizontal line, a cylinder a vertical line,
a cone a slanted line, a torus or sphere a circle). A corner is the intersection of two
neighbouring traces nearest to the B-Rep vertex (tangent traces: their touching point).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..ir.history import HistoryFeature, Segment, Sketch, SketchPlane

PARALLEL = math.cos(math.radians(0.5))
ACROSS = math.sin(math.radians(0.5))

# a 2D trace: ("line", point, unit direction) or ("circle", centre, radius)
Trace = tuple[str, np.ndarray, Any]


def _t(v) -> tuple[float, ...]:
    """Plain Python floats (the IR is JSON data)."""
    return tuple(float(x) for x in v)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _frame(normal: np.ndarray) -> np.ndarray:
    """In-plane x axis: the global axis most perpendicular to ``normal``, projected."""
    k = int(np.argmin(np.abs(normal)))
    e = np.zeros(3)
    e[k] = 1.0
    return _unit(e - (e @ normal) * normal)


def _intersect(t1: Trace, t2: Trace, guess: np.ndarray, tol: float) -> np.ndarray | None:
    """Intersection of two traces nearest ``guess`` (tangent traces: the touching point)."""
    cands: list[np.ndarray] = []
    if t1[0] == "line" and t2[0] == "line":
        p, d, q, e = t1[1], t1[2], t2[1], t2[2]
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-9:
            return None
        s = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
        cands.append(p + s * d)
    elif t1[0] == "circle" and t2[0] == "circle":
        c1, r1, c2, r2 = t1[1], t1[2], t2[1], t2[2]
        v = c2 - c1
        dist = float(np.linalg.norm(v))
        if dist < 1e-12:
            return None
        u = v / dist
        if abs(dist - (r1 + r2)) <= tol or abs(dist - abs(r1 - r2)) <= tol:
            s = 1.0 if dist > abs(r1 - r2) + tol or r1 >= r2 else -1.0
            cands.append(c1 + s * r1 * u)
        else:
            a = (r1 * r1 - r2 * r2 + dist * dist) / (2 * dist)
            h2 = r1 * r1 - a * a
            if h2 < 0:
                return None
            h = math.sqrt(h2)
            m = c1 + a * u
            cands += [m + h * np.array([-u[1], u[0]]), m - h * np.array([-u[1], u[0]])]
    else:
        ln, ci = (t1, t2) if t1[0] == "line" else (t2, t1)
        p, d, c, r = ln[1], ln[2], ci[1], ci[2]
        foot = p + ((c - p) @ d) * d
        off = float(np.linalg.norm(c - foot))
        if abs(off - r) <= tol:
            cands.append(foot if off < 1e-12 else c + r * (foot - c) / off)
        elif off < r:
            h = math.sqrt(r * r - off * off)
            cands += [foot + h * d, foot - h * d]
        else:
            return None
    return min(cands, key=lambda x: float(np.linalg.norm(x - guess)))


def _segment(tr: Trace, a: np.ndarray, b: np.ndarray, mid: np.ndarray | None) -> Segment:
    if tr[0] == "line":
        return Segment("line", _t(a), _t(b))
    c, r = tr[1], tr[2]
    m = mid if mid is not None else 0.5 * (a + b)
    m = c + r * (m - c) / max(np.linalg.norm(m - c), 1e-300)
    return Segment("arc", _t(a), _t(b), _t(m), _t(c), float(r))


def _loop(traces: list[Trace], guesses: list[np.ndarray], mids: list, tol: float):
    """Closed loop through consecutive traces; ``guesses[j]`` is the corner between trace j-1
    and trace j. ``None`` when a corner is missing or far (> 50 tol) from its guess."""
    n = len(traces)
    if n == 1:
        tr = traces[0]
        if tr[0] != "circle":
            return None
        return (Segment("circle", center=_t(tr[1]), radius=float(tr[2])),)
    corners = []
    for j in range(n):
        v = _intersect(traces[j - 1], traces[j], guesses[j], tol)
        if v is None or np.linalg.norm(v - guesses[j]) > 50 * tol:
            return None
        corners.append(v)
    segs = []
    for j in range(n):
        a, b = corners[j], corners[(j + 1) % n]
        if np.linalg.norm(a - b) <= 1e-9:
            return None
        segs.append(_segment(traces[j], a, b, mids[j]))
    return tuple(segs)


# -- extrusion -----------------------------------------------------------------------------
def extrusion(F, E, tol: float, same_surface) -> tuple[HistoryFeature | None, str]:
    planes = [f for f in F if f.kind == "plane"]
    dirs: list[tuple[np.ndarray, float]] = []
    for f in sorted(planes, key=lambda f: -f.area):
        n = _unit(f.frame["z"])
        if not any(abs(n @ d) > PARALLEL for d, _ in dirs):
            dirs.append((n, f.area))
    why = "no planar faces"
    for d0, _ in dirs:
        caps = [f for f in planes if abs(_unit(f.frame["z"]) @ d0) > PARALLEL]
        if len(caps) != 2:
            why = f"{len(caps)} planar faces across the direction (2 caps needed)"
            continue
        sides = [f for f in F if f not in caps]
        if not all(
            (f.kind == "plane" and abs(_unit(f.frame["z"]) @ d0) < ACROSS)
            or (f.kind == "cylinder" and abs(_unit(f.frame["z"]) @ d0) > PARALLEL)
            for f in sides
        ):
            why = "a side face is not parallel to the direction"
            continue
        # extrude along +global sense when the direction is a global axis
        d = d0 if d0[int(np.argmax(np.abs(d0)))] > 0 else -d0
        start = next(f for f in caps if f.normal @ d < 0)
        end = next(f for f in caps if f is not start)
        dist = float((end.point - start.point) @ d)
        origin = (start.point @ d) * d  # foot of the global origin on the start cap
        x = _frame(d)
        y = np.cross(d, x)

        def uv(p, origin=origin, x=x, y=y):
            q = np.asarray(p, float) - origin
            return np.array([q @ x, q @ y])

        loops = []
        for wire, verts in zip(start.wires, start.wire_vertices, strict=True):
            loop = _cap_loop(wire, verts, start, F, E, uv, tol, same_surface)
            if loop is None:
                loops = []
                break
            loops.append(loop)
        if not loops:
            why = "the cap's wires do not give a closed profile"
            continue
        plane = SketchPlane(_t(origin), _t(d), _t(x))
        sk = Sketch(plane, tuple(loops))
        return HistoryFeature(
            "F1",
            "extrude",
            {"direction": d.tolist(), "distance": dist},
            sk,
            evidence={"caps": [start.index, end.index], "side_faces": len(sides)},
        ), ""
    return None, why


def face_profile(face, F, E, tol: float, same_surface) -> Sketch | None:
    """The sketch of a planar face from the traces of its neighbours (normal: the face's
    outward normal; origin: the foot of the global origin)."""
    d = _unit(face.normal)
    origin = (face.point @ d) * d
    x = _frame(d)
    y = np.cross(d, x)

    def uv(p):
        q = np.asarray(p, float) - origin
        return np.array([q @ x, q @ y])

    loops = []
    for wire, verts in zip(face.wires, face.wire_vertices, strict=True):
        loop = _cap_loop(wire, verts, face, F, E, uv, tol, same_surface)
        if loop is None:
            return None
        loops.append(loop)
    return Sketch(SketchPlane(_t(origin), _t(d), _t(x)), tuple(loops)) if loops else None


def _cap_loop(wire, verts, cap, F, E, uv, tol, same_surface):
    """The profile loop of one wire of the start cap: runs of edges on one side surface become
    one trace; the corner guess of a run is the vertex at the start of its first edge."""
    runs: list[list] = []  # [side face, corner guess, mid point]
    for e, v in zip(wire, verts, strict=True):
        side = next((g for g in E[e].faces if g != cap.index), None)
        if side is None:
            return None
        if runs and same_surface(F[runs[-1][0]], F[side], tol):
            continue
        pts = E[e].points
        runs.append([side, uv(v), uv(pts[len(pts) // 2])])
    if len(runs) > 1 and same_surface(F[runs[-1][0]], F[runs[0][0]], tol):
        runs[0][1] = runs.pop()[1]  # the run wraps around the wire's start
    traces = []
    for side, _, _ in runs:
        s = F[side]
        if s.kind == "plane":
            n2 = uv(np.asarray(s.point) + _unit(s.frame["z"])) - uv(s.point)
            traces.append(("line", uv(s.point), _unit(np.array([-n2[1], n2[0]]))))
        else:
            traces.append(("circle", uv(s.frame["O"]), float(s.frame["R"])))
    return _loop(traces, [r[1] for r in runs], [r[2] for r in runs], tol)


# -- revolution ----------------------------------------------------------------------------
def _meridian(f, A: np.ndarray, a: np.ndarray) -> Trace | None:
    fr = f.frame
    origin, z = np.asarray(fr.get("O", A), float), _unit(fr.get("z", a))
    zo = float((origin - A) @ a)
    if f.kind == "plane":
        return ("line", np.array([0.0, zo]), np.array([1.0, 0.0]))
    if f.kind == "cylinder":
        return ("line", np.array([float(fr["R"]), 0.0]), np.array([0.0, 1.0]))
    if f.kind == "cone":
        al = float(fr["alpha"])
        return (
            "line",
            np.array([float(fr["R"]), zo]),
            _unit([math.sin(al), math.cos(al) * float(np.sign(z @ a))]),
        )
    if f.kind == "torus":
        return ("circle", np.array([float(fr["R"]), zo]), float(fr["r"]))
    if f.kind == "sphere":
        return ("circle", np.array([0.0, zo]), float(fr["R"]))
    return None


def revolution(F, E, tol: float, same_surface) -> tuple[HistoryFeature | None, str]:
    axes = []
    for f in sorted(F, key=lambda f: -f.area):
        if f.kind in ("cylinder", "cone", "torus"):
            o, z = np.asarray(f.frame["O"], float), _unit(f.frame["z"])
            if not any(abs(z @ b) > PARALLEL and _ld(o, p, b) <= tol for p, b in axes):
                axes.append((o, z))
    why = "no face of revolution"
    for o, a in axes:
        a = a if a[int(np.argmax(np.abs(a)))] > 0 else -a
        ok = True
        for f in F:
            fr = f.frame
            if f.kind == "plane":
                ok = abs(_unit(fr["z"]) @ a) > PARALLEL
            elif f.kind in ("cylinder", "cone", "torus"):
                ok = abs(_unit(fr["z"]) @ a) > PARALLEL and _ld(fr["O"], o, a) <= tol
            elif f.kind == "sphere":
                ok = _ld(fr["O"], o, a) <= tol
            else:
                ok = False
            if not ok:
                break
        if not ok:
            why = "a face is not a surface of revolution about the axis"
            continue
        A = o - (o @ a) * a  # axis point nearest the global origin
        res = _revolution_profile(F, E, A, a, tol)
        if isinstance(res, str):
            why = res
            continue
        loop, info = res
        x = _frame(a)
        plane = SketchPlane(_t(A), _t(np.cross(x, a)), _t(x))
        return HistoryFeature(
            "F1",
            "revolve",
            {"axis_point": A.tolist(), "axis_direction": a.tolist(), "angle_deg": 360.0},
            Sketch(plane, (loop,)),
            evidence=info,
        ), ""
    return None, why


def _ld(p, o, a) -> float:
    q = np.asarray(p, float) - np.asarray(o, float)
    return float(np.linalg.norm(q - (q @ a) * a))


def _rz(P: np.ndarray, A: np.ndarray, a: np.ndarray) -> np.ndarray:
    q = np.atleast_2d(P) - A
    z = q @ a
    return np.c_[np.linalg.norm(q - np.outer(z, a), axis=1), z]


def _revolution_profile(F, E, A, a, tol):
    parent = list(range(len(F)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links = []
    for ed in E:
        if ed.degenerate or len(ed.faces) != 2:
            continue
        rz = _rz(ed.points, A, a)
        if np.ptp(rz, axis=0).max() <= tol:  # a circle about the axis: a profile corner
            links.append((ed.faces[0], ed.faces[1], rz.mean(0)))
        else:  # a meridian edge between faces of one surface
            parent[root(ed.faces[0])] = root(ed.faces[1])
    elems = sorted({root(i) for i in range(len(F))})
    corner: dict[tuple[int, int], np.ndarray] = {}
    for f, g, p in links:
        rf, rg = root(f), root(g)
        if rf == rg:
            return "a circular edge inside one profile element"
        key = (min(rf, rg), max(rf, rg))
        if key in corner and np.linalg.norm(corner[key] - p) > tol:
            return "two faces meet along more than one circle"
        corner.setdefault(key, p)  # a circle split into several edges is one corner
    adj: dict[int, list[tuple[int, np.ndarray]]] = {r: [] for r in elems}
    for (rf, rg), p in corner.items():
        adj[rf].append((rg, p))
        adj[rg].append((rf, p))
    if any(len(v) > 2 for v in adj.values()):
        return "the faces do not form a single meridian chain"
    ends = [r for r in elems if len(adj[r]) == 1]
    if any(len(adj[r]) == 0 for r in elems) or len(ends) not in (0, 2):
        return "the faces do not form a single meridian chain"
    order, corners = [ends[0] if ends else elems[0]], []
    prev = None
    while True:
        nxt = [(g, p) for g, p in adj[order[-1]] if g != prev]
        if not nxt or (not ends and nxt[0][0] == order[0] and len(order) > 1):
            if not ends and nxt:
                corners.append(nxt[0][1])
            break
        prev = order[-1]
        g, p = nxt[0]
        corners.append(p)
        order.append(g)
    if len(order) != len(elems):
        return "the faces do not form a single meridian chain"
    traces, mids = [], []
    for r in order:
        tr = _meridian(F[r], A, a)
        if tr is None:
            return "a face without a meridian trace"
        traces.append(tr)
        mids.append(_rz(F[r].point, A, a)[0])
    if ends:  # open chain closed along the axis
        axis_tr: Trace = ("line", np.zeros(2), np.array([0.0, 1.0]))
        first, last = (
            _axis_end(traces[0], corners[0], mids[0]),
            _axis_end(traces[-1], corners[-1], mids[-1]),
        )
        if first is None or last is None:
            return "an end face does not reach the axis"
        traces = [axis_tr] + traces
        guesses = [last, first] + corners
        mids = [None] + mids
    else:
        guesses = [corners[-1]] + corners[:-1]
    loop = _loop(traces, guesses, mids, tol)
    if loop is None:
        return "the meridian corners do not close"
    return loop, {"elements": len(order), "closed_on_axis": bool(ends)}


def _axis_end(tr: Trace, corner: np.ndarray, mid: np.ndarray) -> np.ndarray | None:
    """Where an end element's trace meets the axis (u = 0), on the side of its face point."""
    if tr[0] == "line":
        p, d = tr[1], tr[2]
        if abs(d[0]) < 1e-9:
            return None
        return p + (-p[0] / d[0]) * d
    c, r = tr[1], tr[2]
    if abs(c[0]) > r:
        return None
    h = math.sqrt(r * r - c[0] * c[0])
    cands = [np.array([0.0, c[1] + h]), np.array([0.0, c[1] - h])]
    return max(cands, key=lambda q: float(np.linalg.norm(q - corner)))


__all__ = ["extrusion", "face_profile", "revolution"]

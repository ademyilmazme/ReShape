"""Base features of ``recon.parametric``: extrusion and revolution profiles from a B-Rep.

A profile is built from surfaces, not from edges (the edges of a reconstructed solid are
B-spline approximations): every profile element is the exact trace of a face's surface in the
sketch plane (a plane gives a line, a cylinder parallel to the extrusion a circle; in a
meridian half-plane a plane across the axis gives a horizontal line, a cylinder a vertical line,
a cone a slanted line, a torus or sphere a circle). A corner is the intersection of two
neighbouring traces nearest to the B-Rep vertex (tangent traces: their touching point), and the
vertex itself where they do not meet close to it (``VERTEX_SHARE``): two circles of nearly one
radius and centre, as an arc fitted in pieces has them, meet anywhere. The outer walls of a ring
measured in reality (radii 129.956, 129.978 and 130.000, centres 0.02 to 0.04 mm apart) meet 1 to
4 mm from their common edges.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..ir.history import HistoryFeature, Segment, Sketch
from .parametric_frame import CONFUSION_MM, Frame, across, clean_direction, clean_point, plain
from .parametric_frame import unit as _unit

PARALLEL = math.cos(math.radians(0.5))
ACROSS = math.sin(math.radians(0.5))
VERTEX_SHARE = 2.0  # a corner this many tolerances from the B-Rep vertex is not the vertex's
VERTEX_MM = 1e-3  # ... and never nearer than this, whatever the tolerance
EXACT_MM = 1e-5  # what the rounding of a file leaves: two traces that meet this near do so there

# a 2D trace: ("line", point, unit direction) or ("circle", centre, radius)
Trace = tuple[str, np.ndarray, Any]


def _crossings(t1: Trace, t2: Trace) -> list[np.ndarray]:
    """Where two traces cross: none, one or two points."""
    if t1[0] == "line" and t2[0] == "line":
        p, d, q, e = t1[1], t1[2], t2[1], t2[2]
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-9:
            return []
        return [p + ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den * d]
    if t1[0] == "circle" and t2[0] == "circle":
        c1, r1, c2, r2 = t1[1], t1[2], t2[1], t2[2]
        dist = float(np.linalg.norm(c2 - c1))
        if dist < 1e-12:
            return []
        u = (c2 - c1) / dist
        a = (r1 * r1 - r2 * r2 + dist * dist) / (2 * dist)
        middle, way, rest = c1 + a * u, np.array([-u[1], u[0]]), r1 * r1 - a * a
    else:
        ln, ci = (t1, t2) if t1[0] == "line" else (t2, t1)
        p, way, c, r = ln[1], ln[2], ci[1], ci[2]
        middle = p + ((c - p) @ way) * way
        rest = r * r - float((c - middle) @ (c - middle))
    if rest < 0.0:
        return []
    return [middle + math.sqrt(rest) * way, middle - math.sqrt(rest) * way]


def _touching(t1: Trace, t2: Trace, tol: float) -> np.ndarray | None:
    """Where a circle touches a line or another circle, within ``tol``."""
    if t1[0] == "circle" and t2[0] == "circle":
        c1, r1, c2, r2 = t1[1], t1[2], t2[1], t2[2]
        dist = float(np.linalg.norm(c2 - c1))
        if dist < 1e-12 or min(abs(dist - (r1 + r2)), abs(dist - abs(r1 - r2))) > tol:
            return None
        s = 1.0 if dist > abs(r1 - r2) + tol or r1 >= r2 else -1.0
        return c1 + s * r1 * (c2 - c1) / dist
    if t1[0] == t2[0]:
        return None
    ln, ci = (t1, t2) if t1[0] == "line" else (t2, t1)
    p, d, c, r = ln[1], ln[2], ci[1], ci[2]
    foot = p + ((c - p) @ d) * d
    off = float(np.linalg.norm(c - foot))
    if abs(off - r) > tol:
        return None
    return foot if off < 1e-12 else c + r * (foot - c) / off


def _intersect(t1: Trace, t2: Trace, guess: np.ndarray, tol: float) -> np.ndarray | None:
    """Intersection of two traces nearest ``guess``. Traces that nearly touch meet where they
    touch, unless they cross at ``guess``: the arc is not tangent then, and was not meant to be."""
    def off(x: np.ndarray) -> float:
        return float(np.linalg.norm(x - guess))

    touch, cross = _touching(t1, t2, tol), min(_crossings(t1, t2), key=off, default=None)
    if touch is None or (cross is not None and off(cross) <= EXACT_MM < off(touch)):
        return cross
    return touch


def profile_segment(tr: Trace, a: np.ndarray, b: np.ndarray, mid: np.ndarray | None) -> Segment:
    if tr[0] == "line":
        return Segment("line", plain(a), plain(b))
    c, r = tr[1], tr[2]
    m = mid if mid is not None else 0.5 * (a + b)
    m = c + r * (m - c) / max(np.linalg.norm(m - c), 1e-300)
    return Segment("arc", plain(a), plain(b), plain(m), plain(c), float(r))


def meeting(before: Trace, after: Trace, vertex: np.ndarray, tol: float) -> np.ndarray:
    """Where two neighbouring traces meet at the B-Rep ``vertex`` (see the module docstring)."""
    v = _intersect(before, after, vertex, tol)
    if v is None or np.linalg.norm(v - vertex) > max(VERTEX_SHARE * tol, VERTEX_MM):
        return vertex
    return v


def _loop(traces: list[Trace], guesses: list[np.ndarray], mids: list, tol: float):
    """Closed loop through consecutive traces; ``guesses[j]`` is the B-Rep vertex between trace
    j-1 and trace j. ``None`` when an element has no length."""
    n = len(traces)
    if n == 1:
        tr = traces[0]
        if tr[0] != "circle":
            return None
        return (Segment("circle", center=plain(tr[1]), radius=float(tr[2])),)
    corners = [meeting(traces[j - 1], traces[j], guesses[j], tol) for j in range(n)]
    segs = []
    for j in range(n):
        a, b = corners[j], corners[(j + 1) % n]
        if np.linalg.norm(a - b) <= 1e-9:
            return None
        segs.append(profile_segment(traces[j], a, b, mids[j]))
    return tuple(segs)


# -- extrusion -----------------------------------------------------------------------------
def extrusion(F, E, tol: float, same_surface) -> tuple[HistoryFeature | None, str]:
    planes = [f for f in F if f.kind == "plane"]
    dirs: list[tuple[np.ndarray, float]] = []
    for f in sorted(planes, key=lambda f: -f.area):
        n = _unit(f.frame["z"])
        if not any(abs(n @ d) > PARALLEL for d, _ in dirs):
            dirs.append((n, f.area))
    refused: list[tuple[int, str]] = []  # per direction: how many faces are in the way, and why
    for d0, _ in dirs:
        # extrude along +global sense when the direction is a global axis
        d = clean_direction(d0 if d0[int(np.argmax(np.abs(d0)))] > 0 else -d0)
        got = _extruded_along(d, planes, F, E, tol, same_surface)
        if isinstance(got, HistoryFeature):
            return got, ""
        refused.append(got)
    if not refused:
        return None, "no planar faces"
    return None, min(refused, key=lambda r: r[0])[1]  # the direction that comes closest


def _extruded_along(
    d: np.ndarray, planes: list, F, E, tol: float, same_surface
) -> HistoryFeature | tuple[int, str]:
    """The extrusion along ``d``, or the number of faces in its way and the reason."""
    caps = [f for f in planes if abs(_unit(f.frame["z"]) @ d) > PARALLEL]
    sides = [f for f in F if f not in caps]
    tilted = [
        f
        for f in sides
        if not (f.kind == "plane" and abs(_unit(f.frame["z"]) @ d) < ACROSS)
        and not (f.kind == "cylinder" and abs(_unit(f.frame["z"]) @ d) > PARALLEL)
    ]
    amiss = len(tilted) + abs(len(caps) - 2)
    if tilted:
        what = ", ".join(sorted({f.kind if f.kind != "other" else "freeform" for f in tilted}))
        return amiss, f"side faces that are not parallel to the direction: {len(tilted)} ({what})"
    if amiss:
        return amiss, f"{len(caps)} planar faces across the direction (2 caps needed)"
    start = next((f for f in caps if f.normal @ d < 0), None)
    end = next((f for f in caps if f.normal @ d > 0), None)
    if start is None or end is None:
        return 1, "both planar faces across the direction face the same way"
    if (dist := float((end.point - start.point) @ d)) <= CONFUSION_MM:
        return 1, "the two caps do not enclose material between them"
    frame = Frame.at(d, start.point @ d)
    sk = _face_sketch(start, frame, F, E, tol, same_surface)
    if sk is None:
        return 0, "the cap's wires do not give a closed profile"
    evidence = {"caps": [start.index, end.index], "side_faces": len(sides)}
    params = {"direction": d.tolist(), "distance": dist}
    return HistoryFeature("F1", "extrude", params, sk, evidence=evidence)


def face_profile(face, F, E, tol: float, same_surface, *, outer_only=False) -> Sketch | None:
    """The sketch of a planar face from the traces of its neighbours (normal: the face's
    outward normal; origin: the foot of the global origin); ``outer_only``: without the wires
    inside, which belong to other features."""
    d = clean_direction(face.normal)
    frame = Frame.at(d, face.point @ d)
    return _face_sketch(face, frame, F, E, tol, same_surface, 1 if outer_only else None)


def _face_sketch(face, frame: Frame, F, E, tol, same_surface, wires=None) -> Sketch | None:
    """The first ``wires`` (default all) of ``face`` as the loops of a sketch in ``frame``."""
    loops = []
    pairs = list(zip(face.wires, face.wire_vertices, strict=True))
    for wire, verts in pairs[:wires]:
        loop = _cap_loop(wire, verts, face, F, E, frame.uv, tol, same_surface)
        if loop is None:
            return None
        loops.append(loop)
    return Sketch(frame.plane(), tuple(loops)) if loops else None


def _cap_loop(wire, verts, cap, F, E, uv, tol, same_surface):
    """The profile loop of one wire of the start cap: a run of edges on one side surface becomes
    one trace, that of its longest edge; its first corner is the vertex where its first edge
    starts."""
    edges = []  # per edge: side face, vertex, length and middle
    for e, v in zip(wire, verts, strict=True):
        side = next((g for g in E[e].faces if g != cap.index), None)
        if side is None:
            return None
        pts = E[e].points
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        edges.append((side, uv(v), length, uv(pts[len(pts) // 2])))
    runs: list[list] = []
    for edge in edges:
        if runs and same_surface(F[runs[-1][0][0]], F[edge[0]], tol):
            runs[-1].append(edge)
        else:
            runs.append([edge])
    if len(runs) > 1 and same_surface(F[runs[-1][0][0]], F[runs[0][0][0]], tol):
        runs[0] = runs.pop() + runs[0]  # the run goes on across the wire's start
    longest = [max(run, key=lambda edge: edge[2]) for run in runs]
    traces = []
    for side, *_ in longest:
        s = F[side]
        if s.kind == "plane":
            n2 = uv(np.asarray(s.point) + _unit(s.frame["z"])) - uv(s.point)
            traces.append(("line", uv(s.point), _unit(np.array([-n2[1], n2[0]]))))
        else:
            traces.append(("circle", uv(s.frame["O"]), float(s.frame["R"])))
    return _loop(traces, [run[0][1] for run in runs], [edge[3] for edge in longest], tol)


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


def axes_of(F, tol: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The axes (point, direction) a revolution may have, the largest face's first: those of
    cylinders, cones and tori. With spheres only, an axis goes through their centres or, from a
    single centre, across a plane; that of a ball is free: the global z."""
    out: list[tuple[np.ndarray, np.ndarray]] = []

    def add(o, z) -> None:
        o, z = np.asarray(o, float), _unit(z)
        if not any(abs(z @ b) > PARALLEL and _ld(o, p, b) <= tol for p, b in out):
            out.append((o, z))

    faces = sorted(F, key=lambda f: -f.area)
    for f in faces:
        if f.kind in ("cylinder", "cone", "torus"):
            add(f.frame["O"], f.frame["z"])
    centres = [np.asarray(f.frame["O"], float) for f in faces if f.kind == "sphere"]
    if out or not centres:
        return out
    apart = [c for c in centres if np.linalg.norm(c - centres[0]) > tol]
    planes = [f.frame["z"] for f in faces if f.kind == "plane"]
    for z in [c - centres[0] for c in apart[:1]] or planes or [(0.0, 0.0, 1.0)]:
        add(centres[0], z)
    return out


def revolution(F, E, tol: float, same_surface) -> tuple[HistoryFeature | None, str]:
    refused: list[tuple[int, str]] = []  # per axis: how many faces do not turn about it, and why
    for o, a in axes_of(F, tol):
        got = _turned_about(o, clean_direction(a if a[int(np.argmax(np.abs(a)))] > 0 else -a),
                            F, E, tol, same_surface)  # fmt: skip
        if isinstance(got, HistoryFeature):
            return got, ""
        refused.append(got)
    if not refused:
        return None, "no face of revolution"
    return None, min(refused, key=lambda r: r[0])[1]


def is_turned(F, tol: float) -> bool:
    """Is every face a surface of revolution about one axis?"""
    return any(all(turns_about(f, o, a, tol) for f in F) for o, a in axes_of(F, tol))


def turns_about(f, o: np.ndarray, a: np.ndarray, tol: float) -> bool:
    fr = f.frame
    if f.kind == "plane":
        return abs(_unit(fr["z"]) @ a) > PARALLEL
    if f.kind in ("cylinder", "cone", "torus"):
        return abs(_unit(fr["z"]) @ a) > PARALLEL and _ld(fr["O"], o, a) <= tol
    return f.kind == "sphere" and _ld(fr["O"], o, a) <= tol


def _turned_about(
    o: np.ndarray, a: np.ndarray, F, E, tol: float, same_surface
) -> HistoryFeature | tuple[int, str]:
    """The revolution about the axis ``a`` through ``o``, or the number of faces that do not
    belong to one and the reason."""
    others = sum(not turns_about(f, o, a, tol) for f in F)
    if others:
        return others, f"{others} faces are not surfaces of revolution about the axis"
    A = clean_point(o - (o @ a) * a)  # axis point nearest the global origin
    if F[0].kind in ("sphere", "torus") and all(same_surface(F[0], f, tol) for f in F):
        res = _whole_surface(F[0], A, a)
    else:
        res = _revolution_profile(F, E, A, a, tol)
    if isinstance(res, str):
        return 0, res
    loop, info = res
    x = across(a)
    frame = Frame.through(A, np.cross(x, a), x)
    params = {"axis_point": A.tolist(), "axis_direction": a.tolist(), "angle_deg": 360.0}
    return HistoryFeature("F1", "revolve", params, Sketch(frame.plane(), (loop,)), evidence=info)


def _ld(p, o, a) -> float:
    q = np.asarray(p, float) - np.asarray(o, float)
    return float(np.linalg.norm(q - (q @ a) * a))


def _rz(P: np.ndarray, A: np.ndarray, a: np.ndarray) -> np.ndarray:
    q = np.atleast_2d(P) - A
    z = q @ a
    return np.c_[np.linalg.norm(q - np.outer(z, a), axis=1), z]


def _whole_surface(f, A: np.ndarray, a: np.ndarray):
    """The profile of a ball, half a disc on the axis, or of a whole torus, a disc."""
    _, c, r = _meridian(f, A, a)
    if f.kind == "torus":
        if c[0] <= r:
            return "a torus that reaches its axis"
        loop = (Segment("circle", center=plain(c), radius=float(r)),)
    else:
        low, high, side = (plain(c + p) for p in ((0.0, -r), (0.0, r), (r, 0.0)))
        loop = (Segment("line", high, low), Segment("arc", low, high, side, plain(c), float(r)))
    return loop, {"elements": 1, "closed_on_axis": f.kind == "sphere"}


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
    joints: list[tuple[int, int, np.ndarray]] = []  # two elements and the corner between them
    for f, g, p in links:
        rf, rg = root(f), root(g)
        if rf == rg:
            return "a circular edge inside one profile element"
        if not any({rf, rg} == {i, j} and np.linalg.norm(q - p) <= tol for i, j, q in joints):
            joints.append((rf, rg, p))  # a circle split into several edges is one corner
    count = {r: sum(r in j[:2] for j in joints) for r in elems}
    ends = [r for r in elems if count[r] == 1]
    if set(count.values()) - {1, 2} or len(ends) not in (0, 2):
        return "the faces do not form a single meridian chain"
    order, corners = [ends[0] if ends else elems[0]], []
    while (k := next((k for k, j in enumerate(joints) if order[-1] in j[:2]), None)) is not None:
        i, j, p = joints.pop(k)
        corners.append(p)
        order.append(j if i == order[-1] else i)
    if not ends:
        order.pop()  # round and back at the first one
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
    # the element runs from its corner past its face point to the axis, up or down round the centre
    up = math.atan2(mid[1] - c[1], mid[0] - c[0]) > math.atan2(corner[1] - c[1], corner[0] - c[0])
    return np.array([0.0, c[1] + (h if up else -h)])


__all__ = [
    "axes_of",
    "extrusion",
    "face_profile",
    "is_turned",
    "meeting",
    "profile_segment",
    "revolution",
    "turns_about",
]

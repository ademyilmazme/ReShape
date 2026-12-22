"""Axis regularisation of fitted surfaces before their arrangement (``kernel.arrangement``).

Fits of one turned part give axes a few 1e-8 rad and 1e-6 mm apart; the Boolean then meets
nearly coaxial cones, cylinders, spheres and tori, whose intersections need the general
(marching) algorithms: slow (minutes) and fragile (cells lost with and without a fuzzy value).
Exactly coaxial surfaces intersect in circles found in closed form. So directions (axes and
plane normals) within ``ANGLE_DEG`` of each other get their weighted mean direction, axis
lines (and sphere centres) within ``OFFSET_TOL`` fit tolerances of each other one common line,
each change kept only if the region's points stay within the fit tolerance of the surface
(the fit is not made worse beyond what it was accepted with). A surface that its points are
exactly on stays within ``EXACT_SHARE`` of the tolerance of them: the part's own planes may
well be a fifth of a degree apart (ABC 2316 was turned 0.085 mm off its true faces).

Tangent contacts: a cylinder or sphere whose region meets a plane region tangentially (a slot
end, a rounded edge) is fitted a hair off tangency, so the Boolean finds two intersection
lines a micrometre apart (a sliver face) or none (a gap). Such a surface is moved (axis or
centre, and radius: the least change, a linear constraint per plane) to touch its tangent
planes exactly, again only if its region's points stay within the fit tolerance.
"""

from __future__ import annotations

import math

import numpy as np

ANGLE_DEG = 0.5
TANGENT_DEG = 4.0  # a contact of two regions is tangent: fitted normals within this angle
OFFSET_TOL = 4.0
EXACT_SHARE = 0.1  # of the tolerance: the surface of a region this close is the part's own
AXIAL = ("cylinder", "cone", "torus")


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _dist(kind: str, g: dict, P: np.ndarray) -> np.ndarray:
    if kind == "plane":
        return P @ g["n"] - g["d"]
    if kind == "sphere":
        return np.linalg.norm(P - g["c"], axis=1) - g["R"]
    o = g["p0"] if kind == "cylinder" else g["apex"] if kind == "cone" else g["c"]
    q = P - o
    h = q @ g["a"]
    rho = np.linalg.norm(q - np.outer(h, g["a"]), axis=1)
    if kind == "cylinder":
        return rho - g["R"]
    if kind == "cone":
        return rho * math.cos(g["beta"]) - h * math.sin(g["beta"])
    return np.hypot(rho - g["R"], h) - g["r"]


def _direction(kind: str, g: dict) -> np.ndarray | None:
    if kind == "plane":
        return _unit(g["n"])
    if kind in AXIAL:
        return _unit(g["a"])
    return None


def _origin(kind: str, g: dict) -> np.ndarray:
    key = {"cylinder": "p0", "cone": "apex", "torus": "c", "sphere": "c"}[kind]
    return np.asarray(g[key], float)


def _cluster_directions(items: list[tuple[int, np.ndarray, float]]) -> dict[int, np.ndarray]:
    """Greedy clustering of sign-free directions (heaviest first); region -> cluster mean."""
    cos_max = math.cos(math.radians(ANGLE_DEG))
    clusters: list[list[tuple[int, np.ndarray, float]]] = []
    for r, d, w in sorted(items, key=lambda t: -t[2]):
        for cl in clusters:
            if abs(d @ cl[0][1]) >= cos_max:
                cl.append((r, d, w))
                break
        else:
            clusters.append([(r, d, w)])
    out = {}
    for cl in clusters:
        ref = cl[0][1]
        mean = _unit(sum(w * (d if d @ ref >= 0 else -d) for _, d, w in cl))
        for r, d, _ in cl:
            out[r] = mean if d @ mean >= 0 else -mean
    return out


def _with_axis(kind: str, g: dict, d: np.ndarray, line: tuple | None, P: np.ndarray) -> dict:
    """Parameters of ``kind`` turned to axis direction / normal ``d`` about the centre of its
    region's points ``P`` (a plane through the same point, an axis through the same point of
    the old axis) and moved onto the common axis ``line`` (radii and angles unchanged)."""
    g = dict(g)
    c = P.mean(axis=0)
    if kind == "plane":
        n0 = _unit(g["n"])
        anchor = c - (c @ n0 - g["d"]) * n0
        g["n"], g["d"] = d, float(d @ anchor)
        return g
    o = _origin(kind, g)
    if kind in ("cylinder", "cone"):
        a0 = _unit(g["a"])
        pivot = o + ((c - o) @ a0) * a0
        o = pivot - ((pivot - o) @ a0) * d
    if line is not None:  # the point of the common line nearest the surface's own origin
        p, b = line
        o = p + ((o - p) @ b) * b
    key = {"cylinder": "p0", "cone": "apex", "torus": "c", "sphere": "c"}[kind]
    g[key] = o
    if kind in AXIAL:
        g["a"] = d
    return g


def regularize(fits: dict, points: dict, tol: float,
               contacts: dict | None = None) -> tuple[dict, dict]:  # fmt: skip
    """Fits with common directions and axes, and exact tangent contacts with planes, where that
    keeps every region within ``tol`` of its surface (module notes). ``contacts``: per pair of
    adjacent regions (r, s), r < s, the mesh points on the boundary between them. Returns
    (new fits, info)."""
    out = dict(fits)
    items = [(r, _direction(k, g), float(len(points[r]))) for r, (k, g) in fits.items()
             if _direction(k, g) is not None]  # fmt: skip
    dirs = _cluster_directions(items)
    # the points the fit was accepted on (a region may hold a few points of a neighbour)
    inl = {r: points[r][np.abs(_dist(k, g, points[r])) <= 2.0 * tol] for r, (k, g) in fits.items()}

    def accept(r: int, g: dict) -> bool:
        k, g0 = fits[r]
        P = inl[r]
        if not len(P):
            return False
        before = float(np.abs(_dist(k, g0, P)).max())
        limit = EXACT_SHARE * tol if before <= EXACT_SHARE * tol else max(tol, before)
        return float(np.abs(_dist(k, g, P)).max()) <= limit

    snapped_dir = 0
    for r, d in dirs.items():
        k, g = out[r]
        g2 = _with_axis(k, g, d, None, inl[r] if len(inl[r]) else points[r])
        if accept(r, g2):
            out[r] = (k, g2)
            snapped_dir += int(not np.allclose(d, _direction(k, g)))
    # common axis lines among the axial surfaces (and sphere centres on them)
    lines: list[tuple[np.ndarray, np.ndarray, list[int]]] = []
    axial = sorted((r for r, (k, _) in out.items() if k in AXIAL), key=lambda r: -len(points[r]))
    for r in axial:
        k, g = out[r]
        a, o = _unit(g["a"]), _origin(k, g)
        for p, b, members in lines:
            if abs(a @ b) >= 1 - 1e-12:
                off = (o - p) - ((o - p) @ b) * b
                if np.linalg.norm(off) <= OFFSET_TOL * tol:
                    members.append(r)
                    break
        else:
            lines.append((o, a, [r]))
    snapped_line = 0
    common = []
    for p, b, members in lines:
        if len(members) < 2:
            continue
        w = np.array([len(points[r]) for r in members], float)
        o = np.array([_origin(*out[r]) for r in members]) - p
        offs = o - np.outer(o @ b, b)
        q = p + (w[:, None] * offs).sum(axis=0) / w.sum()
        common.append((q, b))
        for r in members:
            k, g = out[r]
            g2 = _with_axis(k, g, _unit(g["a"]), (q, b), inl[r] if len(inl[r]) else points[r])
            if accept(r, g2):
                out[r] = (k, g2)
                snapped_line += 1
    for r, (k, g) in list(out.items()):
        if k != "sphere":
            continue
        c = _origin(k, g)
        for p, b in common:
            off = (c - p) - ((c - p) @ b) * b
            if np.linalg.norm(off) <= OFFSET_TOL * tol:
                g2 = _with_axis(k, g, b, (p, b), inl[r] if len(inl[r]) else points[r])
                if accept(r, g2):
                    out[r] = (k, g2)
                    snapped_line += 1
                break
    snapped_tangent = 0
    for r, (k, g) in list(out.items()):
        if k not in ("cylinder", "sphere") or not contacts:
            continue
        g2 = _tangent_to_planes(k, g, r, out, contacts)
        if g2 is not None and accept(r, g2):
            out[r] = (k, g2)
            snapped_tangent += 1
    return out, {"snapped_directions": snapped_dir, "snapped_axes": snapped_line,
                 "snapped_tangent": snapped_tangent}  # fmt: skip


def _radial(kind: str, g: dict, P: np.ndarray) -> np.ndarray:
    o = np.asarray(g["p0"] if kind == "cylinder" else g["c"], float)
    q = P - o
    if kind == "cylinder":
        a = _unit(g["a"])
        q = q - np.outer(q @ a, a)
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-300)


def _tangent_to_planes(kind: str, g: dict, r: int, fits: dict, contacts: dict) -> dict | None:
    """Cylinder / sphere ``g`` moved (least change of centre and radius) to touch exactly the
    planes its region meets tangentially; None if there are none or they are inconsistent."""
    rows, rhs = [], []
    o = np.asarray(g["p0"] if kind == "cylinder" else g["c"], float)
    cos_t = math.cos(math.radians(TANGENT_DEG))
    for (a, b), P in contacts.items():
        if r not in (a, b) or not len(P):
            continue
        q = b if a == r else a
        if q not in fits or fits[q][0] != "plane":
            continue
        n, d = _unit(fits[q][1]["n"]), float(fits[q][1]["d"])
        if np.median(np.abs(_radial(kind, g, P) @ n)) < cos_t:
            continue
        if kind == "cylinder" and abs(n @ _unit(g["a"])) > 1.0 - cos_t:
            continue
        side = 1.0 if n @ o - d < 0 else -1.0  # the centre is on this side: n.c - d = -side R
        # n.(o + dp) - d + side (R + dR) = 0
        rows.append(np.r_[n, side])
        rhs.append(-(n @ o - d + side * float(g["R"])))
    if not rows:
        return None
    if kind == "cylinder":  # the axis moves perpendicular to itself
        rows.append(np.r_[_unit(g["a"]), 0.0])
        rhs.append(0.0)
    A, y = np.array(rows), np.array(rhs)
    x = np.linalg.lstsq(A, y, rcond=None)[0]
    if np.abs(A @ x - y).max() > 1e-9 * max(1.0, float(g["R"])):  # inconsistent planes
        return None
    g2 = dict(g)
    g2["p0" if kind == "cylinder" else "c"] = o + x[:3]
    g2["R"] = float(g["R"]) + float(x[3])
    return g2 if g2["R"] > 0 else None


__all__ = ["regularize"]

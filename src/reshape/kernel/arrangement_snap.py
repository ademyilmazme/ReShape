"""Axis regularisation of fitted surfaces before their arrangement (``kernel.arrangement``).

Fits of one turned part give axes a few 1e-8 rad and 1e-6 mm apart; the Boolean then meets
nearly coaxial cones, cylinders, spheres and tori, whose intersections need the general
(marching) algorithms: slow (minutes) and fragile (cells lost with and without a fuzzy value).
Exactly coaxial surfaces intersect in circles found in closed form. So directions (axes and
plane normals) within ``ANGLE_DEG`` of each other get one common direction, and axis lines (and
sphere centres) within ``OFFSET_TOL`` fit tolerances of each other one common line, as long as
the region's points stay within the fit tolerance of the surface (the fit is not made worse
beyond what it was accepted with). A surface that its points are exactly on stays within
``EXACT_SHARE`` of the tolerance of them: the part's own planes may well be a fifth of a degree
apart (ABC 2316 was turned 0.085 mm off its true faces). A surface that would leave its points
keeps a line of its own, or its own direction, and the others are asked again without it.

The common direction and lines are the least squares of all these points (``_Axes``). A mean of
the axes is not: the 45 degree chamfer of a flange, 1.7 mm wide, may turn about the centre of the
sphere through its two circles, 60 mm away, and its points hardly notice. Fitted to a noisy mesh
its axis was 0.037 mm beside the part's, and in the mean it moved the axis of all others with it.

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
FOREIGN = 4.0  # times the median distance: a point farther from its surface is a neighbour's
SURE = 1e-3  # of the tolerance: nothing is known better than this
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


def _alike(fits: dict, points: dict) -> list[list[int]]:
    """The surfaces with a direction, in groups of nearly the same one (most points first)."""
    cos_max = math.cos(math.radians(ANGLE_DEG))
    groups: list[tuple[np.ndarray, list[int]]] = []
    for r in sorted(points, key=lambda r: -len(points[r])):
        d = _direction(*fits[r])
        if d is None or not len(points[r]):
            continue
        for first, rs in groups:
            if abs(d @ first) >= cos_max:
                rs.append(r)
                break
        else:
            groups.append((d, [r]))
    return [rs for _d, rs in groups]


def _slopes(kind: str, g: dict, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The gradient (n, 3) of ``_dist`` at the points ``P``, and its derivatives (n, k) by what the
    surface has of its own when its axis or normal is given: its place along it, its radii, its
    angle."""
    a = _direction(kind, g)
    q = P - (a * g["d"] if kind == "plane" else _origin(kind, g))
    h = q @ a
    e = q - np.outer(h, a)
    rho = np.linalg.norm(e, axis=1)
    e /= np.maximum(rho, 1e-300)[:, None]
    one = np.ones(len(P))
    if kind == "plane":
        out, along, own = 0.0 * one, one, []
    elif kind == "cylinder":
        out, along, own = one, 0.0 * one, [-one]
    elif kind == "cone":
        c, s = math.cos(g["beta"]), math.sin(g["beta"])
        out, along, own = c * one, -s * one, [-rho * s - h * c]
    else:
        tube = np.maximum(np.hypot(rho - g["R"], h), 1e-300)
        out, along = (rho - g["R"]) / tube, h / tube
        own = [-out, -one]
    return out[:, None] * e + along[:, None] * a, np.column_stack([-along, *own])


def _refitted(kind: str, g: dict, P: np.ndarray) -> dict:
    """``g`` with its axis or normal kept and what is its own fitted to ``P`` (least squares)."""
    names = {"plane": (), "cylinder": ("R",), "cone": ("beta",), "torus": ("R", "r")}[kind]
    for _ in range(3):
        step = np.linalg.lstsq(_slopes(kind, g, P)[1], -_dist(kind, g, P), rcond=1e-9)[0]
        g = dict(g)
        if kind == "plane":
            g["d"] = float(g["d"] + step[0])
        else:
            key = {"cylinder": "p0", "cone": "apex", "torus": "c"}[kind]
            g[key] = _origin(kind, g) + step[0] * _direction(kind, g)
        for name, x in zip(names, step[1:], strict=True):
            g[name] = float(g[name] + x)
    return g


class _Axes:
    """Surfaces of nearly one direction and what the points of each say about it and about the
    line its axis is on.

    A direction is ``d + across @ t`` (not normalized), a line passes ``across @ s`` beside a given
    point: for a line, exactly linear in ``(t, s)``. A surface says ``(M, y, foot)``: the sum of the
    squares of its points' distances, in units of its own misfit, is ``z M z / 2 - y z`` and a
    constant for ``z = (t, s)`` with ``s`` at ``foot``, a point of its axis, when all that is its
    own (``_slopes``) follows."""

    def __init__(self, rs: list[int], fits: dict, points: dict, tol: float) -> None:
        self.d = _direction(*fits[rs[0]])
        x = np.eye(3)[np.abs(self.d).argmin()]
        x = _unit(x - (x @ self.d) * self.d)
        self.across = np.column_stack([x, np.cross(self.d, x)])
        self.axial = {r for r in rs if fits[r][0] in AXIAL}
        self.said = {r: self._says(*fits[r], points[r], SURE * tol) for r in rs}

    def _says(self, kind: str, g: dict, P: np.ndarray, sure: float):
        a, c, E = _direction(kind, g), P.mean(axis=0), self.across
        o = a * g["d"] if kind == "plane" else _origin(kind, g)
        foot = o + ((c - o) @ a) * a
        n, B = _slopes(kind, g, P)
        q, off = P - foot, _dist(kind, g, P)
        turn = (n @ a)[:, None] * (q @ E) - (q @ a)[:, None] * (n @ E)
        A = np.column_stack([math.copysign(1.0, a @ self.d) * turn, -n @ E, off])
        A -= B @ np.linalg.lstsq(B, A, rcond=1e-9)[0]
        A /= math.sqrt(float(off @ off) / len(P) + sure**2)
        M = A[:, :4].T @ A[:, :4]
        return M, M[:, :2] @ (E.T @ a / (a @ self.d)) - A[:, :4].T @ A[:, 4], foot

    def common(self, rs: list[int], lines: list[list[int]]):
        """The direction of the surfaces ``rs`` and a point of each of ``lines``, the groups of the
        axial ones that have one in common (every axial one is in a group)."""
        n = 2 + 2 * len(lines)
        N, y = np.zeros((n, n)), np.zeros(n)
        on = {r: j for j, line in enumerate(lines) for r in line}
        at = [self.said[line[0]][2] for line in lines]
        for r in rs:
            M, b, foot = self.said[r]
            J = np.zeros((4, n))
            J[:2, :2] = np.eye(2)
            if r in on:
                j = on[r]
                J[2:, :2] = np.eye(2) * ((foot - at[j]) @ self.d)
                J[2:, 2 + 2 * j : 4 + 2 * j] = np.eye(2)
                b = b + M[:, 2:] @ (self.across.T @ (foot - at[j]))
            N += J.T @ M @ J
            y += J.T @ b
        s = np.sqrt(np.diag(N))
        s = np.where(s > 0.0, 1.0 / np.maximum(s, 1e-300), 0.0)
        z = s * np.linalg.lstsq(s[:, None] * N * s, s * y, rcond=1e-12)[0]
        points = [p + self.across @ z[2 + 2 * j : 4 + 2 * j] for j, p in enumerate(at)]
        return _unit(self.d + self.across @ z[:2]), points

    def lines(self, rs: list[int], alone: set[int], reach: float) -> list[list[int]]:
        """The axial ones of ``rs`` by the line they are on, to within ``reach`` when all have the
        same direction; those in ``alone`` have their own."""
        axial = [r for r in rs if r in self.axial]
        d, points = self.common(rs, [[r] for r in axial])
        out: list[tuple[np.ndarray, list[int]]] = []
        for r, p in zip(axial, points, strict=True):
            for q, line in out:
                off = (p - q) - ((p - q) @ d) * d
                if not alone & {r, line[0]} and np.linalg.norm(off) <= reach:
                    line.append(r)
                    break
            else:
                out.append((p, [r]))
        return [line for _p, line in out]


def _aligned(rs: list[int], fits: dict, points: dict, tol: float, strain) -> tuple[dict, list]:
    """Those of the surfaces ``rs``, of nearly one direction, that can have one and the same, their
    axes on common lines where they can: their fits, and the lines ``(point, direction, regions)``.
    ``strain(r, g)`` above 1: the points of ``r`` do not allow ``g``."""
    if len(rs) < 2:
        return {}, []
    axes, alone = _Axes(rs, fits, points, tol), set()
    while len(rs) > 1:
        lines = axes.lines(rs, alone, OFFSET_TOL * tol)
        d, at = axes.common(rs, lines)
        on = {r: (p, d) for p, line in zip(at, lines, strict=True) for r in line}
        new, hard = {}, {}
        for r in rs:
            kind, g = fits[r]
            a = d if _direction(kind, g) @ d >= 0 else -d
            g = _refitted(kind, _with_axis(kind, g, a, on.get(r), points[r]), points[r])
            new[r], x = (kind, g), strain(r, g)
            if not x <= 1.0:
                hard[r] = x if np.isfinite(x) else math.inf
        if not hard:
            return new, [(p, d, line) for p, line in zip(at, lines, strict=True)]
        shared = {r for line in lines if len(line) > 1 for r in line}
        out = {r for r, x in hard.items() if x >= 0.5 * max(hard.values())}  # the others may stay
        alone |= out & shared
        rs = [r for r in rs if r not in out - shared]
    return {}, []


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
    # the points the fit was accepted on (a region may hold a few points of a neighbour)
    inl, told = {}, {}
    for r, (k, g) in fits.items():
        off = np.abs(_dist(k, g, points[r]))
        inl[r] = points[r][off <= 2.0 * tol]
        told[r] = points[r][off <= min(2.0 * tol, max(EXACT_SHARE * tol, FOREIGN * float(
            np.median(off)) if len(off) else 0.0))]  # fmt: skip

    def strain(r: int, g: dict) -> float:
        k, g0 = fits[r]
        P = inl[r]
        if not len(P):
            return math.inf
        before = float(np.abs(_dist(k, g0, P)).max())
        limit = EXACT_SHARE * tol if before <= EXACT_SHARE * tol else max(tol, before)
        return float(np.abs(_dist(k, g, P)).max()) / limit

    snapped_dir = snapped_line = 0
    common = []
    for rs in _alike(fits, told):
        new, lines = _aligned(rs, fits, told, tol, strain)
        out.update(new)
        snapped_dir += sum(not np.allclose(_direction(*f), _direction(*fits[r]))
                           for r, f in new.items())  # fmt: skip
        for p, d, line in lines:
            if len(line) > 1:
                common.append((p, d))
                snapped_line += len(line)
    for r, (k, g) in list(out.items()):  # sphere centres
        if k != "sphere":
            continue
        c = _origin(k, g)
        for p, b in common:
            off = (c - p) - ((c - p) @ b) * b
            if np.linalg.norm(off) <= OFFSET_TOL * tol:
                g2 = _with_axis(k, g, b, (p, b), inl[r] if len(inl[r]) else points[r])
                if strain(r, g2) <= 1.0:
                    out[r] = (k, g2)
                    snapped_line += 1
                break
    snapped_tangent = 0
    for r, (k, g) in list(out.items()):
        if k not in ("cylinder", "sphere") or not contacts:
            continue
        g2 = _tangent_to_planes(k, g, r, out, contacts)
        if g2 is not None and strain(r, g2) <= 1.0:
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

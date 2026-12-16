"""Feature recognition of ``recon.parametric`` on a described B-Rep (``kernel.feature_geom``):
holes, circular hole patterns, fillets with the sharp edges they replace, and the faces a set of
features removes (see ``recon.parametric`` for the rules)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..kernel.feature_geom import EdgeGeom, FaceGeom

SMOOTH_DEG = 3.0  # an edge with outward normals within this angle is tangent
PARALLEL = math.cos(math.radians(0.5))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _snap(d: np.ndarray, eps: float) -> np.ndarray:
    """``d`` replaced by the nearest signed global axis when within ``eps`` radians."""
    k = int(np.argmax(np.abs(d)))
    if 1.0 - abs(d[k]) <= 0.5 * eps * eps:
        out = np.zeros(3)
        out[k] = math.copysign(1.0, d[k])
        return out
    return d


def _line_dist(p, o, a) -> float:
    q = np.asarray(p, float) - o
    return float(np.linalg.norm(q - (q @ a) * a))


def same_surface(f: FaceGeom, g: FaceGeom, tol: float) -> bool:
    """Do two faces lie on the same analytic surface (within ``tol``)?"""
    if f.kind != g.kind or f.kind == "other":
        return False
    a, b = f.frame, g.frame
    za, zb = _unit(a["z"]), _unit(b["z"])
    if f.kind == "plane":
        return abs(za @ zb) > PARALLEL and abs((b["O"] - a["O"]) @ za) <= tol
    if f.kind == "sphere":
        return np.linalg.norm(a["O"] - b["O"]) <= tol and abs(a["R"] - b["R"]) <= tol
    if abs(za @ zb) <= PARALLEL or _line_dist(b["O"], a["O"], za) > tol:
        return False
    if f.kind == "cylinder":
        return abs(a["R"] - b["R"]) <= tol
    if f.kind == "torus":
        return (
            abs((b["O"] - a["O"]) @ za) <= tol
            and abs(a["R"] - b["R"]) <= tol
            and abs(a["r"] - b["r"]) <= tol
        )
    return False  # cones: never merged


# -- recognition --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Hole:
    faces: tuple[int, ...]
    bottoms: tuple[int, ...]
    diameter: float
    entry: np.ndarray
    direction: np.ndarray
    depth: float
    through: bool


def _boundary(group: set[int], F: list[FaceGeom], E: list[EdgeGeom]) -> list[tuple[int, int]]:
    """(edge, outside face) pairs around a face group (seams and degenerate edges skipped)."""
    out = []
    for f in group:
        for e in F[f].edges:
            ed = E[e]
            if ed.degenerate or ed.seam:
                continue
            for g in ed.faces:
                if g not in group:
                    out.append((e, g))
    return out


def find_holes(F, E, tol: float) -> tuple[list[Hole], list[dict]]:
    groups: list[list[int]] = []
    for f in F:
        if f.kind != "cylinder":
            continue
        for g in groups:
            if same_surface(F[g[0]], f, tol):
                g.append(f.index)
                break
        else:
            groups.append([f.index])
    holes, rejected = [], []
    for g in groups:
        fr = F[g[0]].frame
        o, a, r = np.asarray(fr["O"], float), _unit(fr["z"]), float(fr["R"])
        concave = []
        for f in g:
            q = F[f].point - o
            concave.append(float(F[f].normal @ (q - (q @ a) * a)) < 0)
        if not all(concave):
            continue
        pts = np.vstack([E[e].points for f in g for e in F[f].edges if not E[e].degenerate])
        q = pts - o
        ang = np.sort(np.arctan2(q @ _perp(a)[1], q @ _perp(a)[0]))
        gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * math.pi]))
        if gaps.max() > math.radians(60):
            continue  # a partial cylinder (slot end, fillet), not a hole
        bnd = _boundary(set(g), F, E)
        t = {e: (E[e].points - o) @ a for e, _ in bnd}
        if not t:
            continue
        t0 = min(v.min() for v in t.values())
        t1 = max(v.max() for v in t.values())
        state = {0: set(), 1: set()}
        bottoms: set[int] = set()
        for e, h in bnd:
            end = 0 if abs(t[e].mean() - t0) <= abs(t[e].mean() - t1) else 1
            u = a if end == 0 else -a  # into the hole from this end
            k = E[e].faces.index(h)
            nrm = E[e].normals[k]
            if nrm is None:
                state[end].add("unknown")
                continue
            c = float((nrm @ u).min()), float((nrm @ u).max())
            if F[h].kind == "plane" and c[0] > PARALLEL:
                state[end].add("flat")
                bottoms.add(h)
            elif c[1] <= 0.05:
                state[end].add("open")
            else:
                state[end].add("other")
        s0, s1 = (next(iter(state[k])) if len(state[k]) == 1 else "mixed" for k in (0, 1))
        rec = {"kind": "hole", "faces": sorted(g), "diameter": 2 * r, "ends": [s0, s1]}
        if {s0, s1} == {"open"}:
            through, entry_end = True, (1 if a @ np.ones(3) > 0 else 0)
        elif {s0, s1} == {"open", "flat"}:
            through, entry_end = False, (0 if s0 == "open" else 1)
        else:
            rejected.append({**rec, "reason": "hole ends are not open/flat-bottom"})
            continue
        d = a if entry_end == 0 else -a
        entry = o + (t0 if entry_end == 0 else t1) * a
        holes.append(
            Hole(tuple(sorted(g)), tuple(sorted(bottoms)), 2 * r, entry, d, float(t1 - t0), through)
        )
    return holes, rejected


def _perp(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors completing ``a`` to a right-handed frame (the first from the global
    axis most perpendicular to ``a``)."""
    k = int(np.argmin(np.abs(a)))
    e = np.zeros(3)
    e[k] = 1.0
    x = _unit(e - (e @ a) * a)
    return x, np.cross(a, x)


@dataclass(frozen=True, slots=True)
class Pattern:
    holes: tuple[int, ...]  # indices into the hole list, the seed first, then by angle
    center: np.ndarray
    axis: np.ndarray
    step_deg: float


def find_patterns(holes: list[Hole], tol: float) -> list[Pattern]:
    out, used = [], set()
    for i, h in enumerate(holes):
        if i in used:
            continue
        grp = [
            j
            for j, g in enumerate(holes)
            if j not in used
            and abs(g.diameter - h.diameter) <= tol
            and g.through == h.through
            and abs(g.depth - h.depth) <= tol
            and g.direction @ h.direction > PARALLEL
        ]
        if len(grp) < 3:
            continue
        a = h.direction
        x, y = _perp(a)
        P = np.array([[holes[j].entry @ x, holes[j].entry @ y] for j in grp])
        if np.ptp([holes[j].entry @ a for j in grp]) > tol:
            continue
        A = np.c_[2 * P, np.ones(len(P))]
        sol = np.linalg.lstsq(A, (P * P).sum(1), rcond=None)[0]
        c2, rad = sol[:2], math.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.0))
        if rad <= tol or np.abs(np.hypot(*(P - c2).T) - rad).max() > tol:
            continue
        th = np.arctan2(P[:, 1] - c2[1], P[:, 0] - c2[0])
        order = np.argsort(th)
        th = th[order]
        n = len(grp)
        steps = np.diff(np.concatenate([th, th[:1] + 2 * math.pi]))
        ang_tol = 2 * tol / rad
        if np.abs(steps - 2 * math.pi / n).max() <= ang_tol:
            seed, step = 0, 2 * math.pi / n
        else:  # a partial arc: equal steps except one gap
            gap = int(np.argmax(steps))
            rest = np.delete(steps, gap)
            if np.abs(rest - rest.mean()).max() > ang_tol:
                continue
            seed, step = (gap + 1) % n, float(rest.mean())
        ids = tuple(grp[order[(seed + k) % n]] for k in range(n))
        center = c2[0] * x + c2[1] * y + (h.entry @ a) * a
        used.update(grp)
        out.append(Pattern(ids, center, a, math.degrees(step)))
    return out


@dataclass(frozen=True, slots=True)
class Fillet:
    faces: tuple[int, ...]  # cylinder/torus faces and their sphere vertex blends
    radius: float
    rails: tuple[tuple[int, int, int], ...]  # (fillet face, neighbour a, neighbour b)


@dataclass(frozen=True, slots=True)
class Pocket:
    floor: int
    walls: tuple[int, ...]
    depth: float  # floor to the open face, along the floor's outward normal


def find_pockets(F, E, holes: list[Hole], tol: float) -> list[Pocket]:
    """Planar floors with one wire whose neighbours are walls parallel to the floor normal
    (planes facing into the pocket, concave cylinders), every wall opening onto planes
    across the normal at one level above the floor."""
    in_hole = {f for h in holes for f in h.faces}
    out = []
    for fl in F:
        if fl.kind != "plane" or len(fl.wires) != 1:
            continue
        n = fl.normal
        walls = sorted({g for e in fl.wires[0] for g in E[e].faces if g != fl.index})
        if not walls or any(w in in_hole for w in walls):
            continue
        ok = True
        for w in walls:
            g = F[w]
            if g.kind == "plane":
                ok = abs(g.normal @ n) < 1e-3 and (fl.point - g.point) @ g.normal > tol
            elif g.kind == "cylinder":
                a = _unit(g.frame["z"])
                q = g.point - g.frame["O"]
                ok = abs(a @ n) > PARALLEL and float(g.normal @ (q - (q @ a) * a)) < 0
            else:
                ok = False
            if not ok:
                break
        if not ok:
            continue
        levels = []
        for w in walls:
            for e in F[w].edges:
                if E[e].degenerate or E[e].seam:
                    continue
                for h in E[e].faces:
                    if h == w or h == fl.index or h in walls:
                        continue
                    t = F[h]
                    if t.kind != "plane" or t.normal @ n < PARALLEL:
                        ok = False
                    else:
                        levels.append(float((t.point - fl.point) @ n))
        if not ok or not levels or np.ptp(levels) > tol or min(levels) <= tol:
            continue
        out.append(Pocket(fl.index, tuple(walls), float(np.mean(levels))))
    return out


def find_fillets(
    F, E, holes: list[Hole], tol: float, exclude: set[int] = frozenset()
) -> tuple[list[Fillet], list[dict]]:
    in_hole = {f for h in holes for f in h.faces} | set(exclude)
    cand: dict[int, float] = {}
    for f in F:
        if f.index in in_hole or f.kind not in ("cylinder", "torus", "sphere"):
            continue
        sm = [
            e
            for e in f.edges
            if not E[e].degenerate and not E[e].seam and E[e].normal_angle_deg <= SMOOTH_DEG
        ]
        live = [e for e in f.edges if not E[e].degenerate and not E[e].seam]
        if f.kind == "sphere" and sm and len(sm) == len(live):
            cand[f.index] = float(f.frame["R"])
        elif f.kind != "sphere" and len(sm) >= 2:
            cand[f.index] = float(f.frame["R"] if f.kind == "cylinder" else f.frame["r"])
    groups: list[list[int]] = []
    for k in sorted(cand, key=cand.get):
        if groups and abs(cand[groups[-1][0]] - cand[k]) <= tol:
            groups[-1].append(k)
        else:
            groups.append([k])
    fillets, rejected = [], []
    for g in groups:
        rails = []
        bad = None
        for f in g:
            if F[f].kind == "sphere":
                continue
            nb = sorted(
                {
                    h
                    for e in F[f].edges
                    if E[e].normal_angle_deg <= SMOOTH_DEG
                    for h in E[e].faces
                    if h != f and h not in cand
                }
            )
            if len(nb) != 2:
                bad = f"fillet face {f} has {len(nb)} tangent neighbours (2 needed)"
                break
            rails.append((f, nb[0], nb[1]))
        r = float(np.mean([cand[f] for f in g]))
        if bad or not rails:
            rejected.append(
                {"kind": "fillet", "faces": g, "radius": r, "reason": bad or "only vertex blends"}
            )
            continue
        fillets.append(Fillet(tuple(g), r, tuple(rails)))
    return fillets, rejected


def fillet_edges(fl: Fillet, F, E, D_faces, D_edges, tol: float) -> list[dict] | None:
    """The sharp edges of the defeatured solid that ``fl`` rounds (``None`` if one is
    missing)."""
    out, seen = [], set()
    for f, a, b in fl.rails:
        near = np.vstack([E[e].points for e in F[f].edges])
        best = None
        for ed in D_edges:
            if len(ed.faces) != 2 or ed.degenerate or ed.index in seen:
                continue
            fa, fb = (D_faces[i] for i in ed.faces)
            if not (
                (same_surface(fa, F[a], tol) and same_surface(fb, F[b], tol))
                or (same_surface(fa, F[b], tol) and same_surface(fb, F[a], tol))
            ):
                continue
            d = float(np.min(np.linalg.norm(ed.points[:, None] - near[None], axis=2)))
            if d <= 3.0 * fl.radius + tol and (best is None or d < best[0]):
                best = (d, ed)
        if best is None:
            return None
        ed = best[1]
        seen.add(ed.index)
        out.append(
            {
                "mid": ed.points[len(ed.points) // 2].tolist(),
                "start": ed.points[0].tolist(),
                "end": ed.points[-1].tolist(),
                "closed": bool(np.linalg.norm(ed.points[0] - ed.points[-1]) <= 1e-7),
                "points": ed.points[[2, 4, 6]].tolist() if len(ed.points) >= 7 else [],
            }
        )
    return out


# -- units of features and their removal ---------------------------------------------------
@dataclass(frozen=True, slots=True)
class Unit:
    kind: str  # hole, pattern, fillet or pocket
    holes: tuple[int, ...] = ()
    pattern: Pattern | None = None
    fillet: Fillet | None = None
    pocket: Pocket | None = None


def removal_faces(units: list[Unit], holes: list[Hole], F, E) -> list[int]:
    rem: set[int] = set()
    bottoms: set[int] = set()
    for u in units:
        for i in u.holes:
            rem.update(holes[i].faces)
            bottoms.update(holes[i].bottoms)
        if u.fillet is not None:
            rem.update(u.fillet.faces)
        if u.pocket is not None:
            rem.update((u.pocket.floor, *u.pocket.walls))
    for b in sorted(bottoms):  # a bottom goes when every neighbour across its edges goes
        if all(h in rem or h == b for e in F[b].edges for h in E[e].faces):
            rem.add(b)
    return sorted(rem)


__all__ = [
    "Fillet",
    "Hole",
    "Pattern",
    "Pocket",
    "Unit",
    "fillet_edges",
    "find_fillets",
    "find_holes",
    "find_patterns",
    "find_pockets",
    "removal_faces",
    "same_surface",
]

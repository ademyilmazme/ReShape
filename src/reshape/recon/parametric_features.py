"""Feature recognition of ``recon.parametric`` on a described B-Rep (``kernel.feature_geom``):
holes, circular hole patterns and pockets, and the faces a set of features removes (see
``recon.parametric`` for the rules; the fillets are in ``parametric_fillets``). ``in_runs`` puts
equal holes next to each other, so that a CAD system can make one feature of them."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..kernel.feature_geom import EdgeGeom, FaceGeom

SMOOTH_DEG = 3.0  # an edge with outward normals within this angle is tangent
PARALLEL = math.cos(math.radians(0.5))
FAR = 100.0  # of the extent of the holes: a circle through them that is larger is no pattern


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


def _as_hole(g: list[int], F, E) -> Hole | dict | None:
    """The faces of one cylinder as a hole, or what speaks against it; ``None`` if they are the
    wall of none."""
    fr = F[g[0]].frame
    o, a, r = np.asarray(fr["O"], float), _unit(fr["z"]), float(fr["R"])
    concave = []
    for f in g:
        q = F[f].point - o
        concave.append(float(F[f].normal @ (q - (q @ a) * a)) < 0)
    if not all(concave):
        return None
    pts = np.vstack([E[e].points for f in g for e in F[f].edges if not E[e].degenerate])
    q = pts - o
    ang = np.sort(np.arctan2(q @ _perp(a)[1], q @ _perp(a)[0]))
    gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * math.pi]))
    if gaps.max() > math.radians(60):
        return None  # a partial cylinder (slot end, fillet), not a hole
    bnd = _boundary(set(g), F, E)
    t = {e: (E[e].points - o) @ a for e, _ in bnd}
    if not t:
        return None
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
    if {s0, s1} == {"open"}:
        through, entry_end = True, (1 if a @ np.ones(3) > 0 else 0)
    elif {s0, s1} == {"open", "flat"}:
        through, entry_end = False, (0 if s0 == "open" else 1)
    else:
        return {"kind": "hole", "faces": sorted(g), "diameter": 2 * r, "ends": [s0, s1],
                "reason": "hole ends are not open/flat-bottom"}  # fmt: skip
    d = a if entry_end == 0 else -a
    entry = o + (t0 if entry_end == 0 else t1) * a
    return Hole(
        tuple(sorted(g)), tuple(sorted(bottoms)), 2 * r, entry, d, float(t1 - t0), through
    )


def _walls(g: list[int], F) -> list[list[int]]:
    """The faces of one cylinder, those together that touch each other."""
    left, out = set(g), []
    while left:
        wall, new = set(), {min(left)}
        while new:
            wall |= new
            edges = {e for f in new for e in F[f].edges}
            new = {f for f in left - wall if not edges.isdisjoint(F[f].edges)}
        out.append(sorted(wall))
        left -= wall
    return out


def _in_line(holes: list[Hole], empty: Callable[[Hole], bool]) -> list[Hole]:
    """Equal holes in one line, like those of a pin through both walls of a tube or both lugs of a
    clevis: one hole if they are open at both ends and it is ``empty`` between them."""
    first = holes[0]
    a, at = first.direction, float(first.entry @ first.direction)
    ends = [float(h.entry @ a) + x * float(h.direction @ a) for h in holes for x in (0.0, h.depth)]
    low, high = min(ends), max(ends)
    faces = tuple(sorted(f for h in holes for f in h.faces))
    one = Hole(faces, (), first.diameter, first.entry + (low - at) * a, a, high - low, True)
    return [one] if all(h.through for h in holes) and empty(one) else holes


def find_holes(
    F, E, tol: float, empty: Callable[[Hole], bool] = lambda _: False
) -> tuple[list[Hole], list[dict]]:
    """The holes among the cylinders, and those that are none; ``empty``: has the solid nothing
    inside of a hole that is asked about?"""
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
        if len(walls := _walls(g, F)) > 1:
            alone = [_as_hole(w, F, E) for w in walls]
            if all(isinstance(h, Hole) for h in alone):
                holes += _in_line(alone, empty)
                continue
        found = _as_hole(g, F, E)
        if isinstance(found, Hole):
            holes.append(found)
        elif found is not None:
            rejected.append(found)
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


def find_patterns(holes: list[Hole], tol: float, same: float) -> list[Pattern]:
    """Equal holes at equal steps on a circle; ``same``: how far two sizes or places of the part
    may be apart and still be one. Holes in a straight row are on a circle too, on one thousands of
    kilometres large: a row, and an arc that is hardly told from one, is no pattern."""
    out, used = [], set()
    for i, h in enumerate(holes):
        if i in used:
            continue
        grp = [
            j
            for j, g in enumerate(holes)
            if j not in used
            and abs(g.diameter - h.diameter) <= same
            and g.through == h.through
            and abs(g.depth - h.depth) <= same
            and g.direction @ h.direction > PARALLEL
        ]
        if len(grp) < 3:
            continue
        a = h.direction
        x, y = _perp(a)
        P = np.array([[holes[j].entry @ x, holes[j].entry @ y] for j in grp])
        if np.ptp([holes[j].entry @ a for j in grp]) > same:
            continue
        about = P - P.mean(axis=0)
        if np.abs(about @ np.linalg.svd(about, full_matrices=False)[2][1]).max() <= tol:
            continue
        A = np.c_[2 * P, np.ones(len(P))]
        sol = np.linalg.lstsq(A, (P * P).sum(1), rcond=None)[0]
        c2, rad = sol[:2], math.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.0))
        if not tol < rad <= FAR * np.linalg.norm(np.ptp(P, axis=0)):
            continue
        if np.abs(np.hypot(*(P - c2).T) - rad).max() > same:
            continue
        th = np.arctan2(P[:, 1] - c2[1], P[:, 0] - c2[0])
        order = np.argsort(th)
        th = th[order]
        n = len(grp)
        steps = np.diff(np.concatenate([th, th[:1] + 2 * math.pi]))
        ang_tol = 2 * same / rad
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
    """Planar floors whose neighbours are walls parallel to the floor normal (planes facing
    into the pocket, concave cylinders), every wall opening onto planes across the normal at
    one level above the floor. Holes in the floor or in a wall are features of their own and do
    not count."""
    in_hole = {f for h in holes for f in h.faces}
    out = []
    for fl in F:
        if fl.kind != "plane":
            continue
        if any(not in_hole.issuperset(g for g in E[e].faces if g != fl.index)
               for wire in fl.wires[1:] for e in wire):  # fmt: skip
            continue  # something stands on the floor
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
                    if h == w or h == fl.index or h in walls or h in in_hole:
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


# -- units of features and their removal ---------------------------------------------------
@dataclass(frozen=True, slots=True)
class Unit:
    kind: str  # hole, pattern, fillet or pocket
    holes: tuple[int, ...] = ()
    pattern: Pattern | None = None
    fillet: Fillet | None = None
    pocket: Pocket | None = None


def same_hole(g: Hole, h: Hole, tol: float) -> bool:
    """One size, one kind, one direction, and entries in one plane: one feature with two points."""
    return (
        abs(g.diameter - h.diameter) <= tol
        and abs(g.depth - h.depth) <= tol
        and g.through == h.through
        and g.direction @ h.direction > PARALLEL
        and abs((g.entry - h.entry) @ h.direction) <= tol
    )


def _begins_in(h: Hole, g: Hole, tol: float) -> bool:
    """Does ``h`` begin on the flat bottom of ``g`` (a counterbore)?"""
    if g.through or abs(g.direction @ h.direction) <= PARALLEL:
        return False
    q = h.entry - (g.entry + g.depth * g.direction)
    off = float(q @ g.direction)
    aside = float(np.linalg.norm(q - off * g.direction))
    return abs(off) <= tol and aside + 0.5 * h.diameter <= 0.5 * g.diameter + tol


def in_runs(units: list[Unit], holes: list[Hole], tol: float) -> list[Unit]:
    """The hole and pattern units in the order they are made: equal holes that are no seed of a
    pattern one after the other, where the first of them stood, and a hole that begins on the
    bottom of another one after it. Nothing else moves."""

    def one_feature(a: Unit, b: Unit) -> bool:
        seeds = a.pattern is not None or b.pattern is not None
        return not seeds and same_hole(holes[a.holes[0]], holes[b.holes[0]], tol)

    runs: list[list[Unit]] = []
    for u in units:
        run = next((r for r in runs if one_feature(r[0], u)), None)
        if run is None:
            runs.append([u])
        else:
            run.append(u)
    bored = [[holes[i] for u in run for i in u.holes] for run in runs]
    left, out = list(range(len(runs))), []
    while left:
        free = (k for k in left if not any(
            _begins_in(h, g, tol) for h in bored[k] for j in left if j != k for g in bored[j]
        ))  # fmt: skip
        k = next(free, left[0])  # none is free: they begin in one another, no order is right
        left.remove(k)
        out += runs[k]
    return out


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
    "find_holes",
    "find_patterns",
    "find_pockets",
    "in_runs",
    "removal_faces",
    "same_hole",
    "same_surface",
]

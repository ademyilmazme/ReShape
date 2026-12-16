"""Parametric reconstruction: a valid B-Rep solid as an ordered, verified feature history.

Recognition (on the B-Rep, ``kernel.feature_geom``):

- **holes**: concave cylinders covering the full circle, each end either open (the adjacent
  faces face away from the hole) or a flat bottom (a plane across the axis facing into the
  hole); through (both ends open) or blind (one flat bottom). Equal holes whose entries lie on
  a circle with equal angular steps form a **circular pattern**.
- **fillets**: cylinders and tori with at least two tangent edges (normals within
  ``SMOOTH_DEG``) towards two other faces, grouped by radius; spheres whose edges are all
  tangent are their vertex blends. The sharp edge a fillet replaces is the edge of the
  defeatured solid between the two neighbouring surfaces, next to the fillet.
- **base**: the solid without the recognised features (``BRepAlgoAPI_Defeaturing``) is an
  **extrusion** (two parallel planar caps, every other face a plane or cylinder parallel to
  the direction: the profile is the start cap's wires, each edge replaced by the exact trace of
  its side surface, corners where neighbouring traces meet) or a **revolution** (every face a
  surface of revolution about one axis: the profile is the meridian chain of the faces, closed
  along the axis), else the imported (defeatured) body.

Verification: the history is replayed with OpenCascade (``kernel.history_build``) and compared
with the input solid: two-sided sampled distance within the tolerance and volume within
``tolerance * area``. Attempts, in order: every recognised feature; the features that verify
one by one; none (base only); the imported input body (always exact). Only a replay that
passed is reported ``verified``; what failed is listed in ``rejected``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..ir.history import FeatureHistory, HistoryFeature
from ..kernel import ShapeHandle, write_step
from ..kernel.feature_geom import EdgeGeom, FaceGeom, defeature, describe_solid
from ..kernel.history_build import ReplayError, compare_solids, replay
from . import parametric_profile as PP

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


def find_fillets(F, E, holes: list[Hole], tol: float) -> tuple[list[Fillet], list[dict]]:
    in_hole = {f for h in holes for f in h.faces}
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
            }
        )
    return out


# -- units of features and their removal ---------------------------------------------------
@dataclass(frozen=True, slots=True)
class Unit:
    kind: str  # hole, pattern or fillet
    holes: tuple[int, ...] = ()
    pattern: Pattern | None = None
    fillet: Fillet | None = None


def removal_faces(units: list[Unit], holes: list[Hole], F, E) -> list[int]:
    rem: set[int] = set()
    bottoms: set[int] = set()
    for u in units:
        for i in u.holes:
            rem.update(holes[i].faces)
            bottoms.update(holes[i].bottoms)
        if u.fillet is not None:
            rem.update(u.fillet.faces)
    for b in sorted(bottoms):  # a bottom goes when every neighbour across its edges goes
        if all(h in rem or h == b for e in F[b].edges for h in E[e].faces):
            rem.add(b)
    return sorted(rem)


# -- assembly and verification ---------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ParametricResult:
    history: FeatureHistory
    solid: ShapeHandle  # the replayed history (the input itself when only imported)
    bodies: dict[str, ShapeHandle]  # imported bodies by feature id


def _hole_params(h: Hole, eps: float) -> dict[str, Any]:
    return {
        "diameter": h.diameter,
        "depth": h.depth,
        "through": h.through,
        "entry": h.entry.tolist(),
        "direction": _snap(h.direction, eps).tolist(),
        "margin": max(0.2, 0.05 * h.diameter),
    }


def _unit_features(
    units: list[Unit], holes: list[Hole], F, E, DF, DE, tol: float, eps: float, first: int
) -> tuple[list[HistoryFeature], list[dict]]:
    """Fillets first (their edges belong to the base), then holes and patterns."""
    feats: list[HistoryFeature] = []
    rejected: list[dict] = []

    def fid() -> str:
        return f"F{first + len(feats)}"

    for u in units:
        if u.fillet is None:
            continue
        edges = fillet_edges(u.fillet, F, E, DF, DE, tol)
        if edges is None:
            rejected.append(
                {
                    "kind": "fillet",
                    "faces": list(u.fillet.faces),
                    "radius": u.fillet.radius,
                    "reason": "sharp edge not found on the defeatured solid",
                }
            )
            continue
        feats.append(
            HistoryFeature(
                fid(),
                "fillet",
                {"radius": u.fillet.radius, "edges": edges},
                evidence={"faces": list(u.fillet.faces)},
            )
        )
    for u in units:
        if u.fillet is not None:
            continue
        h = holes[u.holes[0]]
        seed = HistoryFeature(
            fid(), "hole", _hole_params(h, eps), evidence={"faces": list(h.faces)}
        )
        feats.append(seed)
        if u.pattern is not None:
            pt = u.pattern
            feats.append(
                HistoryFeature(
                    fid(),
                    "pattern_circular",
                    {
                        "seed": seed.id,
                        "count": len(pt.holes),
                        "angle_step_deg": pt.step_deg,
                        "axis_point": pt.center.tolist(),
                        "axis_direction": _snap(pt.axis, eps).tolist(),
                    },
                    depends_on=(seed.id,),
                    evidence={"faces": sorted(f for i in pt.holes for f in holes[i].faces)},
                )
            )
    return feats, rejected


def _judge(R: ShapeHandle, S: ShapeHandle, tol: float) -> tuple[bool, dict[str, Any]]:
    c = compare_solids(R, S)
    dv = abs(c["volume_a_mm3"] - c["volume_b_mm3"])
    lim = tol * c["area_b_mm2"]
    c.update(volume_abs_diff_mm3=dv, volume_limit_mm3=lim)
    return c["distance_mm"] <= tol and dv <= lim, c


def _attempt(S, F, E, units, holes, tol, eps, *, recognise_base=True) -> dict[str, Any]:
    rem = removal_faces(units, holes, F, E)
    D, why = defeature(S, rem)
    out: dict[str, Any] = {"units": [u.kind for u in units], "removed_faces": len(rem)}
    if D is None:
        return {**out, "ok": False, "reason": f"defeaturing failed: {why}"}
    DF, DE = describe_solid(D) if units else (F, E)
    base, notes = None, []
    if recognise_base:
        for fn in (PP.extrusion, PP.revolution):
            base, why = fn(DF, DE, tol, same_surface)
            if base is not None:
                break
            notes.append(f"{fn.__name__}: {why}")
        if base is not None:
            try:
                B = replay(FeatureHistory((base,), base.kind, {}))
                ok, c = _judge(B, D, tol)
                if not ok:
                    notes.append(f"{base.kind} profile deviates {c['distance_mm']:.3g} mm")
                    base = None
            except ReplayError as exc:
                notes.append(f"{base.kind} replay failed: {exc}")
                base = None
    bodies = {}
    if base is None:
        base = HistoryFeature(
            "F1",
            "imported_body",
            {"file": "feature_history_F1.step", "faces": len(D.index.faces)},
            evidence={"defeatured": bool(units)},
        )
        bodies["F1"] = D
    feats, rejected = _unit_features(units, holes, F, E, DF, DE, tol, eps, 2)
    kind = {"extrude": "extrude", "revolve": "revolve"}.get(base.kind, "imported")
    hist = FeatureHistory((base, *feats), kind, {})
    out.update(base=kind, base_notes=notes, rejected=rejected)
    if base.kind == "imported_body" and not feats:
        if not units:
            return {
                **out,
                "ok": True,
                "hist": hist,
                "solid": S,
                "bodies": bodies,
                "check": {"distance_mm": 0.0, "volume_abs_diff_mm3": 0.0, "volume_rel_diff": 0.0},
                "imported_input": True,
            }
        return {**out, "ok": False, "reason": "no feature could be placed"}
    try:
        R = replay(hist, bodies, edge_tol_mm=max(1e-3, 2 * tol))
    except ReplayError as exc:
        return {**out, "ok": False, "reason": f"replay failed at {exc.feature}: {exc}"}
    ok, c = _judge(R, S, tol)
    out.update(ok=ok, hist=hist, solid=R, bodies=bodies, check=c)
    if not ok:
        out["reason"] = (
            f"replay deviates {c['distance_mm']:.3g} mm (limit {tol:.3g}), volume "
            f"{c['volume_abs_diff_mm3']:.3g} mm3 (limit {c['volume_limit_mm3']:.3g})"
        )
    return out


def _summary(a: dict[str, Any]) -> dict[str, Any]:
    keep = ("units", "removed_faces", "ok", "reason", "base", "base_notes")
    s = {k: a[k] for k in keep if k in a}
    if "check" in a:
        s["distance_mm"] = a["check"].get("distance_mm")
        s["volume_rel_diff"] = a["check"].get("volume_rel_diff")
    return s


def build_history(
    S: ShapeHandle, *, tolerance_mm: float, graph: dict[str, Any] | None = None
) -> ParametricResult:
    """The verified feature history of solid ``S`` (see the module docstring)."""
    tol = float(tolerance_mm)
    F, E = describe_solid(S)
    pts = np.vstack([e.points for e in E] + [f.point[None] for f in F])
    diag = float(np.linalg.norm(np.ptp(pts, axis=0)))
    eps = 0.1 * tol / max(diag, 1e-9)
    holes, rej_h = find_holes(F, E, tol)
    pats = find_patterns(holes, tol)
    fills, rej_f = find_fillets(F, E, holes, tol)
    in_pat = {i for p in pats for i in p.holes}
    units = [Unit("fillet", fillet=f) for f in fills]
    units += [Unit("pattern", holes=p.holes, pattern=p) for p in pats]
    units += [Unit("hole", holes=(i,)) for i in range(len(holes)) if i not in in_pat]
    rejected = rej_h + rej_f
    attempts = []
    chosen = None
    if units:
        a = _attempt(S, F, E, units, holes, tol, eps)
        attempts.append(a)
        if a["ok"]:
            chosen = a
        elif len(units) > 1:
            good = []
            for u in units:
                b = _attempt(S, F, E, [u], holes, tol, eps, recognise_base=False)
                attempts.append(b)
                if b["ok"]:
                    good.append(u)
                else:
                    rejected.append({"kind": u.kind, "reason": b.get("reason", "")})
            if good and len(good) < len(units):
                a = _attempt(S, F, E, good, holes, tol, eps)
                attempts.append(a)
                chosen = a if a["ok"] else None
        elif not a["ok"]:
            rejected.append({"kind": units[0].kind, "reason": a.get("reason", "")})
    if chosen is None:
        a = _attempt(S, F, E, [], holes, tol, eps)
        attempts.append(a)
        chosen = a if a["ok"] else None
    if chosen is None:  # the base alone did not verify: the input body as such
        a = _attempt(S, F, E, [], holes, tol, eps, recognise_base=False)
        attempts.append(a)
        chosen = a
    rejected += chosen.get("rejected", [])
    c = chosen["check"]
    ver = {
        "verified": bool(chosen["ok"]),
        "tolerance_mm": tol,
        "distance_mm": c.get("distance_mm"),
        "volume_rel_diff": c.get("volume_rel_diff"),
        "volume_abs_diff_mm3": c.get("volume_abs_diff_mm3"),
        "volume_limit_mm3": c.get("volume_limit_mm3"),
        "imported_input": bool(chosen.get("imported_input", False)),
        "method": "OpenCascade replay (prism, revolution, booleans, fillets) compared with "
        "the input solid: area samples of each, exact distance to the other "
        "(two-sided), and volume within tolerance x area",
        "attempts": [_summary(x) for x in attempts],
    }
    src = {
        "faces": len(F),
        "edges": len(E),
        "diagonal_mm": diag,
        "recognised": {"holes": len(holes), "patterns": len(pats), "fillets": len(fills)},
    }
    if graph is not None:
        kinds: dict[str, int] = {}
        for f in graph.get("features", []):
            kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
        src["design_intent"] = {
            "level": graph.get("level"),
            "features": kinds,
            "replay": (graph.get("replay") or {}).get("verified"),
        }
    h0: FeatureHistory = chosen["hist"]
    files = {"solid": "feature_history_solid.step"}
    files.update({f.id: f.params["file"] for f in h0.features if f.kind == "imported_body"})
    hist = FeatureHistory(h0.features, h0.base, ver, "mm", src, tuple(_jsonable(rejected)), files)
    return ParametricResult(hist, chosen["solid"], chosen["bodies"])


def _jsonable(items: list[dict]) -> list[dict]:
    return [
        {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()} for d in items
    ]


def write_outputs(res: ParametricResult, out_dir: Path) -> dict[str, Path]:
    """``feature_history.json``, the imported bodies and the replayed solid as STEP."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"history": out_dir / "feature_history.json"}
    paths["history"].write_text(res.history.to_json(), encoding="utf-8")
    write_step(res.solid, out_dir / res.history.files["solid"])
    paths["solid"] = out_dir / res.history.files["solid"]
    for fid, body in res.bodies.items():
        p = out_dir / res.history.files[fid]
        write_step(body, p)
        paths[fid] = p
    return paths


__all__ = [
    "ParametricResult",
    "build_history",
    "find_fillets",
    "find_holes",
    "find_patterns",
    "same_surface",
    "write_outputs",
]

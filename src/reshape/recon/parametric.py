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

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..ir.history import FeatureHistory, HistoryFeature
from ..kernel import ShapeHandle, write_step
from ..kernel.feature_geom import defeature, describe_solid
from ..kernel.history_build import ReplayError, compare_solids, replay
from . import parametric_profile as PP
from .parametric_features import (
    Hole,
    Unit,
    _snap,
    fillet_edges,
    find_fillets,
    find_holes,
    find_patterns,
    find_pockets,
    removal_faces,
    same_surface,
)

MAX_FACES = 2000  # above this (a faceted solid) the body is imported as it is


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
    """Pockets, fillets (their edges belong to the base), then holes and patterns."""
    feats: list[HistoryFeature] = []
    rejected: list[dict] = []

    def fid() -> str:
        return f"F{first + len(feats)}"

    for u in units:
        if u.pocket is None:
            continue
        pk = u.pocket
        sk = PP.face_profile(F[pk.floor], F, E, tol, same_surface)
        if sk is None:
            rejected.append(
                {
                    "kind": "pocket",
                    "faces": [pk.floor, *pk.walls],
                    "reason": "the floor's walls do not give a closed profile",
                }
            )
            continue
        feats.append(
            HistoryFeature(
                fid(),
                "pocket",
                {"depth": pk.depth, "margin": max(0.2, 0.1 * pk.depth)},
                sk,
                evidence={"faces": [pk.floor, *pk.walls]},
            )
        )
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
        if not u.holes:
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
    volumes: dict[str, float] = {}
    try:
        R = replay(hist, bodies, edge_tol_mm=max(1e-3, 2 * tol), volumes=volumes)
    except ReplayError as exc:
        return {**out, "ok": False, "reason": f"replay failed at {exc.feature}: {exc}"}
    ok, c = _judge(R, S, tol)
    out.update(ok=ok, hist=hist, solid=R, bodies=bodies, check=c, volumes=volumes)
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
    if len(S.index.faces) > MAX_FACES:
        return _imported_only(
            S,
            tol,
            f"{len(S.index.faces)} faces > {MAX_FACES} (a faceted "
            "solid): imported as it is, not parametrised",
        )
    F, E = describe_solid(S)
    pts = np.vstack([e.points for e in E] + [f.point[None] for f in F])
    diag = float(np.linalg.norm(np.ptp(pts, axis=0)))
    eps = 0.1 * tol / max(diag, 1e-9)
    holes, rej_h = find_holes(F, E, tol)
    pats = find_patterns(holes, tol)
    pockets = find_pockets(F, E, holes, tol)
    in_pocket = {f for pk in pockets for f in (pk.floor, *pk.walls)}
    fills, rej_f = find_fillets(F, E, holes, tol, exclude=in_pocket)
    in_pat = {i for p in pats for i in p.holes}
    units = [Unit("pocket", pocket=pk) for pk in pockets]
    units += [Unit("fillet", fillet=f) for f in fills]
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
            if good and chosen is None:  # combine one by one (removing all at once failed)
                acc: list[Unit] = []
                for u in good:
                    b = _attempt(S, F, E, [*acc, u], holes, tol, eps)
                    attempts.append(b)
                    if b["ok"]:
                        acc.append(u)
                        chosen = b
                    else:
                        reason = b.get("reason", "")
                        rejected.append(
                            {"kind": u.kind, "reason": f"not with the others: {reason}"}
                        )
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
        "volumes_mm3": chosen.get("volumes", {}),
        "imported_input": bool(chosen.get("imported_input", False)),
        "method": (
            "none needed: the history is the input body itself, no parametric feature"
            if chosen.get("imported_input")
            else "OpenCascade replay (prism, revolution, booleans, fillets) compared with the "
            "input solid: area samples of each, exact distance to the other (two-sided), and "
            "volume within tolerance x area"
        ),
        "attempts": [_summary(x) for x in attempts],
    }
    src = {
        "faces": len(F),
        "edges": len(E),
        "diagonal_mm": diag,
        "recognised": {
            "holes": len(holes),
            "patterns": len(pats),
            "fillets": len(fills),
            "pockets": len(pockets),
        },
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


def _imported_only(S: ShapeHandle, tol: float, reason: str) -> ParametricResult:
    base = HistoryFeature(
        "F1",
        "imported_body",
        {"file": "feature_history_F1.step", "faces": len(S.index.faces)},
        evidence={"defeatured": False},
    )
    ver = {
        "verified": True,
        "tolerance_mm": tol,
        "distance_mm": 0.0,
        "volume_rel_diff": 0.0,
        "imported_input": True,
        "attempts": [],
        "method": "none needed: the history is the input body itself, no parametric feature",
    }
    files = {"solid": "feature_history_solid.step", "F1": "feature_history_F1.step"}
    src = {"faces": len(S.index.faces), "not_parametrised": reason}
    return ParametricResult(
        FeatureHistory((base,), "imported", ver, "mm", src, (), files), S, {"F1": S}
    )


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

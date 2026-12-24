"""Parametric reconstruction: a valid B-Rep solid as an ordered, verified feature history.

Recognition (on the B-Rep, ``kernel.feature_geom``):

- **holes**: concave cylinders covering the full circle, each end either open (the adjacent
  faces face away from the hole) or a flat bottom (a plane across the axis facing into the
  hole); through (both ends open) or blind (one flat bottom). Equal holes whose entries lie on
  a circle with equal angular steps form a **circular pattern**.
- **fillets**: chains of connected cylinders and tori with tangent edges towards two other
  faces, with the spheres that blend their corners (``parametric_fillets``). The sharp edge a
  fillet replaces is the edge of the defeatured solid between the two neighbouring surfaces.
- These and **pockets** are taken off the solid (``BRepAlgoAPI_Defeaturing``) in rounds, until
  nothing more is found (``parametric_rounds``).
- **base**: what is left is an **extrusion** (two parallel planar caps, every other face a plane
  or cylinder parallel to the direction: the profile is the start cap's wires, each edge replaced
  by the exact trace of its side surface, corners where neighbouring traces meet) or a
  **revolution** (every face a surface of revolution about one axis: the profile is the meridian
  chain of the faces, closed along the axis), else the imported (defeatured) body.

Verification: the history is replayed with OpenCascade (``kernel.history_build``) and compared
with the input solid: two-sided sampled distance within the tolerance and volume within
``tolerance * area``. Attempts, in order: the native base with every feature; the imported
defeatured body with every feature, then with those of fewer rounds; the imported input body
(always exact). Only a replay that passed is reported ``verified``; what is no feature of the
history is listed in ``rejected``.

There is always a result: a candidate that raises, in the kernel or anywhere else, is one that
failed, and once the time budget is spent nothing new is looked for: what was found until then is
verified, the imported input body if there is nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..ir.history import FeatureHistory, HistoryFeature
from ..kernel import ShapeHandle, write_step
from ..kernel.feature_geom import describe_solid
from ..kernel.guard import tried
from ..kernel.history_build import ReplayError, replay
from . import parametric_profile as PP
from .parametric_check import deviation, edge_tolerance, judge, rebuilt
from .parametric_features import find_holes, find_patterns, same_surface
from .parametric_fillets import find_fillets
from .parametric_freeform import closed_by_surface
from .parametric_rounds import Round, take_rounds
from .workclock import Deadline

MAX_FACES = 2000  # above this (a faceted solid) the body is imported as it is
SAME_SHARE = 0.2  # of the tolerance: two side faces are one where the tolerance itself is too much
SIZE_SHARE = 0.01  # of the part's size: a larger tolerance would make one of what is two
BUDGET_S = 60.0  # seconds after which nothing new is looked for
TURNED_FEATURES = 3  # so many on a cylinder, all about its axis: a turned part, not a disc


# -- assembly and verification ---------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ParametricResult:
    history: FeatureHistory
    solid: ShapeHandle  # the replayed history (the input itself when only imported)
    bodies: dict[str, ShapeHandle]  # imported bodies by feature id


def _base_of(
    D: ShapeHandle, tol: float, turned: bool
) -> tuple[tuple[HistoryFeature, ...], list[str]]:
    """The base features of ``D`` (none: no native base) and why others are none. Neighbouring
    side faces on one surface within the tolerance are one profile element; where that profile
    deviates, they are so within ``SAME_SHARE`` of it. A plain cylinder is an extrusion, that of
    a ``turned`` part a revolution."""

    def strictly(f, g, within: float) -> bool:
        return same_surface(f, g, SAME_SHARE * within)

    F, E = describe_solid(D)
    notes: list[str] = []
    ways = [(PP.extrusion, same_surface), (PP.extrusion, strictly), (PP.revolution, same_surface)]
    for recognise, same in ways[::-1] if turned else ways:
        name = recognise.__name__
        if same is strictly and not (notes and "deviates" in notes[-1]):
            continue
        got, why = tried("history_base", recognise, F, E, tol, same)
        if got is not None:
            base, why = got
            if base is not None:
                body, why = tried("history_base", rebuilt, (base,), None, tol)
                if body is not None:
                    why, failure = tried("history_base", deviation, body, D, tol)
                    if why == "":
                        return (base,), notes
                    why = why or failure
        notes.append(f"{name}: {why}")
    return (), notes


def _imported(D: ShapeHandle, defeatured: bool) -> HistoryFeature:
    return HistoryFeature(
        "F1",
        "imported_body",
        {"file": "feature_history_F1.step", "faces": len(D.index.faces)},
        evidence={"defeatured": defeatured},
    )


def _input_itself(S: ShapeHandle) -> dict[str, Any]:
    """The last resort: nothing can fail in it."""
    return {
        "units": [],
        "ok": True,
        "base": "imported",
        "hist": FeatureHistory((_imported(S, False),), "imported", {}),
        "solid": S,
        "bodies": {"F1": S},
        "check": {"distance_mm": 0.0, "volume_abs_diff_mm3": 0.0, "volume_rel_diff": 0.0},
        "imported_input": True,
    }


def _assembled(
    base: tuple[HistoryFeature, ...], rounds: list[Round]
) -> tuple[HistoryFeature, ...]:
    """The base, then the features of the last round to those of the first, numbered from F1."""
    out: list[HistoryFeature] = []
    for part in (base, *(r.features for r in reversed(rounds))):
        name: dict[str, str] = {}
        for f in part:
            name[f.id] = f"F{len(out) + 1}"
            params = dict(f.params)
            if "seed" in params:
                params["seed"] = name[params["seed"]]
            needs = tuple(name[i] for i in f.depends_on)
            out.append(replace(f, id=name[f.id], params=params, depends_on=needs))
    return tuple(out)


def _attempt(
    S: ShapeHandle, base: tuple[HistoryFeature, ...], left: ShapeHandle, rounds: list[Round],
    tol: float,
) -> dict[str, Any]:  # fmt: skip
    """The whole history on ``base``, or on ``left`` as an imported body, replayed and judged."""
    kind = base[0].kind if base else "imported"
    out: dict[str, Any] = {
        "units": [u for r in rounds for u in r.units],
        "removed_faces": sum(r.removed_faces for r in rounds),
        "base": kind,
    }
    bodies = {} if base else {"F1": left}
    features = _assembled(base or (_imported(left, True),), rounds)
    hist = FeatureHistory(features, kind, {})
    volumes: dict[str, float] = {}
    try:
        R = replay(hist, bodies, edge_tol_mm=edge_tolerance(tol), volumes=volumes)
    except ReplayError as exc:
        return {**out, "ok": False, "reason": f"replay failed at {exc}"}
    ok, c = judge(R, S, tol)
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
    S: ShapeHandle,
    *,
    tolerance_mm: float,
    graph: dict[str, Any] | None = None,
    budget_s: float = BUDGET_S,
) -> ParametricResult:
    """The verified feature history of solid ``S`` (see the module docstring); nothing new is
    looked for after ``budget_s`` seconds."""
    tol = float(tolerance_mm)
    if len(S.index.faces) > MAX_FACES:
        return _imported_only(
            S,
            tol,
            f"{len(S.index.faces)} faces > {MAX_FACES} (a faceted "
            "solid): imported as it is, not parametrised",
        )
    clock = Deadline.after(budget_s)

    def build(solid: ShapeHandle) -> ParametricResult:
        closed, _ = tried("freeform_cap", closed_by_surface, solid, tol, build)
        return closed or _recognised(solid, tol, graph, clock)

    found, why = tried("feature_history", build, S)
    if found is None:
        return _imported_only(S, tol, f"the recognition failed ({why}): imported as it is")
    return found


def _recognised(
    S: ShapeHandle, tol: float, graph: dict[str, Any] | None, clock: Deadline
) -> ParametricResult:
    F, E = describe_solid(S)
    pts = np.vstack([e.points for e in E] + [f.point[None] for f in F])
    diag = float(np.linalg.norm(np.ptp(pts, axis=0)))
    left_out: list[str] = []  # what was not begun because the time was up

    def late(what: str) -> bool:
        over = clock.over()
        if over and what not in left_out:
            left_out.append(what)
        return over

    near = min(tol, SIZE_SHARE * diag)
    rounds, rejected = take_rounds(S, near, 0.1 * near / max(diag, 1e-9), late)
    bodies = [S, *(r.after for r in rounds)]
    turned = sum(len(r.features) for r in rounds) >= TURNED_FEATURES and PP.is_turned(F, near)
    # the base: of the body with everything taken off, or of one with less
    base: tuple[HistoryFeature, ...] = ()
    notes: list[str] = []
    used = len(rounds)
    for k in range(len(rounds), -1, -1):
        if late("the base"):
            break
        got, why = tried("history_base", _base_of, bodies[k], near, turned)
        base, found = got if got is not None else ((), [why])
        notes = notes or found
        if base:
            used = k
            break
    attempts: list[dict[str, Any]] = []

    def verified(base: tuple[HistoryFeature, ...], k: int) -> bool:
        a, why = tried("history_attempt", _attempt, S, base, bodies[k], rounds[:k], tol)
        if a is None:
            a = {"units": [u for r in rounds[:k] for u in r.units], "ok": False, "reason": why}
        attempts.append({**a, "base_notes": notes})
        return a["ok"]

    if not (base and verified(base, used)):
        for k in range(len(rounds), 0, -1):
            if verified((), k) or late("the features of fewer rounds"):
                break
    chosen = attempts[-1] if attempts and attempts[-1]["ok"] else None
    if chosen is None:  # the input body as such
        chosen = {**_input_itself(S), "base_notes": notes}
        attempts.append(chosen)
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
    if left_out:
        ver["out_of_time"] = left_out  # what may have given a better history
    src = {"faces": len(F), "edges": len(E), "diagonal_mm": diag, "recognised": _count(rounds)}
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


def _count(rounds: list[Round]) -> dict[str, int]:
    """How many of each were taken off the input (the holes of a pattern counted one by one)."""
    out = dict.fromkeys(("holes", "patterns", "fillets", "pockets"), 0)
    for f in (f for r in rounds for f in r.features):
        if f.kind == "pattern_circular":
            out["patterns"] += 1
            out["holes"] += int(f.params["count"]) - 1
        else:
            out[f"{f.kind}s"] += 1
    return out


def _imported_only(S: ShapeHandle, tol: float, reason: str) -> ParametricResult:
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
        FeatureHistory((_imported(S, False),), "imported", ver, "mm", src, (), files), S, {"F1": S}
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

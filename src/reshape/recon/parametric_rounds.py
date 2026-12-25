"""Features taken off a solid in rounds.

One round removes every hole, circular pattern, pocket and fillet that is recognised on the
present body (``BRepAlgoAPI_Defeaturing``). What they hid shows in the next one: the larger fillet
a small one ran along, a hole with a rounded rim, a pocket whose edges were rounded. A round
counts when its features, put on what is left, give the body again (``parametric_check``). Where
all of them together do not, the fillets are left to a round of their own, and of the others
halves are tried, down to the single feature that is in the way.

The history makes them in the opposite order: the base, the features of the last round, and those
of the first round at the end.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..ir.history import HistoryFeature
from ..kernel import ShapeHandle
from ..kernel.feature_geom import defeature, describe_solid
from ..kernel.guard import tried
from ..kernel.history_build import ReplayError
from ..kernel.soundings import met_along
from . import parametric_profile as PP
from .parametric_check import deviation, rebuilt
from .parametric_cuts import cut_margin
from .parametric_features import (
    Hole,
    Unit,
    _snap,
    find_holes,
    find_patterns,
    find_pockets,
    in_runs,
    removal_faces,
    same_surface,
)
from .parametric_fillets import WAITS, fillet_edges, find_fillets
from .parametric_frame import across, clean_direction, clean_point
from .parametric_sizes import middle, one_size_mm

MAX_ROUNDS = 6
TRIES = 2  # a feature that could not be removed gets another chance on another body
AROUND = 8  # lines along a hole
NEAR_WALL = 0.45  # of its diameter: so far they are from its axis
SLIGHT = 1e-6  # of its length: they begin and end so far inside


@dataclass(frozen=True, slots=True)
class Round:
    after: ShapeHandle  # the body without the features of this round
    features: tuple[HistoryFeature, ...]  # in the order they are made, numbered from R1
    units: tuple[str, ...]  # the kinds of what was recognised
    removed_faces: int


@dataclass(frozen=True, slots=True)
class _Look:
    """What is recognised on a body."""

    F: list
    E: list
    holes: list[Hole]
    units: list[Unit]
    others: list[dict]  # what is no feature, with the reason
    waiting: bool  # something has to wait for a fillet of this round
    same: float  # sizes this close are one (``one_size_mm``)


@dataclass(frozen=True, slots=True)
class _Refused:
    """The features that could not be removed, by kind, size and place."""

    records: dict[tuple, dict] = field(default_factory=dict)  # with the last reason
    here: set[tuple] = field(default_factory=set)  # on the present body
    tries: Counter = field(default_factory=Counter)

    def add(self, u: Unit, look: _Look, why: str) -> None:
        key = _key(u, look)
        record = {"kind": u.kind, "faces": list(_faces(u, look.holes)), "reason": why}
        if u.fillet is not None:
            record["radius"] = u.fillet.radius
        self.records[key] = record
        self.here.add(key)
        self.tries[key] += 1

    def on_another_body(self, taken: list[Unit], look: _Look) -> None:
        self.here.clear()
        for u in taken:
            self.records.pop(_key(u, look), None)

    def out(self, key: tuple) -> bool:
        return key in self.here or self.tries[key] >= TRIES


def _faces(u: Unit, holes: list[Hole]) -> tuple[int, ...]:
    if u.fillet is not None:
        return u.fillet.faces
    if u.pocket is not None:
        return (u.pocket.floor, *u.pocket.walls)
    return tuple(sorted(f for i in u.holes for f in holes[i].faces))


def _key(u: Unit, look: _Look) -> tuple:
    if u.fillet is not None:
        at, size = look.F[u.fillet.faces[0]].frame["O"], u.fillet.radius
    elif u.pocket is not None:
        at, size = look.F[u.pocket.floor].frame["O"], u.pocket.depth
    else:
        at, size = look.holes[u.holes[0]].entry, look.holes[u.holes[0]].diameter
    return (u.kind, round(size, 3), *(round(float(x), 2) + 0.0 for x in at))


def _is_empty(body: ShapeHandle, h: Hole) -> bool:
    """Do no lines along a hole, in its middle and all around, meet anything of the body?"""
    x = across(h.direction)
    y, off = np.cross(h.direction, x), NEAR_WALL * h.diameter
    turns = np.linspace(0.0, 2.0 * math.pi, AROUND, endpoint=False)
    around = [h.entry + off * (math.cos(w) * x + math.sin(w) * y) for w in turns]
    slight = SLIGHT * h.depth
    return not met_along(body, [h.entry, *around], h.direction, slight, h.depth - slight)


def _look(body: ShapeHandle, tol: float, refused: _Refused, same: float | None) -> _Look:
    """``same``: as the whole part told it; ``None``: this is the whole part."""
    F, E = describe_solid(body)
    same = one_size_mm(F, tol) if same is None else same
    holes, others = find_holes(F, E, tol, lambda h: _is_empty(body, h))
    pockets = find_pockets(F, E, holes, tol)
    skip = {f for h in holes for f in h.faces}
    skip |= {f for pk in pockets for f in (pk.floor, *pk.walls)}
    look = _Look(F, E, holes, [], others, False, same)
    while True:
        fillets, not_yet = find_fillets(F, E, tol, same, skip)
        out = [f for f in fillets if refused.out(_key(Unit("fillet", fillet=f), look))]
        if not out:
            break
        skip |= {i for f in out for i in f.faces}  # a face like others from now on
    rails = {g for fl in fillets for _, *beside in fl.rails for g in beside}
    ready = [h for h in holes if rails.isdisjoint(h.faces)]  # else its rim is rounded
    pats = find_patterns(ready, tol, same)
    in_pat = {i for p in pats for i in p.holes}
    drilled = [Unit("pattern", holes=p.holes, pattern=p) for p in pats]
    drilled += [Unit("hole", holes=(i,)) for i in range(len(ready)) if i not in in_pat]
    units = [Unit("pocket", pocket=pk) for pk in pockets]
    units += [Unit("fillet", fillet=f) for f in fillets]
    units += in_runs(drilled, ready, tol)
    waiting = len(ready) < len(holes) or any(r["reason"] == WAITS for r in not_yet)
    look = _Look(F, E, ready, units, others + not_yet, waiting, same)
    units[:] = [u for u in units if not refused.out(_key(u, look))]
    return look


# -- the features of a round -----------------------------------------------------------------
def hole_params(h: Hole, eps: float) -> dict[str, Any]:
    return {
        "diameter": h.diameter,
        "depth": h.depth,
        "through": h.through,
        "entry": clean_point(h.entry).tolist(),
        "direction": clean_direction(_snap(h.direction, eps)).tolist(),
        "margin": cut_margin(h.diameter),  # this and the next are looked at again in the end
        "through_all": False,
    }


def _pocket_features(look: _Look, units: list[Unit], tol: float) -> list[tuple] | str:
    out = []
    for u in units:
        pk = u.pocket
        sketch = PP.face_profile(look.F[pk.floor], look.F, look.E, tol, same_surface,
                                 outer_only=True)  # fmt: skip
        if sketch is None:
            return "the floor's walls do not give a closed profile"
        out.append(("pocket", {"depth": pk.depth, "margin": max(0.2, 0.1 * pk.depth)}, sketch,
                    (pk.floor, *pk.walls)))  # fmt: skip
    return out


def _fillet_features(
    look: _Look, units: list[Unit], D: ShapeHandle, tol: float, within: float
) -> list[tuple] | str:
    """One feature for all fillets whose radii agree ``within`` this: one radius drives them."""
    if not units:
        return []
    DF, DE = describe_solid(D)
    groups: list[list] = []
    for fl in sorted((u.fillet for u in units), key=lambda f: f.radius):
        if groups and fl.radius - groups[-1][0].radius <= within:
            groups[-1].append(fl)
        else:
            groups.append([fl])
    out = []
    for group in groups:
        edges: list[dict] = []
        for fl in group:
            found = fillet_edges(fl, look.F, look.E, DF, DE, tol)
            if found is None:
                return "sharp edge not found on the defeatured solid"
            edges += found
        r = middle(fl.radius for fl in group for _ in fl.faces)
        faces = tuple(sorted(f for fl in group for f in fl.faces))
        out.append(("fillet", {"radius": r, "edges": edges}, None, faces))
    return out


def _hole_features(look: _Look, units: list[Unit], eps: float) -> list[tuple]:
    out: list[tuple] = []
    for u in units:
        h = look.holes[u.holes[0]]
        out.append(("hole", hole_params(h, eps), None, h.faces))
        if u.pattern is not None:
            pt = u.pattern
            turned = {
                "count": len(pt.holes),
                "angle_step_deg": pt.step_deg,
                "axis_point": clean_point(pt.center).tolist(),
                "axis_direction": clean_direction(_snap(pt.axis, eps)).tolist(),
            }
            faces = tuple(sorted(f for i in pt.holes for f in look.holes[i].faces))
            out.append(("pattern_circular", turned, None, faces))
    return out


def _numbered(items: list[tuple], first_round: bool) -> tuple[HistoryFeature, ...]:
    """The features with their ids; ``faces`` are those of the input solid, so only the first
    round can name them."""
    out: list[HistoryFeature] = []
    for kind, params, sketch, faces in items:
        needs: tuple[str, ...] = ()
        if kind == "pattern_circular":
            needs = (out[-1].id,)
            params = {"seed": out[-1].id, **params}
        evidence = {"faces": list(faces)} if first_round else {}
        out.append(HistoryFeature(f"R{len(out) + 1}", kind, params, sketch, needs, evidence))
    return tuple(out)


def _taken_off(
    body: ShapeHandle, look: _Look, units: list[Unit], tol: float, eps: float, first_round: bool
) -> tuple[Round | None, str]:
    """The body without ``units`` and the features that give it back, or why not."""
    faces = removal_faces(units, look.holes, look.F, look.E)
    D, why = defeature(body, faces)
    if D is None:
        return None, f"defeaturing failed: {why}"
    of = {kind: [u for u in units if getattr(u, kind)] for kind in ("pocket", "fillet", "holes")}
    pockets = _pocket_features(look, of["pocket"], tol)
    if isinstance(pockets, str):
        return None, pockets
    radii = [u.fillet.radius for u in of["fillet"]]
    for within in (look.same, 0.0) if len(set(radii)) > 1 else (look.same,):
        fillets = _fillet_features(look, of["fillet"], D, tol, within)
        if isinstance(fillets, str):
            return None, fillets
        items = [*pockets, *fillets, *_hole_features(look, of["holes"], eps)]
        features = _numbered(items, first_round)
        try:
            why = deviation(rebuilt(features, D, tol), body, tol)
        except ReplayError as exc:
            why = f"replay failed at {exc}"
        if not why:
            return Round(D, features, tuple(u.kind for u in units), len(faces)), ""
    return None, why


# -- rounds ----------------------------------------------------------------------------------
def _best_round(
    units: list[Unit], trial: Callable[[list[Unit]], Round | None], late: Callable[[str], bool]
) -> tuple[list[Unit], Round | None]:
    """All ``units`` if they go together, else as many as go without the fillets, which are what
    fails most; the fillets when there is nothing else."""
    got = trial(units)
    if got is not None:
        return units, got
    for part in ([u for u in units if u.fillet is None], [u for u in units if u.fillet]):
        if part:
            kept, best = _most(part, trial, late, failed=len(part) == len(units))
            if best is not None:
                return kept, best
    return [], None


def _most(
    units: list[Unit], trial: Callable[[list[Unit]], Round | None], late: Callable[[str], bool],
    failed: bool = False,
) -> tuple[list[Unit], Round | None]:  # fmt: skip
    """As many of ``units`` as go together: all, unless that is known to have ``failed``, else
    what each half gives, joined."""
    if late("the features one by one"):
        return [], None
    got = None if failed else trial(units)
    if got is not None or len(units) == 1:
        return (units if got is not None else []), got
    half = len(units) // 2
    (kept, best), (more, other) = (
        _most(part, trial, late) for part in (units[:half], units[half:])
    )
    if not kept or not more:
        return (kept, best) if kept else (more, other)
    if len(kept) + len(more) < len(units):
        both = trial([*kept, *more])
        if both is not None:
            return [*kept, *more], both
    for u in more:  # each half works, not both: one after the other
        if late("the features one after the other"):
            break
        got = trial([*kept, u])
        if got is not None:
            kept, best = [*kept, u], got
    return kept, best


def take_rounds(
    S: ShapeHandle, tol: float, eps: float, late: Callable[[str], bool]
) -> tuple[list[Round], list[dict]]:
    """The rounds of features taken off ``S``, and what was recognised but is no feature of the
    history. ``late`` says that the time is up, and is told what is not begun then."""
    rounds: list[Round] = []
    refused = _Refused()
    body, look = S, None
    while len(rounds) < MAX_ROUNDS and not late("the features"):
        look = _look(body, tol, refused, None if look is None else look.same)
        if not look.units:
            break

        def trial(units: list[Unit], body=body, look=look) -> Round | None:
            got, why = tried("history_round", _taken_off, body, look, units, tol, eps, not rounds)
            taken, why = got if got is not None else (None, why)
            if taken is None and len(units) == 1:
                refused.add(units[0], look, why)
            return taken

        kept, best = _best_round(look.units, trial, late)
        if best is not None:
            rounds.append(best)
            body = best.after
            refused.on_another_body(kept, look)
        elif not look.waiting:
            break
    return rounds, [*(look.others if look is not None else []), *refused.records.values()]


__all__ = ["Round", "hole_params", "take_rounds"]

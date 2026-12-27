"""The saved part, opened again by a fresh CAD process and judged from the start (report 43,
sections 23 to 25).

Nothing that the search found is believed here. The part has to update without an edit and without a
fault, to hold the history it had with the edits asked for and no others, to lie within the target
of the cold shape both ways at fresh places, in the CAD system and once more in OpenCascade after a
STEP export, and its numbers are tried one by one against the original part."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..kernel import BRepDistance, read_step, topology_signature
from ..kernel.facepoints import solid_points
from ..validation.strict import evaluate_strict
from . import perturb
from .controls import Control, Policy, protected_keys
from .gates import closeness
from .levels import bound
from .preserve import changes, count_kept, failures
from .records import NativeHistory
from .targets import Target
from .workpart import Session

FRESH = 101  # the seed of the points that no search has seen
OWN_POINTS = 3000  # for OpenCascade's own comparison
CRITERIA = ("S1", "S2", "S3", "S4", "S5")
LOST = ("masked", "partly masked", "changed", "refused")  # what a protected number must not become


@dataclass(frozen=True, slots=True, eq=False)
class Before:
    """What is known of the original part: its ``history``; ``groups``: its faces for each face of
    the reference; ``drivers``: the numbers that could be edited, with the steps they were tried
    with, and what the part ``answers``; ``points``: where its faces are watched. ``sheets``: its
    open bodies; the surfaces of replaced faces are not counted by a session."""

    history: NativeHistory
    groups: list[tuple[str, ...]]
    drivers: list[Control] = field(default_factory=list)
    step: dict[str, float] = field(default_factory=dict)
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    of: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    watched: tuple[str, ...] = ()
    answers: dict[str, perturb.Response] = field(default_factory=dict)
    noise: float = 0.0
    sheets: int = 0  # open bodies
    locked: tuple[str, ...] = ()  # names of numbers that nobody can edit and nothing tries


def kinds(back, target: Target) -> tuple[tuple[str, ...], list[str]]:
    """The kinds of the faces of the solid read back, as they are compared with the hot reference,
    and those that are of another kind. That is allowed where the cold shape has left the kind as
    well: a cylinder that is a cone now counts as the cylinder only if it is none there either."""
    hot, cold = target.reference.index.surface_types, target.shape.index.surface_types
    was = Counter(zip(hot, topology_signature(target.reference).face_wires, strict=True))
    now = list(zip(back.index.surface_types, topology_signature(back).face_wires, strict=True))
    free = Counter(h for h, c in zip(hot, cold, strict=True) if h != c)
    lost, new = was - Counter(now), Counter(now) - was
    out, said = [kind for kind, _ in now], []
    for (kind, wires), n in lost.items():
        for _ in range(min(n, free[kind])):
            other = next((k for k, w in new if w == wires and new[k, w]), None)
            if other is None:
                break
            new[other, wires] -= 1
            at = next(i for i, one in enumerate(now) if one == (other, wires) and out[i] == other)
            out[at] = kind
            free[kind] -= 1
            said.append(f"{kind} -> {other}")
    return tuple(out), said


def _strict(back, target: Target, patched: set[int]) -> dict[str, Any]:
    """The strict criteria on the solid read back from STEP. S5 compares its faces and edges with
    those of the hot reference; with a replaced face only their numbers are compared, for that face
    may be of another kind."""
    criteria = CRITERIA[:-1] if patched else CRITERIA
    types, others = kinds(back, target)
    report = evaluate_strict(back, target.reference, criteria=criteria, ordered_topology=False,
                             surface_types=types)  # fmt: skip
    counts = [topology_signature(h).counts for h in (back, target.reference)]
    return {**report.to_dict(), "counts": counts[0], "counts_of_the_reference": counts[1],
            "other_kinds": others}  # fmt: skip


def _both_ways(back, target: Target, limit_mm: float) -> dict[str, Any]:
    """The largest distances between the part and the cold solid by OpenCascade alone."""
    out = {}
    for name, a, b in (("part_to_cold_shape", back, target.shape),
                       ("cold_shape_to_part", target.shape, back)):  # fmt: skip
        on = solid_points(a, OWN_POINTS, least=8, seed=FRESH + 1).all
        d = BRepDistance(b).distance(on).distance
        out[name] = {"points": len(on), "max_mm": float(d.max()),
                     "p99_mm": float(np.quantile(d, 0.99))}  # fmt: skip
    judged = target.nodes[target.node_miss <= limit_mm]
    if len(judged):
        some = judged[np.linspace(0, len(judged) - 1, min(len(judged), OWN_POINTS)).astype(int)]
        d = BRepDistance(back).distance(some).distance
        out["nodes_to_part"] = {"points": len(some), "max_mm": float(d.max())}
    return out


def _drivers(session: Session, before: Before, after: NativeHistory,
             groups: Sequence[Sequence[str]],
             over: Callable[[], bool]) -> dict[str, Any]:  # fmt: skip
    """Whether every number still does what it did."""
    if not before.drivers:
        return perturb.summary([], 0)
    places = perturb.watch(session, before.points, before.of, groups, before.watched)
    there = [c for c in before.drivers if c.of in after.number
             and after.number[c.of].literal is not None]  # fmt: skip
    now = {c.of: after.number[c.of].literal for c in there}
    got = perturb.respond(session, places, there, now, before.step, over)
    noise = max(before.noise, places.noise)
    return perturb.summary([perturb.judge(c, before.step[c.of], before.answers.get(c.of),
                                          got.get(c.of), before.of, noise)
                            for c in before.drivers], len(before.drivers))  # fmt: skip


def verify(session: Session, target: Target, before: Before,
           log: Sequence[Sequence[Mapping[str, Any]]], policy: Policy, patched: set[int],
           folder: Path, say: Callable[[str], None] = lambda text: None,
           over: Callable[[], bool] = lambda: False) -> dict[str, Any]:  # fmt: skip
    """Judge the part that ``session`` was started on. ``ok``: nothing speaks against it; ``wrong``:
    what does; ``remarks``: what the user should know; ``history_after``: its record."""
    wrong: list[str] = []
    remarks: list[str] = []
    out: dict[str, Any] = {"ok": False, "wrong": wrong, "remarks": remarks}
    say("opening the saved part in a fresh session")
    opened = session.open()
    if opened.get("drift"):
        wrong.append(f"the saved part changes when it is updated: other {opened['drift']}")
    wrong += [f"the saved part has an error: {e}" for e in opened.get("errors", ())]

    say("comparing the feature history")
    after = NativeHistory.from_dict(session.history())
    kept = count_kept(before.history, after)
    wrong += failures(before.history, after, log, policy)
    out["kept"] = [k.to_dict() for k in kept]
    remarks += [f"the solver sees another freedom in the sketch {name}"
                for k in kept if k.kind == "sketch freedom" for name in k.lost]  # fmt: skip
    out["numbers"] = changes(before.history, after)
    out["added_features"] = [f.title for f in after.steps if f.key not in before.history.feature]
    out["history_after"] = after.to_dict()

    say("checking the solid")
    checked = session.check()
    solids = len(target.reference.index.solids)
    if checked["solids"] != solids:
        wrong.append(f"the part has {checked['solids']} solids, the reference has {solids}")
    if checked["sheets"] != before.sheets:
        wrong.append(f"the part has {checked['sheets']} open bodies of its own, it had "
                     f"{before.sheets}")  # fmt: skip
    wrong += [f"a fault of the solid: {f}" for f in checked["faults"]]
    out["check"] = checked

    say("measuring against the cold shape")
    near = closeness(session, target, policy.target_mm, seed=FRESH)
    out["distance"] = near.to_dict()
    if not near.ok:
        wrong.append(f"the part is up to {near.worst:.4f} mm from the cold shape, "
                     f"{policy.target_mm:g} mm are allowed")  # fmt: skip
    on = solid_points(target.shape, 1500, least=8, seed=FRESH + 2)
    groups, _, _ = bound(session, on.points, on.normals, on.faces, target.n_faces)
    other = [f for f in range(target.n_faces) if f not in patched
             and not set(groups[f]) & set(before.groups[f])]  # fmt: skip
    out["faces_with_another_origin"] = other
    if other:
        wrong.append("faces of the part have changed places: "
                     + ", ".join(f"face {f}" for f in other[:10]))  # fmt: skip

    say("reading a STEP export back")
    step = session.write_step("part_back.step")
    kept_step = folder / "part.step"
    kept_step.write_bytes(Path(step).read_bytes())
    back = read_step(kept_step).handle
    out["strict"] = _strict(back, target, patched)
    if out["strict"]["counts"] != out["strict"]["counts_of_the_reference"]:
        remarks.append("the exported solid has other numbers of faces, edges or vertices than the "
                       "reference")  # fmt: skip
    remarks += [f"a face is of another kind than in the hot part, as in the cold shape: {k}"
                for k in out["strict"]["other_kinds"]]  # fmt: skip
    wrong += [f"the exported solid fails {c['id']}: {c['name']}" for c in out["strict"]["criteria"]
              if c["status"] == "fail"]  # fmt: skip
    remarks += [f"{c['id']} of the exported solid could not be decided"
                for c in out["strict"]["criteria"] if c["status"] not in ("pass", "fail")]
    out["distance_by_opencascade"] = own = _both_ways(back, target, policy.target_mm)
    worst = max(row["max_mm"] for row in own.values())
    if worst > policy.target_mm:
        wrong.append(f"OpenCascade finds the exported part {worst:.4f} mm from the cold shape")

    say("trying every number")
    out["drivers"] = tried = _drivers(session, before, after, groups, over)
    guarded = protected_keys(before.history, policy.protected)[0]
    names = {before.history.number[k].name for k in guarded}
    wrong += [f"the protected number {d['name']} does not do what it did: "
              f"{perturb.CLASSES[d['result']]}"
              for d in tried["drivers"] if d["name"] in names and d["result"] in LOST]  # fmt: skip
    for name in ("masked", "partly masked", "changed", "refused", "untested"):
        if own := [d["name"] for d in tried["drivers"] if d["result"] == name]:
            remarks.append(f"{perturb.CLASSES[name]}: {', '.join(own)}")
    if before.locked:
        gone = "; a replaced face no longer follows them" if patched else ""
        remarks.append(f"locked, so neither edited nor tried{gone}: {', '.join(before.locked)}")
    out["ok"] = not wrong
    return out


__all__ = ["Before", "kinds", "verify"]

"""The levels of editing on one open part (report 43, sections 19, 20 and 29).

Level 1 changes numbers, level 2 also definitions of features in place; ``singles`` replaces single
faces, ``climb`` decides what is tried in which order. A level keeps its batch only when it brings
the part closer. None of them decides that the part is good: ``gates`` and ``verify`` do."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..kernel.facepoints import solid_points
from .bench import Bench, places_of
from .blocks import Block, Model, blocks_for, choose
from .controls import Control, Policy, free_numbers, protected_values, reaching
from .fit import certified, misfits
from .gates import Closeness, closeness
from .probing import slopes
from .records import NativeHistory
from .search import Found, Search, least_possible
from .targets import Target, anchors_of
from .witness import FaceWitness, face_witness, told_apart
from .workpart import Session, WorkPart

LINKED = 0.05  # of the points of a face: a part's face that has fewer of them is a neighbour
CLOSER_MM = 0.005  # a level has to bring the largest miss down by so much, or finish a face
NAMES = {1: "numbers", 2: "definitions", 3: "single faces"}


def bound(session: Session, points: np.ndarray, normals: np.ndarray, of: np.ndarray, n: int,
          ) -> tuple[list[tuple[str, ...]], np.ndarray, np.ndarray]:  # fmt: skip
    """Which faces of the part have the place of every face of the reference, with the distance and
    the agreement of the normals at every point."""
    got = session.bind(np.hstack([points, normals]).astype(float).tobytes())
    rows, keys = np.frombuffer(got["rows"], float).reshape(-1, 3), got["keys"]
    out = []
    for f in range(n):
        own = rows[of == f, 0].astype(int)
        own, count = np.unique(own[own >= 0], return_counts=True)
        many = count >= max(1.0, LINKED * max(count.sum(), 1))
        out.append(tuple(sorted(keys[k] for k in own[many])))
    return out, rows[:, 1], rows[:, 2]


@dataclass(frozen=True, slots=True)
class State:
    """The part after ``n`` kept batches."""

    n: int
    history: NativeHistory
    groups: list[tuple[str, ...]]
    faces: dict[str, Mapping[str, Any]]
    patches: tuple[dict[str, Any], ...] = ()


class Levels:
    """``groups``: for each face of the reference the keys of the part's faces that have its
    place; ``faces``: what the session says of the part's faces; ``folder``: for surfaces."""

    def __init__(self, work: WorkPart, target: Target, policy: Policy, history: NativeHistory,
                 groups: Sequence[tuple[str, ...]], faces: Sequence[Mapping[str, Any]],
                 folder: Path, say: Callable[[str], None] = lambda text: None) -> None:  # fmt: skip
        self.work, self.target, self.policy = work, target, policy
        self.folder, self.say = folder, say
        self.now = self.start = State(0, history, list(groups), {f["key"]: f for f in faces})
        self.held = protected_values(history, policy)
        self.anchors = anchors_of(target, policy.target_mm, seed=policy.seed)
        self.bench = Bench(work, self.anchors, self.now.groups, places_of(history, faces), policy,
                           self.held)  # fmt: skip
        self.kinds = target.reference.index.surface_types
        self.witnesses = self._look()
        self.still: dict[str, str] = {}  # definitions that are not free, and why
        self.short: list[int] = []  # the faces that the last level cannot serve with the others
        self.bound_mm = 0.0  # what the linear model of the last level cannot do without
        self.left = self.misses(), self.short  # of the last attempt that was finished
        self.seed = policy.seed

    @property
    def patched(self) -> set[int]:
        return {p["face"] for p in self.now.patches}

    # -- the state of the part --
    def keep(self, history: NativeHistory, groups=None, faces=None, patches=()) -> None:
        """What the part is after a batch that was kept."""
        s = self.now
        self.now = State(len(self.work.log), history, groups or s.groups, faces or s.faces,
                         (*s.patches, *patches))  # fmt: skip

    def restore(self, state: State) -> None:
        """The part as it was then, held to all places known now."""
        if len(self.work.log) != state.n:
            self.work.back_to(state.n)
        self.now = state
        self.bench.rebind(state.groups, places_of(state.history, list(state.faces.values())),
                          self.anchors)  # fmt: skip

    # -- where the part is --
    def near(self) -> dict[str, float]:
        now = self.bench.now
        return {"largest_mm": now.worst, "rms_mm": now.rms}

    def misses(self) -> np.ndarray:
        """The largest miss of the anchors of every face, mm; without limit where one is lost."""
        return self._by_face(self.bench.now.r)

    def _by_face(self, r: np.ndarray) -> np.ndarray:
        out = np.zeros(self.target.n_faces)
        np.maximum.at(out, self.bench.anchors.face, np.abs(np.nan_to_num(r, nan=np.inf)))
        return out

    def open_faces(self) -> list[int]:
        """The faces that miss the cold shape by more than the search aims at."""
        return np.flatnonzero(self.misses() > self.policy.working_mm * (1.0 + 1e-6)).tolist()

    def measure(self) -> Closeness:
        """The distance between the part and the cold shape at places no search has seen."""
        self.seed += 1
        return closeness(self.work, self.target, self.policy.target_mm, seed=self.seed)

    def add(self, near: Closeness) -> int:
        """Hold the part to the places where a measurement found it too far off."""
        a = near.astray
        if len(a):
            self.anchors = self.anchors.with_more(a.point, a.normal, a.face, a.limit, a.node)
            self.bench.set_anchors(self.anchors)
        return len(a)

    def _look(self) -> dict[int, FaceWitness]:
        """How near any plane or cylinder can come to the cold faces that were one."""
        on = solid_points(self.target.shape, 3000, least=60, seed=self.policy.seed + 7)
        out, a = {}, self.anchors
        for f, kind in enumerate(self.kinds):
            own, more = on.faces == f, a.face == f
            w = face_witness(f, kind, np.vstack([on.points[own], a.point[more]]),
                             np.vstack([on.normals[own], a.normal[more]]))  # fmt: skip
            if w is not None:
                out[f] = w
        return out

    def excluded(self) -> set[int]:
        """The faces that no number and no definition can bring near enough."""
        return {f for f, w in self.witnesses.items() if w.excluded(self.policy.target_mm)}

    # -- one search --
    def free(self) -> list[Control]:
        controls, _ = free_numbers(self.now.history, self.policy, self.target.size_mm)
        return reaching(controls, self.now.history, self.held)

    def _run(self, level: int, numbers: Sequence[Control], blocks: Sequence[Block]) -> dict:
        """Search with these controls; what comes closer is kept."""
        model, was = Model(self.now.history, numbers, blocks), self.bench.now
        search = Search(self.bench, model.controls, model.edits, model.at, self.policy,
                        bends=model.bends())  # fmt: skip
        found = search.run()
        end, changed, note = search.settle(found, keep=False)
        out = self._record(level, model, search, found, end, changed, note)
        if not changed.any() or not self._closer(was, end):
            return out
        got = self.bench.trial(model.edits(end.values), keep=True)
        if not got.kept:
            return {**out, "why": "; ".join(got.errors)}
        self.keep(self.work.history())
        names = [model.controls[j] for j in np.flatnonzero(changed)]
        edits = [{"what": c.label, "unit": c.unit, "before": float(model.at[j]),
                  "after": float(end.values[j])}
                 for c, j in zip(names, np.flatnonzero(changed), strict=True)]  # fmt: skip
        return {**out, "kept": True, "after": self.near(), "edits": edits}

    def _closer(self, was, end: Found) -> bool:
        got = end.reading
        if not got.ok:
            return False
        limit = self.policy.working_mm * (1.0 + 1e-6)
        before, now = (int((self._by_face(r) > limit).sum()) for r in (was.r, got.r))
        return (now < before or got.worst < was.worst - CLOSER_MM
                or (got.worst <= max(was.worst, limit) and got.rms < was.rms))  # fmt: skip

    def _record(self, level: int, model: Model, search: Search, found: Found, end: Found,
                changed: np.ndarray, note: Mapping[str, Any]) -> dict[str, Any]:  # fmt: skip
        """What the report says of one search, and which faces it leaves to others."""
        n = len(self.bench.now.r)
        m, weights, least = least_possible(search, found)
        self.bound_mm = certified(m, weights) * self.policy.target_mm
        reached = end.reading.ok and end.reading.worst <= self.policy.working_mm * (1.0 + 1e-6)
        self.short = [] if reached else misfits(m, self.bench.anchors.face, search.share)
        use = np.flatnonzero(changed)
        return {
            "level": level, "name": NAMES[level], "kept": False, "edits": [],
            "before": self.near(), "controls": len(model.controls), "why": found.why,
            "trace": found.trace, "stops": found.stops,
            "not_usable": {model.controls[j].label: why for j, why in found.bad.items()},
            "least_in_the_linear_model_mm": least * self.policy.target_mm,
            "cannot_serve_faces": self.short,
            "not_told_apart": told_apart(found.jac[:n][:, use],
                                         [model.controls[j].label for j in use])[:20], **note,
        }  # fmt: skip

    # -- level 1 --
    def numbers(self) -> dict[str, Any]:
        """Values of the free numbers."""
        self.say("changing numbers")
        return self._run(1, self.free(), [])

    def effects(self) -> dict[str, np.ndarray]:
        """How far every face moves for a unit of each number, as the part is now; protected
        numbers are not edited but have to keep their effect: they are tried as well."""
        policy = replace(self.policy, protected=())
        model = Model(self.now.history, free_numbers(self.now.history, policy,
                                                     self.target.size_mm)[0])  # fmt: skip
        jac, _ = slopes(self.bench, model.controls, model.edits, model.at, self.bench.now)
        out = np.zeros((self.target.n_faces, len(model.controls)))
        np.maximum.at(out, self.bench.anchors.face,
                      np.abs(np.nan_to_num(jac[: len(self.bench.now.r)])))  # fmt: skip
        return {c.of: out[:, j] for j, c in enumerate(model.controls)}

    # -- level 2 --
    def definitions(self) -> dict[str, Any]:
        """Numbers, and definitions of the features behind the faces that are still open."""
        self.say("changing definitions of features")
        none = {"level": 2, "name": NAMES[2], "kept": False, "edits": [], "controls": 0}
        places = frozenset().union(*(self.bench.places[f] for f in self.open_faces()))
        blocks, self.still = blocks_for(self.now.history, places, self.policy, self.target.size_mm)
        if not blocks:
            return {**none, "why": "no definition behind the open faces is free"}
        numbers = self.free()
        picked, relief = self._pick(numbers, blocks)
        if not picked:
            return {**none, "relief": relief,
                    "why": "no free definition brings the open faces closer"}  # fmt: skip
        return {**self._run(2, numbers, picked), "relief": relief}

    def _pick(self, numbers: Sequence[Control], blocks: Sequence[Block]):
        """The blocks that are worth their freedom, from the slopes of all of them."""
        model = Model(self.now.history, numbers, blocks)
        search = Search(self.bench, model.controls, model.edits, model.at, self.policy)
        jac, bad = search.slopes(model.at, here := self.bench.now)
        m = search.model(jac, here, model.at, bad, radius=1.0)
        at, masks = np.arange(len(model.controls)), []
        first = len(model.numbers)
        for b in model.blocks:
            masks.append((at >= first) & (at < first + len(b.controls)))
            first += len(b.controls)
        limit = self.policy.target_mm
        start, added = choose(m, at < len(model.numbers), masks, search.share)
        rows = [{"numbers_alone": True, "largest_mm": start[0] * limit}]
        for a in added:
            c = model.blocks[a.block].controls[0]
            rows.append({"block": f"{c.label.split(':')[0]} ({c.kind})",
                         "largest_mm": a.level * limit})  # fmt: skip
        picked = {a.block for a in added}
        return [b for k, b in enumerate(model.blocks) if k in picked], rows


__all__ = ["NAMES", "Levels", "State", "bound"]

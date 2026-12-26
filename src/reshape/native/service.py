"""From a validated cold shape to an edited native part (report 43, section 20).

The original part is read, never written. A session works on a copy of it: the copy has to be the
hot reference to begin with; then numbers, definitions and single faces are edited until the part is
within the target of the cold shape both ways. What is handed out is made anew, from an untouched
copy and the kept edits alone, and judged in a second session (``verify``). When no level gets
there, or anything speaks against the part, there is no part: the Mode 3 result stands as it is."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..kernel import BRepDistance
from ..kernel.facepoints import solid_points
from . import perturb
from .bench import OutOfBudget
from .climb import climb, used
from .controls import Policy, free_numbers, unknown_names
from .gates import Closeness, closeness
from .levels import Levels, bound
from .preserve import failures
from .records import NativeHistory
from .targets import Target
from .verify import Before, verify
from .workpart import NotRecovered, NotReplayed, Session, WorkPart

SAME_MM = 0.01  # the original part and the hot reference are the same shape within this
FACING = 0.9  # and their normals agree so far (a cosine)
WATCHED = 700  # places at which the answers to small changes are compared
STAGES = {
    "read": "reading the feature history", "bind": "comparing the part with the hot reference",
    "answers": "trying every number of the original part", "replay": "making the part anew",
}  # fmt: skip

LABELS = {
    "verified feasible": "a part was made and judged by a fresh session",
    "excluded in domain": "no plane or cylinder of the declared range can follow a cold face, and "
                          "faces must not be replaced",
    "locally inadequate": "the allowed edits cannot do it near this part, by their linear model",
    "unresolved": "no part was found, and nothing shows that there is none",
}  # fmt: skip

Opener = Callable[[Path | None], AbstractContextManager[Session]]


class Refused(Exception):
    """The part or the result is not one this can work on."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True, eq=False)
class Outcome:
    """``part``: the edited part, a file of its own, when ``ok``; ``level``: the highest level that
    was needed (0: the part is the cold shape already); ``label``: what is known of the question
    whether the part can become the cold shape (``LABELS``); ``report``: everything measured."""

    ok: bool = False
    code: str = ""
    message: str = ""
    level: int = 0
    label: str = ""
    part: Path | None = None
    report: dict[str, Any] = field(default_factory=dict)
    histories: dict[str, Any] = field(default_factory=dict)  # "before" and "after", as records


class Task:
    """One run: ``open_session`` gives a session on the original part (``None``) or on a file."""

    def __init__(self, target: Target, open_session: Opener, folder: Path, policy: Policy,
                 say: Callable[[str], None]) -> None:  # fmt: skip
        self.target, self.open_session, self.folder = target, open_session, folder
        self.policy, self.say, self.clock = policy, say, time.monotonic
        self.begun = self.clock()
        self.times: dict[str, float] = {}
        self.report: dict[str, Any] = {}
        self.histories: dict[str, Any] = {}

    def _timed(self, name: str, since: float) -> None:
        self.times[name] = round(self.times.get(name, 0.0) + self.clock() - since, 2)

    def _over(self) -> bool:
        return self.clock() - self.begun > self.policy.limit_s

    # -- the original part --
    def _baseline(self, session: Session) -> tuple[Before, list[dict[str, Any]]]:
        """The original part as it is: no fault, no drift, and the shape of the hot reference."""
        self.say(STAGES["read"])
        opened, target = session.open(), self.target
        if opened.get("components"):
            raise Refused("assembly", "the file is an assembly: its parts have to be edited one "
                          "by one")  # fmt: skip
        if opened.get("errors"):
            raise Refused("broken_part", "a feature of the original part cannot be built: "
                          + "; ".join(opened["errors"][:3]))  # fmt: skip
        if opened.get("drift"):
            raise Refused("drift", "the original part changes when it is updated without an edit "
                          f"(other {opened['drift']}): it does not say what it was saved as")
        history = NativeHistory.from_dict(session.history())
        solids = len(target.reference.index.solids)
        if history.units != "mm":
            raise Refused("units", f"the part is in {history.units}; ReShape works in mm and "
                          "converts nothing without being told")  # fmt: skip
        if opened.get("solids") != solids:
            raise Refused("other_part", f"the part has {opened.get('solids')} solids, the hot "
                          f"reference has {solids}")  # fmt: skip
        if unknown := unknown_names(history, [*self.policy.protected, *self.policy.ranges]):
            raise Refused("unknown_name", "the part has no number or feature named "
                          + ", ".join(unknown))  # fmt: skip
        # a protected number is not edited, but it has to do what it did: it is tried as well
        drivers, frozen = free_numbers(history, replace(self.policy, protected=()), target.size_mm)
        if not drivers and not history.sketches:
            raise Refused("no_history", "the part has no number and no sketch that could be edited")
        self.say(STAGES["bind"])
        groups, faces = self._bind(session)
        self.report["original"] = {
            "system": history.system, "features": len(history.steps),
            "internal_features": len(history.features) - len(history.steps),
            "numbers": len(history.numbers), "free_numbers": len(drivers),
            "sketches": len(history.sketches), "faces": len(faces),
            "not_free": {history.number[k].name: why for k, why in frozen.items()},
        }  # fmt: skip
        locked = tuple(sorted(history.number[k].name for k, why in frozen.items()
                              if why == "locked"))  # fmt: skip
        return Before(history, groups, drivers, sheets=opened.get("sheets", 0),
                      locked=locked), faces  # fmt: skip

    def _bind(self, session: Session) -> tuple[list[tuple[str, ...]], list[dict[str, Any]]]:
        """The part's faces for each face of the hot reference; both have to be one shape."""
        target = self.target
        on = solid_points(target.reference, 2000, least=10, seed=self.policy.seed)
        groups, off, facing = bound(session, on.points, on.normals, on.faces, target.n_faces)
        rows = np.frombuffer(session.sample(2000, 10)["rows"], float).reshape(-1, 4)
        back = BRepDistance(target.reference).distance(rows[:, 1:]).distance
        worst = max(float(off.max(initial=0.0)), float(back.max(initial=0.0)))
        self.report["hot_reference"] = {"largest_mm": worst, "points": len(off) + len(back)}
        if worst > SAME_MM or facing.min(initial=1.0) < FACING:
            raise Refused("other_part", f"the part is not the hot reference: they are up to "
                          f"{worst:.3g} mm apart. A cold shape of another revision, unit or "
                          "coordinate system cannot be used")  # fmt: skip
        if bare := [f for f, g in enumerate(groups) if not g]:
            raise Refused("other_part", f"the part has no face for face {bare[0]} of the reference")
        return groups, session.faces()

    def _answers(self, session: Session, before: Before) -> Before:
        """What every number does in the original part."""
        self.say(STAGES["answers"])
        on = solid_points(self.target.reference, WATCHED, least=8, seed=self.policy.seed + 11)
        watched = tuple(n.name for n in before.history.numbers if n.literal is None
                        and n.kind == "Number" and n.value is not None)  # fmt: skip
        step = {c.of: c.step for c in before.drivers}
        places = perturb.watch(session, on.points, on.faces, before.groups, watched)
        answers = perturb.respond(session, places, before.drivers,
                                  {c.of: c.value for c in before.drivers}, step, self._over)
        return replace(before, points=on.points, of=on.faces, watched=watched, step=step,
                       answers=answers, noise=places.noise)  # fmt: skip

    def _said(self, levels: Levels, near: Closeness) -> str:
        """Why no level gets there, face by face."""
        limit, (miss, short) = self.policy.target_mm, levels.left
        rows, against = [], set(short)
        for f in sorted(levels.excluded() | set(np.flatnonzero(miss > limit).tolist())):
            w = levels.witnesses.get(f)
            out = w is not None and w.excluded(limit)
            verdict = "excluded in domain" if out else \
                "locally inadequate" if levels.bound_mm > limit and f in against else "unresolved"
            rows.append({"face": f, "kind": levels.kinds[f], "miss_mm": float(miss[f]),
                         "verdict": verdict,
                         "witness": w.to_dict(limit) if w is not None else None})  # fmt: skip
        self.report["open_faces"] = rows
        text = f"the part stays {near.worst:.3f} mm from the cold shape, {limit:g} mm are allowed"
        if out := [r for r in rows if r["verdict"] == "excluded in domain"]:
            worst = max(out, key=lambda r: r["miss_mm"])
            text += f"; face {worst['face']}: {worst['witness']['said']}"
        elif rows:
            text += f"; worst at face {max(rows, key=lambda r: r['miss_mm'])['face']}"
        tried = [row for row in self.report["levels"] if row["level"] == 3 and not row["kept"]]
        return text + (f"; replacing faces: {tried[-1]['why']}" if tried and "why" in tried[-1]
                       else "")  # fmt: skip

    def _label(self, levels: Levels) -> str:
        if levels.excluded() and 3 not in self.policy.levels:
            return "excluded in domain"
        return "locally inadequate" if levels.bound_mm > self.policy.target_mm else "unresolved"

    # -- all of it --
    def run(self) -> Outcome:
        self.report |= {"policy": {"levels": list(self.policy.levels),
                                   "protected": list(self.policy.protected),
                                   "ranges": {k: list(v) for k, v in self.policy.ranges.items()},
                                   "edits": self.policy.edits, "target_mm": self.policy.target_mm},
                        "target": self.target.summary(), "times_s": self.times}  # fmt: skip
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            out = self._run()
        except Refused as exc:
            out = Outcome(False, exc.code, str(exc))
        except OutOfBudget as exc:
            out = Outcome(False, "budget", f"the declared limit is used up ({exc})",
                          label="unresolved")  # fmt: skip
        except (NotRecovered, NotReplayed) as exc:
            out = Outcome(False, "not_repeatable", str(exc), label="unresolved")
        self.times["all"] = round(self.clock() - self.begun, 2)
        return replace(out, report=self.report, histories=self.histories)

    def _run(self) -> Outcome:
        t = self.clock()
        with self.open_session(None) as session:
            before, faces = self._baseline(session)
            self.histories["before"] = before.history.to_dict()
            self._timed("reading the original", t)
            t, work = self.clock(), WorkPart(session)
            before = self._answers(work, before)
            self._timed("answers of the original", t)
            levels = Levels(work, self.target, self.policy, before.history, before.groups, faces,
                            self.folder, self.say)  # fmt: skip
            rows = self.report["levels"] = []
            t, start = self.clock(), levels.measure()
            self.report["before"] = start.to_dict()
            near = climb(levels, rows, start)
            self._timed("search", t)
            self.report |= {"cost": levels.bench.tally.to_dict(), "recovered": work.recovered,
                            "definitions_not_free": levels.still,
                            "replaced_faces": list(levels.now.patches)}  # fmt: skip
            if not near.ok:
                return Outcome(False, "not_reached", self._said(levels, near),
                               label=self._label(levels))  # fmt: skip
            t, level = self.clock(), used(rows, levels)
            self.say(STAGES["replay"])
            log = work.again()
            self.report["edits"] = [[_public(e) for e in batch] for batch in log]
            again = closeness(session, self.target, self.policy.target_mm, seed=97)
            if not again.ok:
                raise NotReplayed("the edits made again on an untouched copy leave it "
                                  f"{again.worst:.4f} mm off")  # fmt: skip
            if wrong := failures(before.history, work.history(), log, self.policy):
                self.report["wrong"] = wrong
                return Outcome(False, "history_changed", wrong[0], label="unresolved")
            made = session.save_as("candidate")
            saved = self.folder / made.name
            shutil.copyfile(made, saved)
            self._timed("making the part anew", t)
        t = self.clock()
        with self.open_session(saved) as second:
            found = verify(second, self.target, before, log, self.policy, levels.patched,
                           self.folder, self.say, self._over)  # fmt: skip
        self._timed("verification", t)
        self.histories["after"] = found.pop("history_after")
        self.report["verification"] = found
        if not found["ok"]:
            saved.unlink(missing_ok=True)
            return Outcome(False, "not_verified", found["wrong"][0], label="unresolved")
        return Outcome(True, "", _summary(level, found), level, "verified feasible", saved)


def _public(edit: dict[str, Any]) -> dict[str, Any]:
    """An edit as the report shows it: a file by its name only."""
    return {**edit, "path": Path(edit["path"]).name} if "path" in edit else dict(edit)


def _summary(level: int, found: dict[str, Any]) -> str:
    kept = {k["kind"]: k for k in found["kept"]}
    f, d = kept["feature"], found["drivers"]
    text = (f"level {level}: {f['kept']} of {f['of']} features are the same objects, largest "
            f"distance {found['distance']['largest_mm']:.4f} mm")  # fmt: skip
    if d["with_a_response_before"]:
        text += f", {d['passed']} of {d['with_a_response_before']} numbers still do what they did"
    return text


def edit_history(target: Target, open_session: Opener, folder: Path, policy: Policy | None = None,
                 say: Callable[[str], None] = lambda text: None) -> Outcome:  # fmt: skip
    """Edit the part behind ``open_session`` towards ``target`` (see the module text). ``folder``
    takes the candidate and the surfaces of replaced faces."""
    return Task(target, open_session, Path(folder), policy or Policy(), say).run()


__all__ = ["LABELS", "Outcome", "Refused", "Task", "edit_history"]

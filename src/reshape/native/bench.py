"""A native part as a function of its controls: trials, residuals, slopes (report 43, 8, 12, 13).

A trial applies edits to the open part, updates it, reads the feet of the anchors on the part's own
faces and takes everything back. The residual of an anchor is the way from it to its foot along the
face's normal, so that sliding within the face does not count. Slopes are differences of real
updates. Controls that reach no face in common are tried together; whether the parts of a mixed
trial add up is checked on one more, and where they do not, every control is tried alone."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .controls import Control, Policy
from .records import NativeHistory
from .targets import Anchors
from .workpart import Session

QUIET_MM = 1e-6  # an answer smaller than this, and than ten times the noise, is none
WRONG_WAY = 0.0  # a foot whose normal looks away from the target's is on the other side of a wall
AGREES = 0.1  # a mixed trial may differ from the sum of its parts by this share of it
AGREES_MM = 2e-4  # or by so much


class OutOfBudget(Exception):
    """The declared number of trials or the time is used up."""


@dataclass(frozen=True, slots=True, eq=False)
class Reading:
    """One state of the part: ``r`` (mm) at every anchor, NaN where the part has no such face any
    more; ``held``: how far the protected values are from what they were."""

    ok: bool
    r: np.ndarray
    held: np.ndarray = field(default_factory=lambda: np.zeros(0))
    errors: tuple[str, ...] = ()
    same_faces: bool = True
    kept: bool = False

    @property
    def worst(self) -> float:
        return float(np.abs(self.r).max(initial=0.0)) if self.ok else np.inf

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.r**2))) if self.ok and len(self.r) else np.inf

    @property
    def all(self) -> np.ndarray:
        return np.concatenate([self.r, self.held])


class Tally:
    """What the search cost so far."""

    __slots__ = ("audits", "controls_probed", "probes", "refused", "seconds", "split", "trials",
                 "update_s")  # fmt: skip

    def __init__(self) -> None:
        for name in self.__slots__:
            setattr(self, name, 0)

    def to_dict(self) -> dict[str, Any]:
        return {name: round(getattr(self, name), 3) for name in self.__slots__}


def colours(reach: Sequence[frozenset[int]], places: Sequence[frozenset[int]]) -> list[list[int]]:
    """Groups of controls of which no two reach the same place (a place: the features that own the
    faces of some anchors). The controls with the widest reach come first."""
    rows = [frozenset(k for k, p in enumerate(places) if p & r) for r in reach]
    groups: list[tuple[list[int], set[int]]] = []
    for j in sorted(range(len(reach)), key=lambda j: (-len(rows[j]), j)):
        for members, taken in groups:
            if not taken & rows[j]:
                members.append(j)
                taken |= rows[j]
                break
        else:
            groups.append(([j], set(rows[j])))
    return [sorted(members) for members, _ in groups]


class Bench:
    """``groups``: for each face of the reference the keys of the part's faces that lie on it;
    ``owners``: the places in the tree of the features that made or changed each of the part's
    faces; ``held``: protected numbers with a formula, and the values that they have to keep (their
    places are -1, -2, ... in the order given, see ``controls.reaching``)."""

    def __init__(self, session: Session, anchors: Anchors, groups: Sequence[Sequence[str]],
                 owners: Mapping[str, frozenset[int]], policy: Policy,
                 held: Mapping[str, float] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:  # fmt: skip
        self.session, self.policy, self.clock, self.tally = session, policy, clock, Tally()
        self.groups, self.owners, self.held = groups, owners, dict(held or {})
        self.begun = clock()
        self.noise = 0.0
        self.sides: dict[str, int] = {}  # controls that only go one way from here, by their keys
        self.set_anchors(anchors)

    def rebind(self, groups: Sequence[Sequence[str]], owners: Mapping[str, frozenset[int]],
               anchors: Anchors) -> None:  # fmt: skip
        """The same part with other faces, or other features behind them."""
        self.groups, self.owners = groups, owners
        self.set_anchors(anchors)

    def set_anchors(self, anchors: Anchors) -> None:
        """Hold the part to these places from now on, and read where it is."""
        bound = np.array([bool(self.groups[f]) for f in anchors.face], bool)
        self.anchors = a = Anchors(*(getattr(anchors, k)[bound] for k in
                                     ("point", "normal", "face", "limit", "node")))  # fmt: skip
        self.unbound = int((~bound).sum())
        got = self.session.anchors(a.point.astype(float).tobytes(), a.face.tolist(), self.groups,
                                   list(self.held))  # fmt: skip
        self.feet = np.frombuffer(got["rows"], float).reshape(-1, 6)
        self.places = [frozenset().union(*(self.owners.get(k, frozenset()) for k in g))
                       for g in self.groups]  # fmt: skip
        self.places += [frozenset({-1 - k}) for k in range(len(self.held))]
        self.of = np.concatenate([a.face, len(self.groups) + np.arange(len(self.held))])
        self.now = Reading(True, self._misses(got["rows"]), self._moved(got))
        again = self.trial([])
        self.noise = float(np.nanmax(np.abs(again.r - self.now.r), initial=0.0))

    def _misses(self, rows: bytes) -> np.ndarray:
        """n . (foot - anchor); not a number where the foot is missing or on another wall."""
        feet = np.frombuffer(rows, float).reshape(-1, 6)
        a = self.anchors
        r = np.einsum("ij,ij->i", feet[:, 3:], feet[:, :3] - a.point)
        turned = np.einsum("ij,ij->i", feet[:, 3:], np.nan_to_num(a.normal)) < WRONG_WAY
        return np.where(turned & np.isfinite(a.normal[:, 0]), np.nan, r)

    def _moved(self, got: Mapping[str, Any]) -> np.ndarray:
        """How far the protected values are from their own; not a number when one is gone."""
        values = got.get("values", {})
        return np.array([np.nan if values.get(n) is None else values[n] - v
                         for n, v in self.held.items()], float)  # fmt: skip

    def left(self) -> float:
        """The seconds that the search may still take."""
        return self.policy.limit_s - (self.clock() - self.begun)

    def trial(self, edits: Sequence[Mapping[str, Any]] | None, keep: bool = False) -> Reading:
        """The part with ``edits``; it is as before afterwards unless they are kept. ``None``: there
        are no edits that lead there."""
        if edits is None:
            self.tally.refused += 1
            return Reading(False, np.zeros(0), errors=("a sketch cannot be solved there",))
        if self.tally.trials >= self.policy.most_trials or self.left() <= 0.0:
            raise OutOfBudget(f"{self.tally.trials} trials, {self.clock() - self.begun:.0f} s")
        t = self.clock()
        got = self.session.trial(edits, keep)
        self.tally.trials += 1
        self.tally.seconds += self.clock() - t
        self.tally.update_s += got.get("update_s", 0.0)
        if not got["ok"]:
            self.tally.refused += 1
            return Reading(False, np.zeros(0), errors=tuple(got["errors"]))
        out = Reading(True, self._misses(got["rows"]), self._moved(got), (),
                      got.get("same_faces", True), got.get("kept", False))
        if np.isnan(out.r).sum() > np.isnan(self.now.r).sum():
            self.tally.refused += 1
            return Reading(False, out.r, out.held, ("a face is gone or on another wall",),
                           out.same_faces, out.kept)  # fmt: skip
        if out.kept:
            self.now = out
        return out

    # -- slopes --
    def slopes(self, controls: Sequence[Control], edits: Callable[[np.ndarray], list],
               at: np.ndarray, here: Reading, *, compress: bool = True,
               ) -> tuple[np.ndarray, dict[int, str]]:  # fmt: skip
        """(mm of every anchor, and the change of every protected value, for a unit of each control;
        why some controls cannot be used). ``edits`` turns the values of the controls into edits;
        ``here``: the reading at ``at``."""
        jac, bad = np.zeros((len(here.all), len(controls))), {}
        groups = colours([c.reach for c in controls], self.places) if compress else \
            [[j] for j in range(len(controls))]
        self.tally.controls_probed += len(controls)
        steps = np.array([c.step for c in controls])
        for members in groups:
            got = self._probe(members, controls, edits, at, here, steps)
            if got is None:  # one of them is refused: which?
                self.tally.split += len(members) > 1
                for j in members:
                    one = self._alone(j, controls, edits, at, here, steps)
                    if isinstance(one, str):
                        bad[j] = one
                    else:
                        jac[:, j] = one
                continue
            for j in members:
                rows = self.rows_of(controls[j]) if len(members) > 1 else slice(None)
                jac[rows, j] = got[rows] / steps[j]
        many = [m for m in groups if len(m) > 1]
        if many and not self._adds_up(jac, bad, controls, edits, at, here, steps):
            self.tally.split += len(many)
            for j in (j for m in many for j in m if j not in bad):
                one = self._alone(j, controls, edits, at, here, steps)
                if isinstance(one, str):
                    bad[j], jac[:, j] = one, 0.0
                else:
                    jac[:, j] = one
        quiet = np.abs(jac * steps).max(axis=0, initial=0.0) <= max(QUIET_MM, 10.0 * self.noise)
        jac[:, quiet] = 0.0
        for j in np.flatnonzero(quiet):
            bad.setdefault(int(j), "no effect on the shape")
        return np.nan_to_num(jac), bad

    def rows_of(self, c: Control) -> np.ndarray:
        """Which rows a control can change, by the structure of the part."""
        reached = np.array([bool(p & c.reach) for p in self.places], bool)
        return reached[self.of]

    def _probe(self, members, controls, edits, at, here, steps) -> np.ndarray | None:
        x = at.copy()
        x[members] += steps[members]
        if any(not controls[j].low <= x[j] <= controls[j].high for j in members):
            return None
        self.tally.probes += 1
        got = self.trial(edits(x))
        return got.all - here.all if got.ok and got.same_faces else None

    def _alone(self, j, controls, edits, at, here, steps) -> np.ndarray | str:
        """The slope of one control: forwards, else backwards, else with a smaller step. A way that
        was refused is noted in ``sides``."""
        why = "the part cannot be built with a small change of it"
        self.sides.pop(controls[j].key, None)
        for share in (1.0, -1.0, 0.1, -0.1):
            x = at.copy()
            x[j] += share * steps[j]
            if not controls[j].low <= x[j] <= controls[j].high:
                continue
            self.tally.probes += 1
            got = self.trial(edits(x))
            if got.ok and got.same_faces:
                if share < 0.0 and at[j] + steps[j] <= controls[j].high:
                    self.sides[controls[j].key] = -1
                return (got.all - here.all) / (share * steps[j])
            if got.ok:
                why = "a small change of it changes which faces the part has"
            elif got.errors:
                why = got.errors[0]
        return why

    def _adds_up(self, jac, bad, controls, edits, at, here, steps) -> bool:
        """Whether a mixed trial of all controls does what their slopes say together."""
        rng = np.random.default_rng(self.policy.seed + self.tally.audits)
        dx = 0.5 * steps * rng.choice([-1.0, 1.0], len(steps))
        dx[list(bad)] = 0.0
        low, high = (np.array([getattr(c, k) for c in controls]) for k in ("low", "high"))
        dx = np.where((at + dx < low) | (at + dx > high), -dx, dx)
        self.tally.audits += 1
        got = self.trial(edits(at + dx))
        if not got.ok:
            return False
        told, seen = np.nan_to_num(jac @ dx), np.nan_to_num(got.all - here.all)
        return bool(np.all(np.abs(seen - told) <= AGREES * np.abs(told) + AGREES_MM))


def places_of(history: NativeHistory, faces: Sequence[Mapping[str, Any]]) -> dict[str, frozenset]:
    """The places in the tree of the features behind every face (``Session.faces``)."""
    at = {f.key: f.at for f in history.features}
    out = {}
    for f in faces:
        keys = {f.get("feature", ""), *f.get("features", ())}
        out[f["key"]] = frozenset(at[k] for k in keys if k in at)
    return out


__all__ = ["Bench", "OutOfBudget", "Reading", "Tally", "colours", "places_of"]

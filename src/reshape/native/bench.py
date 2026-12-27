"""A native part as a function of its controls: trials and residuals (report 43, 8 and 12).

A trial applies edits to the open part, updates it, reads the feet of the anchors on the part's own
faces and takes everything back. The residual of an anchor is the way from it to its foot along the
face's normal, so that sliding within the face does not count."""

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


@dataclass(frozen=True, slots=True, eq=False)
class Answer:
    """What the part as it is kept says to one control: ``slope`` (mm of every row for a unit),
    ``why`` it cannot be used, and ``side`` -1 when it goes backwards only."""

    slope: np.ndarray
    why: str | None = None
    side: int | None = None


class Tally:
    """What the search cost so far."""

    __slots__ = ("audits", "controls_probed", "probes", "refused", "seconds", "split", "trials",
                 "update_s")  # fmt: skip

    def __init__(self) -> None:
        for name in self.__slots__:
            setattr(self, name, 0)

    def to_dict(self) -> dict[str, Any]:
        return {name: round(getattr(self, name), 3) for name in self.__slots__}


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
        self.shares: dict[str, float] = {}  # of its step that a control was accepted with, if not 1
        self.answers: dict[str, Answer] = {}  # of the part as it is kept, by the controls' keys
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
        self.answers = {}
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
            self.now, self.answers = out, {}
        return out

    def rows_of(self, c: Control) -> np.ndarray:
        """Which rows a control can change, by the structure of the part."""
        reached = np.array([bool(p & c.reach) for p in self.places], bool)
        return reached[self.of]


def places_of(history: NativeHistory, faces: Sequence[Mapping[str, Any]]) -> dict[str, frozenset]:
    """The places in the tree of the features behind every face (``Session.faces``)."""
    at = {f.key: f.at for f in history.features}
    out = {}
    for f in faces:
        keys = {f.get("feature", ""), *f.get("features", ())}
        out[f["key"]] = frozenset(at[k] for k in keys if k in at)
    return out


__all__ = ["Answer", "Bench", "OutOfBudget", "Reading", "Tally", "places_of"]

"""Slopes of a native part from real trials (report 43, 12 and 13).

The slope of a control is the difference of two real updates. Controls that move nothing in common
are tried together. What each moves is foretold by the structure of the part at first, and a few
more trials with other steps tell whether that holds; later it is known from what it was seen to
move. A trial that cannot be read that way is made again by halves, down to single controls."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .bench import QUIET_MM, Answer, Bench, Reading
from .controls import Control

QUIET = "no effect on the shape"
SHARES = (1.0, -1.0, 0.1, -0.1)  # of its step, in which a control is tried until one is accepted
AGREES = 0.2  # a mixed trial may differ from the sum of its parts by this share of it
AGREES_MM = 2e-3  # and by so much: a part does not answer in proportion

Slopes = tuple[np.ndarray, dict[int, str]]


def colours(moves: np.ndarray, controls: Sequence[int]) -> list[list[int]]:
    """Groups of ``controls`` of which no two move the same row (``moves``: rows x controls). Those
    that move most come first."""
    groups: list[tuple[list[int], np.ndarray]] = []
    for j in sorted(controls, key=lambda j: (-int(moves[:, j].sum()), j)):
        for members, taken in groups:
            if not np.any(taken & moves[:, j]):
                members.append(j)
                taken |= moves[:, j]
                break
        else:
            groups.append(([j], moves[:, j].copy()))
    return [sorted(members) for members, _ in groups]


def slopes(bench: Bench, controls: Sequence[Control], edits: Callable[[np.ndarray], list],
           at: np.ndarray, here: Reading, *, compress: bool = True,
           known: Slopes | None = None) -> Slopes:  # fmt: skip
    """(mm of every anchor, and the change of every protected value, for a unit of each control; why
    some controls cannot be used). ``edits`` turns the values of the controls into edits; ``here``:
    the reading at ``at``; ``known``: what this gave nearby. What the part refused there is not
    tried again, and nothing is tried twice on the part as it is kept."""
    bench.tally.controls_probed += len(controls)
    bench.sides.clear()
    return _Pass(bench, controls, edits, at, here).run(compress, known)


class _Pass:
    """One pass over ``controls``."""

    def __init__(self, bench: Bench, controls: Sequence[Control],
                 edits: Callable[[np.ndarray], list], at: np.ndarray,
                 here: Reading) -> None:  # fmt: skip
        self.bench, self.controls, self.edits, self.at, self.here = bench, controls, edits, at, here
        self.steps = np.array([c.step for c in controls], float)
        self.least = max(QUIET_MM, 10.0 * bench.noise)
        self.jac = np.zeros((len(here.all), len(controls)))
        self.bad: dict[int, str] = {}

    def run(self, compress: bool, known: Slopes | None) -> Slopes:
        answers = self.bench.answers if self.here is self.bench.now else {}
        todo = [j for j in range(len(self.controls)) if not self._answered(j, answers, known)]
        groups, mixed = [[j] for j in todo], []
        if todo and (compress or known is not None):
            moves = (np.stack([self.bench.rows_of(c) for c in self.controls], 1) if known is None
                     else np.abs(known[0] * self.steps) > self.least)  # fmt: skip
            idle = [j for j in todo if not moves[:, j].any()]
            groups = colours(moves, [j for j in todo if moves[:, j].any()])
            if len(idle) > 1 and self._still(idle):
                self.bad |= dict.fromkeys(idle, QUIET)
            else:
                groups += [[j] for j in idle]
            mixed = [g for members in groups for g in self._read(members, moves)]
        else:
            for j in todo:
                self._one(j)
        if known is None:
            self._confirm(mixed)
        quiet = np.abs(self.jac * self.steps).max(axis=0, initial=0.0) <= self.least
        self.jac[:, quiet] = 0.0
        for j in np.flatnonzero(quiet):
            self.bad.setdefault(int(j), QUIET)
        if self.here is self.bench.now:
            for j in todo:
                key = self.controls[j].key
                self.bench.answers[key] = Answer(self.jac[:, j].copy(), self.bad.get(j),
                                                 self.bench.sides.get(key))  # fmt: skip
        return self.jac, self.bad

    def _answered(self, j: int, answers: dict[str, Answer], known: Slopes | None) -> bool:
        """Whether nothing has to be tried for control ``j``."""
        key = self.controls[j].key
        if (was := answers.get(key)) is not None:
            self.jac[:, j] = was.slope
            if was.why:
                self.bad[j] = was.why
            if was.side:
                self.bench.sides[key] = was.side
            return True
        if known is not None and known[1].get(j, QUIET) != QUIET:
            self.bad[j] = known[1][j]
            return True
        return False

    def _own_steps(self, members: Sequence[int]) -> np.ndarray:
        """The steps of ``members`` as the part accepted them last."""
        return self.steps[members] * [self.bench.shares.get(self.controls[j].key, 1.0)
                                      for j in members]  # fmt: skip

    def _probe(self, members: Sequence[int], steps: np.ndarray) -> np.ndarray | None:
        """What the part does when ``members`` go ``steps``; nothing when it refuses them."""
        x = self.at.copy()
        x[members] += steps
        if any(not self.controls[j].low <= x[j] <= self.controls[j].high for j in members):
            return None
        self.bench.tally.probes += 1
        got = self.bench.trial(self.edits(x))
        return np.nan_to_num(got.all - self.here.all) if got.ok and got.same_faces else None

    def _still(self, idle: list[int]) -> bool:
        """Whether controls that should move nothing move nothing, all at once."""
        got = self._probe(idle, self._own_steps(idle))
        return got is not None and bool(np.abs(got).max(initial=0.0) <= self.least)

    def _read(self, members: list[int], moves: np.ndarray) -> list[list[int]]:
        """Find the slopes of ``members``; gives those groups of them that were tried together."""
        if len(members) == 1:
            self._one(members[0])
            return []
        got = self._probe(members, steps := self._own_steps(members))
        others = ~moves[:, members].any(axis=1)
        if got is None or np.abs(got[others]).max(initial=0.0) > AGREES_MM:
            self.bench.tally.split += 1
            half = len(members) // 2
            return self._read(members[:half], moves) + self._read(members[half:], moves)
        for j, step in zip(members, steps, strict=True):
            self.jac[moves[:, j], j] = got[moves[:, j]] / step
        return [members]

    def _confirm(self, groups: list[list[int]]) -> None:
        """Try the members of those groups alone whose answers do not belong to them."""
        if not groups or self._told_apart(groups):
            return
        self.bench.tally.split += 1
        if len(groups) > 1:
            half = len(groups) // 2
            self._confirm(groups[:half])
            self._confirm(groups[half:])
            return
        for j in groups[0]:
            self.jac[:, j] = 0.0
            self._one(j)

    def _told_apart(self, groups: list[list[int]]) -> bool:
        """Whether each answer of the mixed trials belongs to the control that it was given to. In a
        few more trials any two controls of a group go different shares of their steps."""
        own = sum(groups, [])
        place = np.concatenate([np.arange(len(g)) for g in groups])
        for bit in range(int(place.max()).bit_length()):
            steps = self._own_steps(own) * np.where(place >> bit & 1, 0.5, 1.0)
            self.bench.tally.audits += 1
            got = self._probe(own, steps)
            if got is None:
                return False
            told = self.jac[:, own] @ steps
            if np.any(np.abs(got - told) > AGREES * np.abs(told) + AGREES_MM):
                return False
        return True

    def _one(self, j: int) -> None:
        """The slope of one control, as it was accepted last, else forwards, else backwards, else
        with a smaller step. One that goes backwards only is noted in ``sides``."""
        c, refused = self.controls[j], False
        why = "the part cannot be built with a small change of it"
        last = self.bench.shares.pop(c.key, 1.0)
        for share in (last, *(s for s in SHARES if s != last)):
            x = self.at.copy()
            x[j] += share * self.steps[j]
            if not c.low <= x[j] <= c.high:
                continue
            self.bench.tally.probes += 1
            got = self.bench.trial(self.edits(x))
            if got.ok and got.same_faces:
                self.jac[:, j] = np.nan_to_num(got.all - self.here.all) / (share * self.steps[j])
                if share != 1.0:
                    self.bench.shares[c.key] = share
                if refused and share < 0.0:
                    self.bench.sides[c.key] = -1
                return
            refused |= share == 1.0
            if got.ok:
                why = "a small change of it changes which faces the part has"
            elif got.errors:
                why = got.errors[0]
        self.bad[j] = why


__all__ = ["QUIET", "Slopes", "colours", "slopes"]

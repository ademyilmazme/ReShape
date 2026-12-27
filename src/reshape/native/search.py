"""The search for the values of the controls (report 43, section 19).

A Gauss-Newton search on the open part: a linear model of the residuals, a step within a region of
trust, the real update, and a comparison of what it gave with what the model told. The slopes are
kept up by secant steps and measured again only when the model fails. The step is the one of least
squares, moved towards the least largest misfit as far as the limits ask for it. At the end every
change that improves nothing is taken out again and the numbers are written as short as the shape
allows."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .bench import Bench, Reading
from .controls import Control, Policy, digits_for, text_of
from .fit import Linear, fewest, least_maximum, linear, merit, solve, without_idle
from .probing import Slopes, slopes

GAIN_MM = 1e-4  # a step that promises less than this is not made
WORTH = 0.2  # of a limit: a larger miss is worth new slopes before the search ends
IDLE_MM = 2e-3  # a change that improves the fit by less than this is left out
GOOD, POOR = 0.75, 0.1  # of the promised gain
LEAST_RADIUS = 1e-3  # mm
ROUNDS = 14
HALVINGS = 9  # to find how far a control can go that the part refuses
NEAR_MM = 0.01  # of motion: near enough to that place
UNEXPLAINED_MM = 1e-3  # a change where the structure of the part foretells none

Edits = Callable[[np.ndarray], list]


@dataclass(frozen=True, slots=True, eq=False)
class Found:
    """Where the search ended: ``values`` of the controls, ``reading`` there, ``jac``: the slopes
    of all rows, ``bad``: controls that could not be used, ``why``: what ended it."""

    values: np.ndarray
    reading: Reading
    jac: np.ndarray
    bad: dict[int, str]
    why: str = ""
    trace: list[dict[str, Any]] = field(default_factory=list)
    off_model: np.ndarray | None = None  # how far the last model was off, at every row
    stops: dict[str, float] = field(default_factory=dict)  # values the part does not go beyond


def secant(jac: np.ndarray, step: np.ndarray, seen: np.ndarray, scale: np.ndarray,
           support: np.ndarray) -> np.ndarray:  # fmt: skip
    """Broyden's update of the slopes from one real step, row by row within the ``support``."""
    s = np.where(scale > 0.0, step / np.maximum(scale, 1e-300), 0.0)
    own = np.where(support, s, 0.0)
    size = np.einsum("ij,ij->i", own, own)
    off = seen - jac @ step
    use = size > 1e-16
    new = jac.copy()
    share = np.where(use, off / np.where(use, size, 1.0), 0.0)
    return new + share[:, None] * own / np.where(scale > 0.0, scale, 1.0)


class Search:
    """One family of controls on one bench. ``edits`` turns values into the edits that lead from
    the part as it is kept to them; ``at``: the values that it has now."""

    def __init__(self, bench: Bench, controls: Sequence[Control], edits: Edits, at: np.ndarray,
                 policy: Policy, *, bends: np.ndarray | None = None, compress: bool = True,
                 ) -> None:  # fmt: skip
        self.bench, self.controls, self.edits, self.policy = bench, controls, edits, policy
        self.at, self.compress, self.bends = np.asarray(at, float), compress, bends
        self.low = np.array([c.low for c in controls], float)
        self.high = np.array([c.high for c in controls], float)
        self.share = policy.working_mm / policy.target_mm
        self.known: Slopes | None = None  # those tried last
        self.support = np.stack([bench.rows_of(c) for c in controls], 1) if controls else \
            np.zeros((len(bench.now.all), 0), bool)

    @property
    def limit(self) -> np.ndarray:
        return self.bench.anchors.limit

    def model(self, jac: np.ndarray, here: Reading, x: np.ndarray, bad: dict[int, str],
              radius: float = np.inf) -> Linear:  # fmt: skip
        """The linear model around ``x``; what cannot be used stays where it is."""
        n, use = len(here.r), np.array([j not in bad for j in range(len(x))], bool)
        low, high = np.where(use, self.low - x, 0.0), np.where(use, self.high - x, 0.0)
        return linear(jac[:n] * use, np.nan_to_num(here.r), self.limit, np.minimum(low, 0.0),
                      np.maximum(high, 0.0), jac[n:] * use, -np.nan_to_num(here.held),
                      radius=radius)  # fmt: skip

    def slopes(self, x: np.ndarray, here: Reading) -> tuple[np.ndarray, dict[int, str]]:
        """The slopes at ``x`` and which controls cannot be used. One that the part refuses even a
        small step forwards goes no further that way from now on."""
        got = self.known = slopes(self.bench, self.controls, self.edits, x, here,
                                  compress=self.compress, known=self.known)  # fmt: skip
        for j, c in enumerate(self.controls):
            if self.bench.sides.get(c.key) == -1:
                self.high[j] = min(self.high[j], x[j])
        return got

    def _bent(self, m: Linear, x: np.ndarray) -> np.ndarray | None:
        """The rows against bending, on the scaled steps."""
        return None if self.bends is None else 0.02 * self.bends * m.scale

    def run(self) -> Found:
        bench, x, here = self.bench, self.at.copy(), self.bench.now
        jac, bad = self.slopes(x, here)
        fresh, radius, refreshed = True, np.inf, 0
        trace, stops, off_model = [self._line(here, 0.0, "start")], {}, None
        for _ in range(ROUNDS):
            m = self.model(jac, here, x, bad, radius)
            z = solve(m, self.share, self._bent(m, x))
            step = m.change(z)
            far = float(np.abs(z).max(initial=0.0))
            now, told = merit(here.r, self.limit), merit(m.left(z), self.limit)
            if now - told <= GAIN_MM:
                if fresh or refreshed >= 2 or np.all(np.abs(here.r) <= WORTH * self.limit):
                    why = "no change of the controls does better"
                    break
                jac, bad = self.slopes(x, here)
                fresh, refreshed = True, refreshed + 1
                continue
            got = bench.trial(self.edits(x + step))
            if not (got.ok and got.same_faces):
                trace.append(self._line(got, far, "refused"))
                if self._bounded(x, step, m.scale, stops):
                    continue
                radius = 0.25 * far
                if radius < LEAST_RADIUS:
                    why = "the part cannot be built any closer: " + "; ".join(got.errors[:1])
                    break
                continue
            gain, seen = now - merit(got.r, self.limit), np.nan_to_num(got.all - here.all)
            off = seen - jac @ step
            off_model = np.abs(off[: len(here.r)])
            if gain < POOR * (now - told):
                trace.append(self._line(got, far, "worse than told"))
                if fresh or refreshed >= 3:
                    radius = 0.25 * far
                    if radius < LEAST_RADIUS:
                        why = "no step does what the slopes tell"
                        break
                else:
                    jac, bad = self.slopes(x, here)
                    fresh, refreshed = True, refreshed + 1
                continue
            if self.compress and np.any(np.abs(off[~self.support.any(1)]) > UNEXPLAINED_MM):
                self.compress, self.known = False, None  # it moves what no control should reach
                self.support = np.ones_like(self.support)
            x, here, fresh = x + step, got, False
            jac = secant(jac, step, seen, m.scale, self.support)
            if gain > GOOD * (now - told):
                radius = max(radius, 2.0 * far)
            trace.append(self._line(here, far, "taken"))
        else:
            why = "the declared number of steps is used up"
        return Found(x, here, jac, bad, why, trace, off_model, stops)

    # -- what the part refuses --
    def _passes(self, x: np.ndarray, step: np.ndarray, own: Sequence[int], share=1.0) -> bool:
        one = x.copy()
        one[own] += share * step[own]
        got = self.bench.trial(self.edits(one))
        return got.ok and got.same_faces

    def _culprits(self, x: np.ndarray, step: np.ndarray, own: list[int]) -> list[int]:
        """Those of the controls ``own``, whose steps are refused together, that are refused by
        themselves, found by halves."""
        if len(own) == 1:
            return own
        half = len(own) // 2
        out = []
        for part in (own[:half], own[half:]):
            if not self._passes(x, step, part):
                out += self._culprits(x, step, part)
        return out

    def _bounded(self, x: np.ndarray, step: np.ndarray, scale: np.ndarray,
                 stops: dict[str, float]) -> bool:  # fmt: skip
        """After a refused step: find the controls at fault and how far each can go, note it in
        ``stops`` and let none go further. False when only all of them together are refused."""
        own = [int(j) for j in np.flatnonzero(step)]
        if not own:
            return False
        for j in (found := self._culprits(x, step, own)):
            good, bad = 0.0, 1.0
            far = abs(step[j]) / scale[j] if scale[j] > 0.0 else 0.0
            for _ in range(HALVINGS):
                if (bad - good) * far <= NEAR_MM:
                    break
                middle = 0.5 * (good + bad)
                if self._passes(x, step, [j], middle):
                    good = middle
                else:
                    bad = middle
            end = x[j] + good * step[j]
            side = self.high if step[j] > 0.0 else self.low
            side[j] = end
            stops[self.controls[j].label] = float(end)
        return bool(found)

    @staticmethod
    def _line(got: Reading, far: float, what: str) -> dict[str, Any]:
        return {"step_mm": round(far, 6), "what": what,
                "worst_mm": round(got.worst, 6) if got.ok else None,
                "rms_mm": round(got.rms, 6) if got.ok else None,
                "errors": list(got.errors[:2])}  # fmt: skip

    # -- the end --
    def settle(self, found: Found, keep: bool = True) -> tuple[Found, np.ndarray, dict[str, Any]]:
        """Leave out what improves nothing, write the numbers short, and make the result the state
        of the part: (as found then, which controls were changed, how that went)."""
        x, home = found.values, self.at
        m = self.model(found.jac, found.reading, x, found.bad)
        back = Linear(m.a, m.left((home - x) / np.where(m.scale > 0.0, m.scale, 1.0)), m.limit,
                      m.scale, *self._from_home(m, found.bad), m.fixed,
                      m.due - m.fixed @ ((home - x) / np.where(m.scale > 0.0, m.scale, 1.0)))
        whole = np.where(m.scale > 0.0, (x - home) / np.where(m.scale > 0.0, m.scale, 1.0), 0.0)
        note: dict[str, Any] = {"rule": self.policy.edits}
        bent = self._bent(back, home)
        z = without_idle(back, whole, self.share, IDLE_MM, bent)
        if self.policy.edits == "fewest" and back.worst(z) <= self.share:
            z, proven = fewest(back, z, np.ones(len(z)), self.share)
            note["fewest_in_the_linear_model"] = bool(proven)
        ways = [home + back.change(z), x]
        if np.allclose(z, whole):
            ways = [x]
        best = None
        for way in ways:
            short = self.short(way, home, found.jac[: len(found.reading.r)])
            for one in ([short, way] if not np.array_equal(short, way) else [way]):
                got = self.bench.trial(self.edits(one))
                if not (got.ok and got.same_faces and self._held(got)):
                    continue
                if best is None or merit(got.r, self.limit) < merit(best[1].r, self.limit) - 1e-9:
                    best = one, got
                if merit(got.r, self.limit) <= merit(found.reading.r, self.limit) + 2 * IDLE_MM or (
                        self.policy.edits == "fewest" and got.worst <= self.policy.working_mm):
                    best = one, got
                    break
            else:
                continue
            break
        if best is None:
            best = home, self.bench.now
        end, got = best
        if keep and not np.array_equal(end, home):
            got = self.bench.trial(self.edits(end), keep=True)
        out = replace(found, values=end, reading=got)
        return out, np.abs(end - home) > 0.0, note

    def _held(self, got: Reading) -> bool:
        return bool(np.all(np.abs(got.held) <= 1e-6)) if len(got.held) else True

    def _from_home(self, m: Linear, bad: dict[int, str]) -> tuple[np.ndarray, np.ndarray]:
        size = np.where(m.scale > 0.0, m.scale, 1.0)
        use = np.array([j not in bad for j in range(len(size))], bool)
        return (np.where(use, np.minimum(self.low - self.at, 0.0) / size, 0.0),
                np.where(use, np.maximum(self.high - self.at, 0.0) / size, 0.0))  # fmt: skip

    def short(self, x: np.ndarray, home: np.ndarray, jac: np.ndarray) -> np.ndarray:
        """The changed values with no more digits than the shape can tell apart."""
        out, size = x.copy(), np.abs(jac).max(axis=0, initial=0.0)
        for j in np.flatnonzero(x != home):
            out[j] = float(text_of(x[j], digits_for(size[j])))
        return out


def least_possible(search: Search, found: Found) -> tuple[Linear, np.ndarray, float]:
    """(the linear model at the end, the weights that show how far down it can go, that level as a
    share of the limits)."""
    m = search.model(found.jac, found.reading, found.values, found.bad, radius=1.0)
    _, level, weights = least_maximum(m)
    return m, weights, level


__all__ = ["Found", "Search", "least_possible", "secant"]

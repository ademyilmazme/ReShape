"""Whether a number still does what it did: small changes on the original and on the edited part
(report 43, section 25).

Every number that could be edited in the original part is changed a little, up, down and up by half,
in both parts, and the motion of the same places on the faces is compared. The places of the edited
part are the feet of those of the original one, on the face that has its place. A driver of a face
that was replaced by a fixed surface may let the part rebuild and yet move nothing: it is lost,
whatever the tree looks like. The answer holds for changes of this size and nothing else."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .controls import Control, text_of
from .workpart import Session

ALIKE = 0.1  # a response may differ by this share of the largest one
ALIKE_MM = 1e-4  # or by so much
SEEN = 20.0  # times the noise: what counts as a response
SEEN_MM = 1e-5
WAYS = (1.0, -1.0, 0.5)

#: What became of a driver. The first three say that it does what it did.
CLASSES = {
    "kept": "the same response as in the original part, both ways",
    "one-sided": "the same response, but the edited part refuses one of the two ways",
    "dormant": "no response in the original part either",
    "partly masked": "the same response, except on faces that no longer move",
    "changed": "another response than in the original part",
    "masked": "no response any more",
    "refused": "the edited part cannot be built with the change, the original one can",
    "untestable": "the original part itself refuses the change",
    "untested": "there was no time for it",
}
PASSED = ("kept", "one-sided", "dormant")


@dataclass(frozen=True, slots=True, eq=False)
class Response:
    """How far every place moves along its normal (mm) and by how much every watched number
    changes, for each of ``WAYS``; ``None``: the part refuses it."""

    moves: tuple[np.ndarray | None, ...]
    values: tuple[Mapping[str, float] | None, ...]
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class Places:
    """The places a part is watched at: ``feet`` and ``normals`` on its faces, ``of``: which face
    of the reference; ``groups``: the part's faces for each of these."""

    feet: np.ndarray
    normals: np.ndarray
    of: np.ndarray
    groups: Sequence[Sequence[str]]
    watched: tuple[str, ...] = ()
    values: Mapping[str, float] = field(default_factory=dict)
    noise: float = 0.0


def watch(session: Session, points: np.ndarray, of: np.ndarray, groups: Sequence[Sequence[str]],
          watched: Sequence[str] = ()) -> Places:  # fmt: skip
    """The feet of ``points`` on the part, which are what is followed from now on."""
    def ask(p):
        got = session.anchors(p.astype(float).tobytes(), of.tolist(), groups, list(watched))
        return got, np.frombuffer(got["rows"], float).reshape(-1, 6)

    _, first = ask(points)
    feet = np.where(np.isfinite(first[:, :3]), first[:, :3], points)
    got, rows = ask(feet)
    still = session.trial([], False)
    again = np.frombuffer(still["rows"], float).reshape(-1, 6)
    noise = float(np.nanmax(np.abs(again[:, :3] - rows[:, :3]), initial=0.0))
    return Places(rows[:, :3], rows[:, 3:], np.asarray(of), groups, tuple(watched),
                  dict(got.get("values", {})), noise)  # fmt: skip


def respond(session: Session, places: Places, drivers: Sequence[Control],
            now: Mapping[str, float], step: Mapping[str, float],
            over: Callable[[], bool] = lambda: False) -> dict[str, Response]:  # fmt: skip
    """The responses to a change of every driver by ``step`` from its value ``now`` (by its key).
    What there is no time for is left out."""
    out: dict[str, Response] = {}
    for c in drivers:
        if over():
            break
        moves, values, errors = [], [], []
        for share in WAYS:
            text = text_of(now[c.of] + share * step[c.of], 12)
            got = session.trial([{"kind": "value", "name": c.label, "key": c.of, "text": text}],
                                False)  # fmt: skip
            if not got["ok"]:
                moves.append(None)
                values.append(None)
                errors += got["errors"][:1]
                continue
            rows = np.frombuffer(got["rows"], float).reshape(-1, 6)
            moves.append(np.einsum("ij,ij->i", places.normals, rows[:, :3] - places.feet))
            told = got.get("values", {})
            values.append({n: told[n] - places.values[n] for n in places.watched
                           if told.get(n) is not None and places.values.get(n) is not None})
        out[c.of] = Response(tuple(moves), tuple(values), tuple(errors))
    return out


@dataclass(frozen=True, slots=True)
class Verdict:
    """What became of one driver: ``hot_mm``, ``cold_mm``: the largest motions, ``off_mm``: the
    largest difference between them, ``faces``: where they differ."""

    name: str
    key: str
    result: str
    step: float
    unit: str
    hot_mm: float = 0.0
    cold_mm: float = 0.0
    off_mm: float = 0.0
    faces: tuple[int, ...] = ()
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "result": self.result, "step": self.step, "unit": self.unit,
                "response_before_mm": self.hot_mm, "response_after_mm": self.cold_mm,
                "largest_difference_mm": self.off_mm, "faces": list(self.faces),
                "note": self.note}  # fmt: skip


def _largest(x: np.ndarray) -> float:
    return float(np.nanmax(np.abs(x), initial=0.0))


def _apart(hot: np.ndarray, cold: np.ndarray) -> np.ndarray:
    """How much two responses differ at every place; without limit where only the edited part has
    lost its face."""
    known = np.isfinite(hot)
    there = np.where(np.isfinite(cold), cold, np.inf)
    return np.where(known, np.abs(there - np.where(known, hot, 0.0)), 0.0)


def _bent(r: Response, room: float) -> str:
    """A note where half of the change does not give half of the motion."""
    whole, half = r.moves[0], r.moves[2]
    if whole is None or half is None or _largest(whole - 2.0 * half) <= room:
        return ""
    return "the motion is not in proportion to the change"


def judge(c: Control, step: float, hot: Response | None, cold: Response | None, of: np.ndarray,
          noise: float) -> Verdict:  # fmt: skip
    """Compare the responses of both parts to one driver."""
    def told(result: str, note: str = "", **more: Any) -> Verdict:
        return Verdict(c.label, c.of, result, step, c.unit, note=note, **more)

    if hot is None or cold is None:
        return told("untested")
    able = [k for k in range(len(WAYS)) if hot.moves[k] is not None]
    if not able:
        return told("untestable", hot.errors[0] if hot.errors else "")
    both = [k for k in able if cold.moves[k] is not None]
    if not both:
        return told("refused", cold.errors[0] if cold.errors else "",
                    hot_mm=max(_largest(hot.moves[k]) for k in able))
    seen = max(SEEN * noise, SEEN_MM)
    was = max(_largest(hot.moves[k]) for k in both)
    now = max(_largest(cold.moves[k]) for k in both)
    room = ALIKE * was + ALIKE_MM
    off = np.max([_apart(hot.moves[k], cold.moves[k]) for k in both], axis=0)
    worst = float(np.max(off, initial=0.0))
    values_off = any(abs(cold.values[k].get(n, np.nan) - v) > 1e-9 + ALIKE * abs(v)
                     for k in both for n, v in hot.values[k].items())  # fmt: skip
    own = {"hot_mm": was, "cold_mm": now, "off_mm": worst if np.isfinite(worst) else -1.0}
    if was <= seen and now <= seen and not values_off:
        return told("dormant", **own)
    faces = tuple(int(f) for f in np.unique(of[off > room]))
    if not faces and not values_off:
        refused = [k for k in able if cold.moves[k] is None and abs(WAYS[k]) == 1.0]
        return told("one-sided" if refused else "kept",
                    cold.errors[0] if refused else _bent(cold, room), **own)
    if now <= max(seen, 0.1 * was):
        return told("masked", faces=faces, **own)
    still = all(max(_largest(cold.moves[k][of == f]) for k in both) <= max(seen, 0.1 * was)
                for f in faces)  # fmt: skip
    return told("partly masked" if still and not values_off else "changed", faces=faces, **own)


def summary(verdicts: Sequence[Verdict], eligible: int) -> dict[str, Any]:
    """Tested of eligible, passed of tested, passed of eligible; the classes one by one."""
    count = {name: sum(v.result == name for v in verdicts) for name in CLASSES}
    tested = len(verdicts) - count["untested"] - count["untestable"]
    active = tested - count["dormant"]
    passed = sum(count[name] for name in PASSED) - count["dormant"]
    return {"eligible": eligible, "tested": tested, "with_a_response_before": active,
            "passed": passed,
            "passed_of_those_with_a_response": passed / active if active else None,
            "passed_of_eligible": passed / eligible if eligible else None,
            "classes": count, "meaning": CLASSES,
            "scope": "single small changes of every number, no larger ones and no combinations",
            "drivers": [v.to_dict() for v in verdicts]}  # fmt: skip


__all__ = ["CLASSES", "PASSED", "WAYS", "Places", "Response", "Verdict", "judge", "respond",
           "summary", "watch"]  # fmt: skip

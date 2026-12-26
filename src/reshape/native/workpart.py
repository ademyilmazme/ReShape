"""An open part with a memory of what was done to it (report 43, sections 10 and 12).

Every batch that is kept goes into a log. When the CAD system ends in the middle of a trial, or
cannot take one back, the part is opened anew and the log applied again, and the search goes on from
the same place. What is delivered is made in the same way: from the untouched file, by the kept
batches alone, so that no trial leaves a trace in it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .records import NativeHistory

MOST_RECOVERIES = 3
SAME_MM = 1e-5  # after a recovery the anchors are where they were


class Session(Protocol):
    """What this package asks of an open part of a CAD system; rows go in and out as bytes of
    doubles. ``reshape_adapters.nx_session`` is the one for Siemens NX."""

    @property
    def alive(self) -> bool: ...

    def restart(self) -> None: ...

    # drift: what an update without any edit changes ("" for nothing); errors; components; solids
    def open(self) -> dict[str, Any]: ...

    def close(self) -> None: ...

    def history(self) -> dict[str, Any]: ...

    def faces(self) -> list[dict[str, Any]]: ...

    def bind(self, rows: bytes) -> dict[str, Any]: ...

    def anchors(self, points: bytes, of: Sequence[int], groups: Sequence[Sequence[str]],
                values: Sequence[str] = ()) -> dict[str, Any]: ...  # fmt: skip

    def trial(self, edits: Sequence[Mapping[str, Any]], keep: bool = False) -> dict[str, Any]: ...

    def sample(self, n: int, least: int = 2, seed: int = 0) -> dict[str, Any]: ...

    def distances(self, points: bytes) -> bytes: ...

    # solids, sheets, errors (of features), faults (of the solids)
    def check(self) -> dict[str, Any]: ...

    def hand(self, path: Path) -> str: ...

    # name: without the extension, which belongs to the system
    def save_as(self, name: str) -> Path: ...

    def write_step(self, name: str) -> Path: ...


class NotRecovered(Exception):
    """The part cannot be brought back to where it was."""


class NotReplayed(Exception):
    """The kept batches do not go through on the untouched part."""


def merged(log: Sequence[Sequence[Mapping[str, Any]]]) -> list[list[Mapping[str, Any]]]:
    """The batches with those that only change numbers joined where they follow each other: of two
    values for one number the later one counts."""
    out: list[list[Mapping[str, Any]]] = []
    for batch in log:
        plain = all(e["kind"] == "value" for e in batch)
        if plain and out and all(e["kind"] == "value" for e in out[-1]):
            last = {e["name"]: e for e in out[-1]}
            last.update({e["name"]: e for e in batch})
            out[-1] = list(last.values())
        elif batch:
            out.append(list(batch))
    return out


class WorkPart:
    """The trials of ``Bench`` go through here. An edit with a ``path`` needs that file beside the
    part; it is handed over when it is not there yet."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.log: list[list[Mapping[str, Any]]] = []
        self.recovered: list[str] = []  # what made it necessary, each time
        self._asked: tuple[Any, ...] | None = None
        self._feet: np.ndarray | None = None
        self._there: dict[str, str] = {}

    def __getattr__(self, name: str) -> Any:  # sample, distances, bind, check, ...
        return getattr(self.session, name)

    def history(self) -> NativeHistory:
        return NativeHistory.from_dict(self.session.history())

    def anchors(self, points: bytes, of: Sequence[int], groups: Sequence[Sequence[str]],
                values: Sequence[str] = ()) -> dict[str, Any]:  # fmt: skip
        self._asked = points, of, groups, values
        got = self.session.anchors(points, of, groups, values)
        self._feet = np.frombuffer(got["rows"], float)
        return got

    def _sendable(self, edits: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        out = []
        for e in edits:
            if "path" in e:
                path = str(e["path"])
                if path not in self._there:
                    self._there[path] = self.session.hand(Path(path))
                e = {**{k: v for k, v in e.items() if k != "path"}, "file": self._there[path]}
            out.append(e)
        return out

    def trial(self, edits: Sequence[Mapping[str, Any]], keep: bool = False) -> dict[str, Any]:
        try:
            got = self.session.trial(self._sendable(edits), keep)
        except Exception as exc:
            if self.session.alive or len(self.recovered) >= MOST_RECOVERIES:
                raise
            self.recover(f"the CAD system ended during a trial: {exc}")
            return {"ok": False, "kept": False, "restored": True,
                    "errors": ["the CAD system ended while it tried this"]}  # fmt: skip
        if got.get("kept"):
            self.log.append(list(edits))
            self._feet = np.frombuffer(got["rows"], float)
        elif not got.get("restored", True):
            if len(self.recovered) >= MOST_RECOVERIES:
                raise NotRecovered("; ".join(got.get("errors", ())))
            self.recover("a trial could not be taken back: " + "; ".join(got.get("errors", ())))
            got = {**got, "ok": False, "restored": True}
        return got

    def recover(self, why: str) -> None:
        """A new session with every kept batch applied again, compared with where the part was."""
        self.recovered.append(why)
        self.session.restart()
        self._there = {}
        self.session.open()
        self._apply(self.log)
        if self._asked is not None:
            was = self._feet
            now = np.frombuffer(self.session.anchors(*self._asked)["rows"], float)
            off = np.nanmax(np.abs(now - was), initial=0.0)
            if off > SAME_MM or np.any(np.isnan(now) != np.isnan(was)):
                raise NotRecovered(f"after a new start the part differs by {off:.3g} mm")

    def _apply(self, batches: Sequence[Sequence[Mapping[str, Any]]]) -> None:
        for k, batch in enumerate(batches, 1):
            got = self.session.trial(self._sendable(batch), True)
            if not got.get("kept"):
                said = "; ".join(got.get("errors", ()))
                raise NotReplayed(f"edit {k} of {len(batches)} does not go through again: {said}")

    def again(self) -> list[list[Mapping[str, Any]]]:
        """The untouched part with the kept batches applied in order; what was applied."""
        batches = merged(self.log)
        self.session.close()
        self.session.open()
        self._apply(batches)
        return batches

    def back_to(self, n: int) -> None:
        """The part as it was after the first ``n`` kept batches. The anchors have to be set
        again."""
        self.log = self.log[:n]
        self._asked = None
        self.again()


__all__ = ["NotRecovered", "NotReplayed", "Session", "WorkPart", "merged"]

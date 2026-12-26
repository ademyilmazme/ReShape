"""An NX session that stays open and answers questions about one part (report 43).

``NxJob`` runs a journal to its end. Editing a feature history takes hundreds of trials on the same
open part, and starting NX takes half a minute, so here the journal waits for questions
(``nx_journal.serve``): each is a small JSON file in the job's private folder, its answer another
one, and long rows of doubles lie beside them. NX works on a copy of the part; the original is read
once and never opened.

The methods are what ``reshape.native`` calls a session: they know features, numbers and points, and
nothing of NX in their names or answers. Rows go in and out as bytes of little-endian doubles. A
question that NX refuses raises ``NxJobError``; so does one whose session is gone (``lost``)."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .nx_batch import NxJob, NxJobError, NxResult
from .nx_script import script

START_S = 300.0  # until NX answers for the first time: it may wait a minute and more for a licence
ANSWER_S = 600.0  # one question at most
IDLE_S = 1800.0  # NX ends by itself when nobody asks for so long
PART = "part.prt"  # the private copy


def patient(call: Callable[[], Any]) -> Any:
    """Windows may refuse a file for a moment after it got its name: ask again for some seconds."""
    for _ in range(100):
        try:
            return call()
        except PermissionError:
            time.sleep(0.05)
    return call()


class NxSession:
    """A context manager: NX with a private copy of ``part`` open (see the module text).
    ``cancelled`` is asked while an answer is waited for."""

    def __init__(self, part: Path, run_journal: Path, *, name: str = "",
                 cancelled: Callable[[], bool] = lambda: False) -> None:  # fmt: skip
        self.source, self.exe, self.name = Path(part), run_journal, name or Path(part).stem
        self.cancelled = cancelled
        self.asked = self.started = 0
        self.log_folder: Path | None = None
        self._job: NxJob | None = None
        self._thread: threading.Thread | None = None
        self._result: NxResult | None = None
        self._error: BaseException | None = None
        self._over = threading.Event()
        self._n = 0
        self._saved = PART

    # -- its life --
    def __enter__(self) -> NxSession:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    @property
    def folder(self) -> Path:
        if self._job is None:
            raise NxJobError("nx_lost", "there is no NX session")
        return self._job.folder

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        self.stop()
        self._over, self._n, self._result, self._error = threading.Event(), 0, None, None
        self._job = NxJob(self.name)
        try:
            shutil.copyfile(self.source, self.folder / PART)
            self._thread = threading.Thread(target=self._run, name="nx-session", daemon=True)
            self._thread.start()
            self.started += 1
            self._until(lambda: self._job.record().get("stage") == "ready", START_S, "starting NX")
        except BaseException:
            self._over.set()
            self.stop()
            raise

    def _run(self) -> None:
        job, over = self._job, self._over
        try:
            self._result = job.run(self.exe, script(), {"job": "serve", "idle_s": IDLE_S},
                                   timeout_s=float("inf"), cancelled=over.is_set)  # fmt: skip
        except BaseException as exc:  # noqa: BLE001 - handed to whoever asks next
            self._error = exc

    def stop(self) -> None:
        """End NX: it is asked to, and stopped when it does not listen. The folder goes; the
        records of a session that failed are kept."""
        if self._job is None:
            return
        if self.alive:
            self._put("quit", {})
            self._thread.join(10.0)
            self._over.set()
            self._thread.join(60.0)
        if self._result is not None and not self._result.ok and not self._over.is_set():
            self.log_folder = self._job.keep()
        self._job.__exit__(None)
        self._job = self._thread = None

    def restart(self) -> None:
        """A new session on a fresh copy of the part."""
        self._over.set()
        self.start()

    # -- questions --
    def _until(self, ready: Callable[[], bool], limit_s: float, doing: str) -> None:
        begun, pause = time.monotonic(), 0.002
        while not ready():
            if not self.alive:
                self._gone(doing)
            if self.cancelled():
                self._over.set()
                raise NxJobError("cancelled", "it was cancelled")
            if time.monotonic() - begun > limit_s:
                self._over.set()
                raise NxJobError("timeout", f"NX gave no answer within {limit_s:.0f} s ({doing})")
            time.sleep(pause)
            pause = min(0.05, 1.2 * pause)

    def _gone(self, doing: str) -> None:
        if isinstance(self._error, NxJobError):
            raise self._error
        self.log_folder = self._job.keep()
        said = self._result.message if self._result is not None else str(self._error or "")
        code = self._result.code if self._result is not None else ""
        raise NxJobError(code or "nx_lost", f"NX ended while {doing}: {said}")

    def _put(self, what: str, question: Mapping[str, Any]) -> None:
        q = {"ask": what}
        for key, value in question.items():
            if isinstance(value, bytes | bytearray | memoryview):
                q[key] = f"{key}_{self._n}.in"
                (self.folder / q[key]).write_bytes(value)
            else:
                q[key] = value
        path = self.folder / f"ask_{self._n}.json"
        (new := path.with_suffix(".tmp")).write_text(json.dumps(q), encoding="ascii")
        patient(lambda: os.replace(new, path))

    def ask(self, what: str, limit_s: float = ANSWER_S, **question: Any) -> dict[str, Any]:
        """The answer to one question; ``rows`` in it are bytes."""
        if not self.alive:
            self._gone(f"nothing was asked before {what!r}")
        self._put(what, question)
        path = self.folder / f"say_{self._n}.json"
        self._until(path.exists, limit_s, f"it worked on {what!r}")
        out = json.loads(patient(lambda: path.read_text(encoding="ascii")))
        for old in (path, path.with_name(f"ask_{self._n}.json"),
                    *self.folder.glob(f"*_{self._n}.in")):  # fmt: skip
            patient(lambda old=old: old.unlink(missing_ok=True))
        self._n += 1
        self.asked += 1
        if not out.pop("done"):
            number = out.get("nx_code")
            raise NxJobError(out["code"], out["error"] + (f" (NX {number})" if number else ""))
        if rows := out.get("rows"):
            table = self.folder / rows
            out["rows"] = patient(table.read_bytes)
            patient(table.unlink)
        return out

    # -- what reshape.native calls a session --
    def open(self, file: str = PART) -> dict[str, Any]:
        """Open the part and update all of it once; how it differs then from the file."""
        self._saved = file
        return self.ask("open", file=file)

    def history(self) -> dict[str, Any]:
        return self.ask("history")["history"]

    def faces(self) -> list[dict[str, Any]]:
        return self.ask("faces")["faces"]

    def bind(self, rows: bytes) -> dict[str, Any]:
        """The face of every point (rows: point, outward normal): ``keys`` of the faces, ``rows``:
        number of the face, distance, agreement of the normals."""
        return self.ask("bind", points=rows)

    def anchors(self, points: bytes, of: Sequence[int], groups: Iterable[Sequence[str]],
                values: Sequence[str] = ()) -> dict[str, Any]:  # fmt: skip
        """The points whose feet every trial reports, the faces each may lie on, and the numbers
        whose values are reported with them. Answers with the feet as the part is now."""
        return self.ask("anchors", points=points, of=list(of), groups=[list(g) for g in groups],
                        values=list(values))  # fmt: skip

    def trial(self, edits: Sequence[Mapping[str, Any]], keep: bool = False) -> dict[str, Any]:
        return self.ask("trial", edits=list(edits), keep=keep)

    def sample(self, n: int, least: int = 2, seed: int = 0) -> dict[str, Any]:
        return self.ask("sample", n=n, least=least, seed=seed)

    def distances(self, points: bytes) -> bytes:
        return self.ask("distances", points=points)["rows"]

    def check(self) -> dict[str, Any]:
        """What the part is made of now, and every fault NX's own checks find in its solids."""
        out = self.ask("check")
        found = out.pop("examine", {})
        bad = found.get("invalid_bodies", 0)
        faults = [f"{what}: {n}" for what, n in found.get("faults", {}).items()]
        return {**out, "faults": faults + [f"{bad} invalid bodies"] * bool(bad),
                "remarks": [f"{what}: {n}" for what, n in found.get("remarks", {}).items()],
                "not_checked": found.get("not_run", [])}  # fmt: skip

    def hand(self, path: Path) -> str:
        """Lay a file beside the part; its name there."""
        name = f"{self.started}_{self._n}_{path.name}"
        shutil.copyfile(path, self.folder / name)
        return name

    def save_as(self, name: str) -> Path:
        """Save the part under another name; the file, which lies in the job's folder."""
        self._saved = f"{name}.prt"
        self.ask("save_as", file=self._saved)
        return self.folder / self._saved

    def write_step(self, name: str) -> Path:
        """The solids of the part, as it was last saved, as a STEP file."""
        self.ask("write_step", part=self._saved, file=name)
        return self.folder / name

    def close(self) -> None:
        self.ask("close")


__all__ = ["NxSession"]

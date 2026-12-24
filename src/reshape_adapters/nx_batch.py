"""One batch job of Siemens NX: checked before, run in a private folder, published last (report 40).

``run_journal.exe`` is a poor witness: it changes letters outside the ANSI code page on its command
line without a word, a part that could not be saved raises nothing, a finished session can end with
exit code 1, and what went wrong is on stderr or in a log file. So the work is done like this:

- **before NX starts** (a start takes half a minute to a minute and a half): the target can be
  written and replaced, its name is one NX accepts, the STEP files are complete;
- **private folder** with short ASCII names, which is also NX's working folder and its place for
  temporary files. The journal gets one JSON request; no path of the user is on a command line;
- **the journal reports** its stage and its result in ``result.json``. That decides; the exit
  code is only recorded. What the journal could not say is read from the messages and the log;
- **published last**: the finished part is copied next to the target and takes its place in one
  step. Until then an earlier part stays untouched, whatever happens;
- **on a failure** the request, the results and NX's messages are kept in a log folder.
"""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .process import kill_tree

LONGEST_PATH = 256  # characters of a part's whole path that NX 2506 still opens
LONGEST_FOLDER = 247  # characters of a folder's path that Windows makes
CREATE_NO_WINDOW = 0x08000000
DEVICES = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)$", re.IGNORECASE)
REFUSED = re.compile(r'[\x00-\x1f<>:"/\\|?*`]')  # in a name: by Windows, the last one by NX
PREFIX = "reshape_nx_"
KEPT_LOGS = 10
STALE_S = 2 * 86400.0  # a job folder this old was left by a process that was killed

#: NX error numbers that say what is wrong with a file
NX_CODES = {
    640010: "nx_save_failed", 640120: "disk_full", 1020120: "disk_full",
    640005: "target_name", 1020005: "target_name", 1020123: "target_name",
    640162: "target_path_too_long", 1020162: "target_path_too_long",
    640016: "target_locked", 640128: "target_locked", 1020004: "target_exists",
    640017: "part_damaged", 640150: "part_damaged", 580143: "part_damaged",
}  # fmt: skip
#: what NX's messages and its log say when the journal could not, in this order
TEXT_RULES = (
    ("nx_licence", r"failed to initialize UFUN|License Server Connection Error"
                   r"|Licensing Toolkit error"),
    ("nx_crash", r"\*\*\* EXCEPTION: O/S ERROR: signal|\+\+\+ Exception c0000005"),
    ("journal_not_found", r"File open failed"),
    ("journal_error", r"Journal execution results for|Python interpreter reported following error"),
)  # fmt: skip
#: licence errors: 949900 plus the (negative) number of the licence manager
LICENCE = {
    949899: "no licence file was found",
    949896: "all licences are in use",
    949895: "the licence does not include what NX needs to run in batch",
    949890: "the licence has expired",
    949885: "the licence server cannot be reached",
    949804: "the licence server is down or does not answer",
}
HINTS = {
    "nx_licence": "Start NX once to see whether it gets its licence, then export again.",
    "nx_crash": "NX itself failed. Export again; if it happens again, send the log folder.",
    "timeout": "Export again when the computer is less busy.",
    "target_locked": "Close it in the program that has it open.",
    "target_read_only": "Choose another name, or remove the write protection.",
    "target_folder": "Choose a folder you may write to.",
    "job_folder": "Check the folder for temporary files (TEMP): it must exist and be writable.",
    "target_name": "Choose another name.",
    "target_path_too_long": "Choose a shorter name or a folder nearer to the drive.",
    "disk_full": "Free some space on the drive.",
}


class NxJobError(Exception):
    """Why a job could not be done: ``code`` for programs, the text and the ``hint`` for people."""

    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.hint = hint or HINTS.get(code, "")


def trouble(exc: OSError, what: str, code: str) -> NxJobError:
    """What Windows said while ``what``: the drive is full, or ``code``."""
    full = getattr(exc, "winerror", None) in (39, 112) or exc.errno == errno.ENOSPC
    return NxJobError("disk_full" if full else code, f"{what}: {exc.strerror or exc}")


# -- before NX starts -------------------------------------------------------------------------
def check_target(target: str | os.PathLike[str]) -> Path:
    """The path of the part to write: one NX accepts, in a folder that can be written, and an
    earlier part there can be replaced. Creates the folder. Raises ``NxJobError``."""
    name = os.path.basename(os.fspath(target))  # before Windows makes a device of "con.prt"
    stem = name[:-4] if name.lower().endswith(".prt") else name
    if (not stem or stem != stem.strip() or REFUSED.search(stem) or stem.lower().endswith(".prt")
            or DEVICES.match(stem.split(".")[0])):  # fmt: skip
        raise NxJobError("target_name", f"NX does not accept the part name {name!r}")
    p = Path(os.path.abspath(target))
    if stem == name:
        p = p.with_name(name + ".prt")
    if len(str(p)) > LONGEST_PATH:
        raise NxJobError("target_path_too_long", f"the path of the part has {len(str(p))} "
                         f"characters; NX opens at most {LONGEST_PATH}")  # fmt: skip
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, probe = _unfinished(p)
        os.close(fd)
        os.unlink(probe)
    except OSError as exc:
        if len(str(p.parent)) > LONGEST_FOLDER:
            raise NxJobError("target_path_too_long", f"the path of the folder {p.parent} is too "
                             "long for Windows") from exc  # fmt: skip
        raise trouble(exc, f"cannot write into {p.parent}", "target_folder") from exc
    if p.is_dir():
        raise NxJobError("target_name", f"{p} is a folder")
    if p.exists():
        try:
            with open(p, "r+b"):
                pass
        except OSError as exc:
            read_only = not os.stat(p).st_mode & 0o200
            raise NxJobError("target_read_only" if read_only else "target_locked",
                             f"cannot replace {p}: {exc.strerror or exc}") from exc  # fmt: skip
    return p


def check_step(step: str | os.PathLike[str]) -> None:
    """NX imports a missing or cut STEP file without an error: no body, or a wrong one."""
    try:
        size = os.stat(step).st_size
        with open(step, "rb") as f:
            head = f.read(256)
            f.seek(max(0, size - 256))
            tail = f.read()
    except OSError as exc:
        raise NxJobError("step_missing", f"cannot read {step}: {exc.strerror or exc}") from exc
    if b"ISO-10303-21;" not in head or b"END-ISO-10303-21;" not in tail:
        raise NxJobError("step_incomplete", f"{step} is not a complete STEP file")


# -- running it -------------------------------------------------------------------------------
def job_environment(folder: Path) -> dict[str, str]:
    """The user's environment without what a Python, Qt or packaged parent put there. NX's
    temporary files and its log go to ``folder``. Licence settings stay as they are."""
    drop = ("PYTHON", "_PYI", "_MEI", "QT_", "QML", "PYSIDE", "TCL_", "TK_", "CONDA", "OMP_",
            "MKL_", "KMP_")  # fmt: skip
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(drop)}
    bundled = os.path.normcase(getattr(sys, "_MEIPASS", "") or "")
    if bundled:
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                      if not os.path.normcase(p).startswith(bundled))  # fmt: skip
    folder.mkdir(exist_ok=True)
    env.update(UGII_TMP_DIR=str(folder), UGII_KEEP_SYSTEM_LOG="yes",
               PYTHONIOENCODING="utf-8:backslashreplace")  # fmt: skip
    return env


def decode(data: bytes) -> str:
    """NX mixes UTF-8 and ANSI bytes in its messages: never fail on them."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("mbcs" if os.name == "nt" else "latin-1", errors="replace")


@dataclass(frozen=True, slots=True)
class NxResult:
    """What NX said: ``record`` is the journal's ``result.json`` (its last state when NX was
    stopped); ``ok`` only when the journal says so."""

    ok: bool
    code: str = ""
    message: str = ""
    record: dict[str, Any] = field(default_factory=dict)
    exit_code: int | None = None
    seconds: float = 0.0


class NxJob:
    """One NX session in its own folder, as a context manager: the folder is removed at the
    end, after its records were kept if NX ran and the job failed, or ``keep`` was called."""

    def __init__(self, name: str) -> None:
        root = Path(tempfile.gettempdir())
        for old in root.glob(PREFIX + "*"):
            try:
                if old.is_dir() and time.time() - old.stat().st_mtime > STALE_S:
                    shutil.rmtree(old, ignore_errors=True)
            except OSError:
                pass
        self.name = name
        self.folder = Path(tempfile.mkdtemp(prefix=PREFIX))
        self.log_folder: Path | None = None
        self._result: NxResult | None = None
        self._stages: Mapping[str, str] = {}

    def __enter__(self) -> NxJob:
        return self

    def __exit__(self, kind: Any, *_rest: Any) -> None:
        ran = self._result is not None
        if ran and (kind is not None or not self._result.ok) and self.log_folder is None:
            self.keep()
        for _ in range(20):  # NX's last files are released a moment after it ended
            shutil.rmtree(self.folder, ignore_errors=True)
            if not self.folder.exists():
                break
            time.sleep(0.25)

    def run(self, exe: Path, journal: str, request: Mapping[str, Any],
            files: Mapping[str, Path] | None = None, *, timeout_s: float,
            stages: Mapping[str, str] | None = None,
            on_stage: Callable[[str, float], None] | None = None,
            cancelled: Callable[[], bool] = lambda: False) -> NxResult:  # fmt: skip
        """Run ``journal`` with ``request`` (a JSON object) in the folder, where copies of
        ``files`` lie under the given names. ``on_stage(stage, seconds)`` follows the journal's
        own account of what it is doing and how far it is, called by the names for people in
        ``stages``."""
        self._stages = stages or {}
        for name, path in (files or {}).items():
            shutil.copyfile(path, self.folder / name)
        (self.folder / "job.py").write_text(journal, encoding="utf-8")
        (self.folder / "request.json").write_text(json.dumps(dict(request)), encoding="ascii")
        start = time.monotonic()
        code, why = self._wait([str(exe), "job.py", "-args", "request.json"], timeout_s,
                               on_stage, cancelled)  # fmt: skip
        record = self.record()
        kind, message = self._judge(code, why, record, timeout_s)
        self._result = NxResult(not kind, kind, message, record, code,
                                round(time.monotonic() - start, 2))  # fmt: skip
        return self._result

    def record(self) -> dict[str, Any]:
        """The journal's own account so far."""
        try:
            out = json.loads((self.folder / "result.json").read_text(encoding="utf-8"))
        except OSError, ValueError:
            return {}
        return out if isinstance(out, dict) else {}

    def _wait(self, cmd: list[str], timeout_s: float, on_stage, cancelled):
        """(exit code, "") or (None, "timeout" | "cancelled"). Messages go to files: nothing
        to decode on the way, nothing a descendant could hold open."""
        start, seen = time.monotonic(), ("", "")
        with (open(self.folder / "stdout.txt", "wb") as out,
              open(self.folder / "stderr.txt", "wb") as err):  # fmt: skip
            env = job_environment(self.folder / "nx_tmp")
            try:
                p = subprocess.Popen(  # noqa: S603 - a fixed argument list, no shell
                    cmd, cwd=self.folder, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                    creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)  # fmt: skip
            except OSError as exc:
                raise NxJobError("nx_start", f"cannot start {cmd[0]}: {exc.strerror}") from exc
            try:
                while True:
                    try:
                        return p.wait(0.2), ""
                    except subprocess.TimeoutExpired:
                        spent = time.monotonic() - start
                    if on_stage is not None:
                        record = self.record()
                        stage, detail = (str(record.get(k) or "") for k in ("stage", "detail"))
                        if stage and (stage, detail) != seen:
                            seen = stage, detail
                            said = self._stages.get(stage, stage)
                            on_stage(f"{said} ({detail})" if detail else said, spent)
                    why = "cancelled" if cancelled() else "timeout" if spent > timeout_s else ""
                    if why:
                        return None, why
            finally:  # also when this process is interrupted, or whom it tells the stages is gone
                if p.poll() is None:
                    self._stop(p)

    @staticmethod
    def _stop(p: subprocess.Popen[bytes]) -> None:
        try:
            kill_tree(p.pid)
        except subprocess.TimeoutExpired:
            pass
        p.kill()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            pass

    def messages(self) -> str:
        """NX's messages and the end of its log."""
        files = [self.folder / "stderr.txt", self.folder / "stdout.txt"]
        logs = sorted((self.folder / "nx_tmp").glob("*.syslog"), key=lambda p: p.stat().st_mtime)
        parts = [f.read_bytes() for f in files if f.is_file()]
        return "\n".join(decode(b) for b in parts + [p.read_bytes()[-200_000:] for p in logs[-1:]])

    def _judge(self, code: int | None, why: str, record: dict[str, Any],
               timeout_s: float) -> tuple[str, str]:  # fmt: skip
        last = str(record.get("stage") or "starting NX")
        last = self._stages.get(last, last)
        if why == "cancelled":
            return why, f"the export was cancelled (last step: {last})"
        if why == "timeout":
            return why, f"NX did not finish within {timeout_s:.0f} s (last step: {last})"
        if record.get("ok"):  # saved, closed and opened again inside NX; it can still end with 1
            return "", ""
        if record.get("error"):
            number = record.get("nx_code")
            kind = NX_CODES.get(number) or record.get("code") or "nx_error"
            return kind, f"{last}: {record['error']}" + (f" (NX {number})" if number else "")
        text = self.messages()
        for kind, pattern in TEXT_RULES:
            if m := re.search(pattern, text):
                begin = text.rfind("\n", 0, m.start()) + 1
                said = " ".join(text[begin : begin + 400].split())
                if kind == "nx_licence":
                    numbers = [int(n) for n in re.findall(r"\b(949\d{3})\b", text)]
                    known = next((LICENCE[n] for n in numbers if n in LICENCE), "")
                    said = f"NX did not get a licence{': ' + known if known else ''} ({said})"
                return kind, f"{said} (exit code {code}, last step: {last})"
        if code is not None and (code < 0 or code >= 0x80000000):  # a fault leaves no text
            return "nx_crash", (f"NX ended with the Windows error {code & 0xFFFFFFFF:#010x} "
                                f"(last step: {last})")  # fmt: skip
        said = next((s for s in map(str.strip, reversed(text.splitlines())) if s), "")[:200]
        return "nx_no_result", (f"NX ended with exit code {code} without a result (last step: "
                                f"{last}{', last message: ' + said if said else ''})")  # fmt: skip

    # -- afterwards --
    def publish(self, name: str, target: Path) -> Path:
        """Put the job's file ``name`` in the place of ``target``: an earlier file stays until
        the new one is complete. Returns where it is now (``replace_file``)."""
        source = self.folder / name
        if not source.is_file():
            raise NxJobError("nx_no_result", f"NX wrote no {name}")
        return replace_file(source, target)

    def keep(self) -> Path | None:
        """Copy the job's records to the log folder (the newest ``KEPT_LOGS`` are kept), once."""
        if self.log_folder is not None:
            return self.log_folder
        root = log_root() / "nx"
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", self.name)[:40]
        out = root / f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_{stem}"
        try:
            out.mkdir(parents=True, exist_ok=True)
            for pattern in ("*.json", "*.txt", "*.log", "job.py", "nx_tmp/*.syslog"):
                for p in self.folder.glob(pattern):
                    shutil.copy2(p, out / p.name)
            for old in sorted(p for p in root.iterdir() if p.is_dir())[:-KEPT_LOGS]:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:  # a log that cannot be written must not hide the failure itself
            return None
        self.log_folder = out
        return out


def _unfinished(target: Path) -> tuple[int, str]:
    """A new file beside ``target``, open, for what becomes ``target`` when it is complete. Its name
    of 8 letters fits wherever the path of a part does."""
    return tempfile.mkstemp(prefix="", dir=target.parent)


def replace_file(source: Path, target: Path) -> Path:
    """Copy ``source`` beside ``target`` and rename it over ``target`` in one step. A target that
    another program holds stays as it is; the new file is then ``<name>_new1`` (or 2, …) beside
    it. Returns where the new file is."""
    part = ""
    try:
        fd, part = _unfinished(target)
        with open(source, "rb") as s, open(fd, "wb") as d:
            shutil.copyfileobj(s, d, 1 << 20)
            d.flush()
            os.fsync(d.fileno())
        for wait in (0.0, 0.2, 0.5, 1.0, 2.0):  # a virus scanner or a preview holds it briefly
            time.sleep(wait)
            with suppress(PermissionError):
                os.replace(part, target)
                return target
        k = 1
        while (other := target.with_name(f"{target.stem}_new{k}{target.suffix}")).exists():
            k += 1
        os.replace(part, other)
        return other
    except OSError as exc:
        raise trouble(exc, f"cannot write {target}", "target_folder") from exc
    finally:
        with suppress(OSError):  # it is gone when all went well
            os.unlink(part)


def log_root() -> Path:
    """Where ReShape keeps the records of failed CAD exports."""
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path(tempfile.gettempdir())) / "ReShape" / "logs"


__all__ = [
    "HINTS",
    "LONGEST_PATH",
    "NxJob",
    "NxJobError",
    "NxResult",
    "check_step",
    "check_target",
    "decode",
    "job_environment",
    "log_root",
    "replace_file",
    "trouble",
]

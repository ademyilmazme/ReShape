# ruff: noqa: E501
"""Exporting a result: STEP and BREP (``reshape.api.export_bodies``: the whole result or the
selected bodies) and Siemens NX parts through the ``reshape_adapters`` NX adapter, which the GUI
runs as a subprocess: its stages are shown as they come, Cancel first asks it to end NX and to
clean up, and the whole process tree is ended if that does not happen or the time is over.

Two NX exports, never confused in what the GUI reports:

- **imported solid**: the B-Rep imported into a new part (``adapters nx``), measured inside NX
  against ReShape's solid and back. Not a parametric model.
- **feature tree**: the ReShape feature history built as native NX features (``adapters nx
  --features``): sketches with dimensions and Extrude or Revolve, holes, blends and patterns, or
  an imported body as base when no sketch base was recovered; measured like the imported solid.
  Called a native, editable feature tree only when its base is a sketch feature. If nothing was
  recognised or NX could not build a feature, the part holds the solid without features, and the
  outcome says so.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from .workers import adapter_command, adapter_env, run_command

NX_TIMEOUT_S = 1500.0  # the adapter ends by itself before: recognition 300 s, NX 600 + 420 s
CANCEL_GRACE_S = 40.0  # for the adapter to end NX and to remove its files
STAGE = "stage: "  # what begins a line in which the adapter says what it is doing
DIRECT_EDITS = ("In NX its faces can be changed with Move Face, Offset Region, Resize Face, Resize "
                "Blend and Delete Face; it has no feature history.")  # fmt: skip
RECORDS = "Records of this export (NX's messages, the request): "
SHOWN = 12  # numbers of one feature that are listed; NX lists them all
EXPRESSIONS = "Each number can be changed in NX: Tools > Expressions, or a double click on its feature."


def nx_command(step: str, out: str, *, features: bool = False, feature_graph: str | None = None,
               tier: str = "standard") -> list[str]:  # fmt: skip
    """The adapter command line."""
    cmd = [*adapter_command(), "nx", "--step", str(step), "--out", str(out)]
    if features:
        cmd += ["--features", "--tier", tier]
        if feature_graph:
            cmd += ["--feature-graph", str(feature_graph)]
    return cmd


@dataclass(frozen=True, slots=True)
class NxOutcome:
    """What an NX export produced. ``ok``: a part was written. ``kind``: ``imported solid``,
    ``native feature tree``, ``imported body with features``, ``imported solid only`` (features were
    asked for, the part has none) or ``""``. ``summary``: one line; ``detail``: the lines for the
    message log. ``state``: the key of its colour: ``success``, ``inconclusive`` (a part was written,
    but not everything about it could be checked, or it has no features, or it is beside the earlier
    part because another program holds that one), ``cancelled`` or ``failed``."""

    ok: bool
    kind: str
    summary: str
    detail: str
    prt: str | None = None
    state: str = "failed"


def payload(text: str) -> dict[str, Any] | None:
    """The adapter's JSON record in what it wrote."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _failure(data: dict[str, Any]) -> NxOutcome:
    """No part was written: why, what can be done about it, and what the export left as it was."""
    message, state = data.get("message") or "no reason was given", "failed"
    summary = f"NX export failed: {message}"
    if data.get("code") == "cancelled":
        state, summary = "cancelled", "NX export cancelled"
    lines = [message, data.get("hint")]
    if data.get("earlier_part"):
        lines.append(f"The earlier part {data['earlier_part']} was left as it was.")
    if data.get("log_folder") and state == "failed":
        lines.append(f"{RECORDS}{data['log_folder']}")
    return NxOutcome(False, "", summary, "\n".join(s for s in lines if s), state=state)


def _checked(data: dict[str, Any]) -> tuple[str, str, list[str]]:
    """How far the part was checked: for the summary, as the state, and in lines."""
    verified = data.get("verified")
    lines = [f"{'Verified' if verified else 'Not fully checked'}: {data.get('message')}",
             *(f"Note: {r}" for r in (data.get("checks") or {}).get("remarks", []))]  # fmt: skip
    if data.get("log_folder"):  # of a job that failed before another one made the part
        lines.append(f"{RECORDS}{data['log_folder']}")
    head = "verified" if verified else "not fully checked"
    if data.get("code"):  # the part is there, but not where it was to be
        head += f", saved as {Path(data['prt']).name}: {Path(data['earlier_part']).name} is in use"
        lines.append(data.get("hint") or "")
        return head, "inconclusive", lines
    return head, "success" if verified else "inconclusive", lines


def _imported_solid(data: dict[str, Any]) -> NxOutcome:
    prt, (head, state, checked) = data["prt"], _checked(data)
    lines = [f"NX part {prt}: the imported solid (B-Rep), not a parametric model.",
             *checked, DIRECT_EDITS]  # fmt: skip
    return NxOutcome(True, "imported solid", f"NX part written: imported solid (not parametric), {head}",
                     "\n".join(lines), prt, state)  # fmt: skip


def _feature_tree(data: dict[str, Any]) -> NxOutcome:
    """The part with features, or the solid that had to do without them."""
    prt, (head, state, checked) = data["prt"], _checked(data)
    if not data.get("native"):
        why = (data.get("checks") or {}).get("without_features") or "none were built"
        lines = [f"NX part {prt}: the imported solid (B-Rep), not a parametric model.", *checked,
                 DIRECT_EDITS]  # fmt: skip
        return NxOutcome(True, "imported solid only", f"NX part written without features ({why}), {head}",
                         "\n".join(lines), prt, "inconclusive")  # fmt: skip
    rows = data["record"]["features"]
    base, more = rows[0], len(rows) - 1
    others = f"{more} feature{'s' * (more != 1)}"
    if base["kind"] == "imported_body":
        kind = "imported body with features"
        summary = f"imported body + {others} (the base is not parametric)"
    else:
        kind = "native feature tree"
        summary = f"native, editable feature tree ({base['way']} base{f' + {others}' if more else ''})"
    lines = [f"NX part {prt}", *checked, "Features in NX:"]
    for row in rows:
        numbers = {**row.get("numbers", {}), **(row.get("sketch") or {}).get("dimensions", {})}
        said = [f"{name[len(row['name']) + 1:]} {value:.6g}" for name, value in numbers.items()]
        rest = [f"and {len(said) - SHOWN} more"] if len(said) > SHOWN else []
        lines.append(", ".join([f"  {row['name']}: {row['way']}", *said[:SHOWN], *rest]))
    edits = data["record"].get("edits") or {}
    lines += [f"NX does not accept {change} ({why})" for change, why in edits.get("refused", {}).items()]
    if edits.get("idle"):
        lines.append(f"Changing {', '.join(edits['idle'])} has no effect on the part now: a side of "
                     "a profile that lies in the open, or inside the body where something was added.")
    lines.append(EXPRESSIONS)
    return NxOutcome(True, kind, f"NX part written: {summary}, {head}", "\n".join(lines), prt, state)


def nx_outcome(code: int | None, text: str, *, features: bool) -> NxOutcome:
    """Read the adapter's exit code and JSON record into an ``NxOutcome``."""
    if code is None:
        reason = text.split(":", 1)[0] if text else "stopped"
        state = "cancelled" if reason == "cancelled" else "failed"
        return NxOutcome(False, "", f"NX export {reason}", text[-2000:], state=state)
    data = payload(text)
    if data is None:
        return NxOutcome(False, "", "NX export failed: the adapter wrote no result", text[-2000:])
    if not data.get("prt"):
        return _failure(data)
    return _feature_tree(data) if features else _imported_solid(data)


class NxThread(QThread):
    """Runs the NX adapter in a subprocess with a hard timeout. ``cancel`` asks it to end NX and
    to remove its files, and ends the process tree if it does not. ``stage``: what the adapter
    said last about what it is doing. ``read``: makes the outcome of its exit code and what it
    wrote. Signals ``finished_export(NxOutcome)``."""

    finished_export = Signal(object)

    def __init__(self, command: list[str], read: Callable[[int | None, str], NxOutcome],
                 timeout_s: float, parent: Any = None) -> None:  # fmt: skip
        super().__init__(parent)
        self._command, self._read, self._timeout_s = command, read, timeout_s
        self._cancelled = False
        self.stage = ""

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def _line(self, text: str) -> None:
        if text.startswith(STAGE):
            self.stage = text[len(STAGE) :]

    def run(self) -> None:
        asked = 0.0
        with tempfile.TemporaryDirectory(
            prefix="reshape_cancel_", ignore_cleanup_errors=True
        ) as folder:
            wish = Path(folder) / "cancel"

            def give_up() -> bool:
                nonlocal asked
                if not self._cancelled:
                    return False
                if not asked:
                    wish.touch()
                    asked = time.monotonic()
                return time.monotonic() - asked > CANCEL_GRACE_S

            try:
                code, text = run_command([*self._command, "--cancel-file", str(wish)], self._timeout_s,
                                         give_up, env=adapter_env(), on_line=self._line)  # fmt: skip
            except OSError as exc:
                self.finished_export.emit(NxOutcome(False, "", f"cannot start the NX adapter: {exc}", str(exc)))
                return
        self.finished_export.emit(self._read(code, text))


class NxExportThread(NxThread):
    """An NX part of a result: the imported solid, or with ``features`` its features."""

    def __init__(self, step: str, out: str, *, features: bool = False, feature_graph: str | None = None,
                 tier: str = "standard", timeout_s: float = NX_TIMEOUT_S, parent: Any = None) -> None:  # fmt: skip
        command = nx_command(step, out, features=features, feature_graph=feature_graph, tier=tier)
        super().__init__(command, lambda code, text: nx_outcome(code, text, features=features), timeout_s, parent)


__all__ = ["NX_TIMEOUT_S", "NxExportThread", "NxOutcome", "NxThread", "nx_command", "nx_outcome", "payload"]

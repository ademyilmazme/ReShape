# ruff: noqa: E501
"""Exporting a result: STEP and BREP (``reshape.api.export_bodies``: the whole result or the
selected bodies) and Siemens NX parts through the ``reshape_adapters`` NX adapter, which the GUI
runs as a subprocess: its stages are shown as they come, Cancel first asks it to end NX and to
clean up, and the whole process tree is ended if that does not happen or the time is over.

Two NX exports, never confused in what the GUI reports:

- **imported solid**: the B-Rep imported into a new part (``adapters nx``), measured inside NX
  against ReShape's solid and back. Not a parametric model.
- **feature tree**: the ReShape feature history built as native NX features (``adapters nx
  --features``): a sketch with Extrude or Revolve as base, then edge blends, holes and circular
  patterns, or an imported body as base when no sketch base was recovered. Verified by comparing
  NX's body with the ReShape solid. Called a native, editable feature tree only when it is verified
  and its base is a sketch feature.
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from .workers import adapter_command, adapter_env, run_command

NX_TIMEOUT_S = 900.0  # the adapter ends NX by itself long before that
CANCEL_GRACE_S = 40.0  # for the adapter to end NX and to remove its files
STAGE = "stage: "  # what begins a line in which the adapter says what it is doing
DIRECT_EDITS = ("In NX its faces can be changed with Move Face, Offset Region, Resize Face, Resize "
                "Blend and Delete Face; it has no feature history.")  # fmt: skip
BASE_NAMES = {"extrude": "Extrude", "revolve": "Revolve", "imported_body": "imported body"}
FEATURE_NAMES = {
    "fillet": "Edge Blend",
    "hole": "Hole (extruded cut)",
    "pattern_circular": "Circular Pattern",
}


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
    """What an NX export produced. ``ok``: a verified part was written. ``kind``: ``imported
    solid``, ``native feature tree``, ``imported body with features``, ``imported solid only``
    or ``""``. ``summary``: one line; ``detail``: the lines for the message log. ``state``: the
    key of its colour: ``success``, ``inconclusive`` (a part was written, not everything about
    it could be checked), ``cancelled`` or ``failed``."""

    ok: bool
    kind: str
    summary: str
    detail: str
    prt: str | None = None
    state: str = "failed"


def _payload(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _feature_lines(
    history: dict[str, Any], record: dict[str, Any]
) -> tuple[str, list[str], list[str]]:
    feats = history.get("features") or []
    base = BASE_NAMES.get(feats[0]["kind"], feats[0]["kind"]) if feats else "none"
    rest = [FEATURE_NAMES.get(f["kind"], f["kind"]) for f in feats[1:]]
    built = [f"{f.get('nx_type') or '?'} {f.get('nx_name') or ''}".strip()
             for f in record.get("features", []) if f.get("built")]  # fmt: skip
    return base, rest, built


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
        lines.append(f"Records of this export (NX's messages, the request): {data['log_folder']}")
    return NxOutcome(False, "", summary, "\n".join(s for s in lines if s), state=state)


def _imported_solid(data: dict[str, Any]) -> NxOutcome:
    prt, verified = data["prt"], data.get("verified")
    head = "verified" if verified else "not fully checked"
    lines = [f"NX part {prt}: the imported solid (B-Rep), not a parametric model.",
             f"{'Verified' if verified else 'Not fully checked'}: {data.get('message')}",
             *(f"Note: {r}" for r in (data.get("checks") or {}).get("remarks", [])),
             DIRECT_EDITS]  # fmt: skip
    return NxOutcome(True, "imported solid", f"NX part written: imported solid (not parametric), {head}",
                     "\n".join(lines), prt, "success" if verified else "inconclusive")  # fmt: skip


def nx_outcome(code: int | None, text: str, *, features: bool) -> NxOutcome:
    """Read the adapter's exit code and JSON record into an ``NxOutcome``."""
    if code is None:
        reason = text.split(":", 1)[0] if text else "stopped"
        state = "cancelled" if reason == "cancelled" else "failed"
        return NxOutcome(False, "", f"NX export {reason}", text[-2000:], state=state)
    data = _payload(text)
    if data is None:
        return NxOutcome(False, "", "NX export failed: the adapter wrote no result", text[-2000:])
    record, checks = data.get("record") or {}, data.get("checks") or {}
    prt = data.get("prt")
    if data.get("code"):
        return _failure(data)
    if not data.get("available"):
        return NxOutcome(
            False,
            "",
            "NX export not possible: Siemens NX (run_journal.exe) was not found",
            text[-2000:],
        )
    if "error" in record:
        return NxOutcome(
            False, "", f"NX export failed: {record['error']}", json.dumps(record, indent=1)[-2000:]
        )
    if not features:
        return _imported_solid(data) if prt else _failure(data)
    history = data.get("history") or {}
    base, rest, built = _feature_lines(history, record)
    tree = f"base: {base}" + (f"; features: {', '.join(rest)}" if rest else "; no further features")
    nx_lines = "NX features: " + (", ".join(built) if built else "none")
    if not data.get("verified"):
        why = checks.get("reason") or "not verified"
        errors = checks.get("errors") or []
        detail = (f"Feature tree not verified ({why}); it is not reported as a parametric export.\n{tree}\n{nx_lines}"
                  + (f"\nNX errors: {errors}" if errors else ""))  # fmt: skip
        return NxOutcome(False, "", f"NX feature tree not verified: {why}", detail, prt)
    dist = (checks.get("vs_input") or {}).get("distance_mm")
    verified = (
        f"Verified: one NX solid within {checks.get('tolerance_mm', 0):.3g} mm of the ReShape solid"
        + (f" (largest distance {dist:.2e} mm)." if dist is not None else ".")
    )
    if base in ("Extrude", "Revolve"):
        kind = "native feature tree"
        extra = f" + {len(rest)} feature{'s' * (len(rest) != 1)}" if rest else ""
        summary = f"NX part written: native, editable feature tree ({base} base{extra}), verified"
    elif rest:
        kind = "imported body with features"
        summary = f"NX part written: imported body + {len(rest)} native feature{'s' * (len(rest) != 1)} (the base is not parametric), verified"
    else:
        kind = "imported solid only"
        summary = "NX part written: imported solid only, no parametric features were recovered"
    return NxOutcome(
        True, kind, summary, f"NX part {prt}\n{tree}\n{nx_lines}\n{verified}", prt, "success"
    )


class NxExportThread(QThread):
    """Runs the NX adapter in a subprocess with a hard timeout. ``cancel`` asks it to end NX and
    to remove its files, and ends the process tree if it does not. ``stage``: what the adapter
    said last about what it is doing. Signals ``finished_export(NxOutcome)``."""

    finished_export = Signal(object)

    def __init__(self, step: str, out: str, *, features: bool = False, feature_graph: str | None = None,
                 tier: str = "standard", timeout_s: float = NX_TIMEOUT_S, parent: Any = None) -> None:  # fmt: skip
        super().__init__(parent)
        self.step, self.out, self.features = step, out, features
        self._command = nx_command(
            step, out, features=features, feature_graph=feature_graph, tier=tier
        )
        self._timeout_s = timeout_s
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
                self.finished_export.emit(
                    NxOutcome(False, "", f"cannot start the NX export: {exc}", str(exc))
                )
                return
        self.finished_export.emit(nx_outcome(code, text, features=self.features))


__all__ = ["NX_TIMEOUT_S", "NxExportThread", "NxOutcome", "nx_command", "nx_outcome"]

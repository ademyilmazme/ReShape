# ruff: noqa: E501
"""Exporting a result: STEP and BREP (``reshape.api.export_bodies``: the whole result or the
selected bodies) and Siemens NX parts through the ``reshape_adapters`` NX adapter, which the GUI
runs as a subprocess (hard timeout, cancel, the NX process tree is ended with it).

Two NX exports, never confused in what the GUI reports:

- **imported solid**: the B-Rep imported into a new part (``adapters nx``); NX's volume, area and
  face count are compared with the STEP. Not a parametric model.
- **feature tree**: the ReShape feature history built as native NX features (``adapters nx
  --features``): a sketch with Extrude or Revolve as base, then edge blends, holes and circular
  patterns, or an imported body as base when no sketch base was recovered. Verified by comparing
  NX's body with the ReShape solid. Called a native, editable feature tree only when it is verified
  and its base is a sketch feature.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QThread, Signal

from .workers import adapter_command, adapter_env, run_command

NX_TIMEOUT_S = 900.0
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
    or ``""``. ``summary``: one line; ``detail``: the lines for the message log."""

    ok: bool
    kind: str
    summary: str
    detail: str
    prt: str | None = None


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


def nx_outcome(code: int | None, text: str, *, features: bool) -> NxOutcome:
    """Read the adapter's exit code and JSON record into an ``NxOutcome``."""
    if code is None:
        reason = text.split(":", 1)[0] if text else "stopped"
        return NxOutcome(False, "", f"NX export {reason}", text[-2000:])
    data = _payload(text)
    if data is None:
        return NxOutcome(False, "", "NX export failed: the adapter wrote no result", text[-2000:])
    record, checks = data.get("record") or {}, data.get("checks") or {}
    prt = data.get("prt")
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
        if data.get("verified"):
            detail = (f"NX part {prt}: the imported solid (B-Rep), not a parametric model.\n"
                      f"Verified: {checks.get('n_solid_bodies')} solid, {checks.get('faces_nx')} faces "
                      f"(STEP {checks.get('faces_step')}), volume difference {checks.get('volume_rel_diff', 0):.2e}, "
                      f"area difference {checks.get('area_rel_diff', 0):.2e} (relative).")  # fmt: skip
            return NxOutcome(
                True,
                "imported solid",
                "NX part written: imported solid (not parametric), verified",
                detail,
                prt,
            )
        why = checks.get("reason") or json.dumps(checks)
        return NxOutcome(
            False,
            "",
            f"NX import not verified: {why}",
            f"The part does not match the STEP; it is not reported as an export.\n{json.dumps(checks, indent=1)}",
            prt,
        )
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
    return NxOutcome(True, kind, summary, f"NX part {prt}\n{tree}\n{nx_lines}\n{verified}", prt)


class NxExportThread(QThread):
    """Runs the NX adapter in a subprocess with a hard timeout; ``cancel`` ends it and the NX
    process tree. Signals ``finished_export(NxOutcome)``."""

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

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        try:
            code, text = run_command(
                self._command, self._timeout_s, lambda: self._cancelled, env=adapter_env()
            )
        except OSError as exc:
            self.finished_export.emit(
                NxOutcome(False, "", f"cannot start the NX export: {exc}", str(exc))
            )
            return
        self.finished_export.emit(nx_outcome(code, text, features=self.features))


__all__ = ["NX_TIMEOUT_S", "NxExportThread", "NxOutcome", "nx_command", "nx_outcome"]

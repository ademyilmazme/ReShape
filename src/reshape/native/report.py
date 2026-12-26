"""The files that say what was done to a feature history and what is known of the part: a record
for programs (``report.json``), a text for people (``report.md``), and the history before and after
(``history_before.json``, ``history_after.json``)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .service import LABELS, Outcome

SCHEMA, VERSION = "reshape.native_report", 1
NAMES = {
    "feature": "features", "internal feature": "internal features", "dependency": "dependencies",
    "selection rule": "selections of edges and curves", "number": "numbers",
    "hidden number": "numbers the system keeps for itself", "formula": "formulas",
    "sketch relation": "sketch relations", "sketch dimension": "sketch dimensions",
    "sketch freedom": "sketches as fully or freely defined as before",
}  # fmt: skip


def record(outcome: Outcome) -> dict[str, Any]:
    """Everything, for programs."""
    return {"schema": SCHEMA, "version": VERSION, "ok": outcome.ok, "code": outcome.code,
            "message": outcome.message, "level": outcome.level, "label": outcome.label,
            "label_means": LABELS.get(outcome.label, ""), **outcome.report}  # fmt: skip


def _table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    rows = [[str(c).replace("|", "/") for c in row] for row in rows]
    if not rows:
        return []
    return ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(row) + " |" for row in rows)]  # fmt: skip


def _number(value: Any) -> str:
    return f"{value:.6g}" if isinstance(value, int | float) else str(value)


def _share(row: dict[str, Any]) -> str:
    if row["share"] is None:
        return "there were none"
    low, high = (f"{100.0 * s:.1f} %" for s in row["share"])
    return low if low == high else f"{low} to {high}"


def _edits(rep: dict[str, Any]) -> list[str]:
    found = rep.get("verification") or {}
    out = ["", "## What was changed"]
    out += _table(("Number", "Before", "After", "Unit", "By"), (
        (n["name"], _number(n["before"]), _number(n["after"]), n["unit"],
         "edit" if n["edited"] else f"its formula {n['formula']}")
        for n in found.get("numbers", [])))  # fmt: skip
    drawn = [e for batch in rep.get("edits", []) for e in batch if e["kind"] not in ("value",
                                                                                     "patch")]
    kept = [row for row in rep.get("levels", []) if row["kept"] and row["level"] == 2]
    if drawn and kept:
        rows = [(e["what"], _number(e["before"]), _number(e["after"]), e["unit"])
                for e in kept[-1]["edits"] if ":" in e["what"] or "," in e["what"]]  # fmt: skip
        out += ["", "Definitions of features, edited in place (motions against the original):"]
        out += _table(("What", "From", "To", "Unit"), rows)
    if patches := rep.get("replaced_faces"):
        out += ["", "Faces replaced by the cold ones. The new face takes its shape from the cold "
                "solid, not from the history:"]  # fmt: skip
        out += _table(("Face", "Made by", "Place in the tree", "Share of the surface"), (
            (p["face"], p["made_by"], p["place"], f"{100.0 * p['share_of_surface']:.1f} %")
            for p in patches))  # fmt: skip
    return out if len(out) > 2 else []


def _found(rep: dict[str, Any]) -> list[str]:
    v = rep.get("verification")
    if not v:
        return []
    d, limit = v["distance"], rep["policy"]["target_mm"]
    out = ["", "## The saved part, opened by a fresh session",
           "", f"Largest distance found (allowed: {limit:g} mm). These are measured values at many "
           "points, not proven bounds:"]  # fmt: skip
    names = {"cold_shape_to_part": "cold shape to part", "part_to_cold_shape": "part to cold shape",
             "nodes_to_part": "displaced nodes to part"}  # fmt: skip
    rows = [(names[k], "CAD system", d[k]["points"], f"{d[k]['max_mm']:.4f}")
            for k in names if d.get(k)]  # fmt: skip
    rows += [(names[k], "OpenCascade, after a STEP export", r["points"], f"{r['max_mm']:.4f}")
             for k, r in v["distance_by_opencascade"].items()]  # fmt: skip
    out += _table(("From - to", "Measured by", "Points", "Largest, mm"), rows)
    out += ["", "What is still there of the original history:"]
    out += _table(("Kind", "Original", "The same", "Not known", "Share"), (
        (NAMES[k["kind"]], k["of"], k["kept"], k["unknown"], _share(k)) for k in v["kept"]))
    t = v["drivers"]
    out += ["", f"Every number was changed a little, one at a time, in the original and in the "
            f"edited part: {t['with_a_response_before']} of {t['eligible']} move the original, "
            f"{t['passed']} of these do the same in the edited part."]  # fmt: skip
    out += _table(("Result", "Numbers", "Which"), (
        (t["meaning"][name], n, ", ".join(x["name"] for x in t["drivers"] if x["result"] == name))
        for name, n in t["classes"].items() if n))  # fmt: skip
    out += _table(("Check of the exported solid", "Result"), (
        (f"{c['id']} {c['name']}", c["status"]) for c in v["strict"]["criteria"]))
    if v["wrong"]:
        out += ["", "Against the part:", *(f"- {w}" for w in v["wrong"])]
    if v["remarks"]:
        out += ["", "To know:", *(f"- {w}" for w in v["remarks"])]
    return out


def _open(rep: dict[str, Any]) -> list[str]:
    rows = rep.get("open_faces")
    if not rows:
        return []
    return ["", "## Faces that stay too far off", *_table(
        ("Face", "Kind", "Off by, mm", "Verdict", "What a face of its kind could do"),
        ((r["face"], r["kind"], f"{r['miss_mm']:.4f}", r["verdict"],
          (r["witness"] or {}).get("said", "not known")) for r in rows))]  # fmt: skip


def text(outcome: Outcome) -> str:
    """The report for people."""
    rep = outcome.report
    head = "the original history, edited to the cold shape" if outcome.ok else "no part was made"
    out = [f"# Feature history: {head}", "", outcome.message + "."]
    if outcome.label:
        out.append(f"\nResult: **{outcome.label}** ({LABELS[outcome.label]}).")
    if not outcome.ok:
        out.append("\nThe Mode 3 result is unchanged and remains the result.")
    if o := rep.get("original"):
        out += ["", f"Original part ({o['system']}): {o['features']} features, {o['numbers']} "
                f"numbers, {o['free_numbers']} of them free, {o['sketches']} sketches, "
                f"{o['faces']} faces."]  # fmt: skip
    out += _edits(rep) + _found(rep) + _open(rep)
    if c := rep.get("cost"):
        times = ", ".join(f"{k} {v:.0f} s" for k, v in rep["times_s"].items())
        out += ["", "## Cost", "", f"{c['trials']} trials on the open part, {c['refused']} of "
                f"them refused by the CAD system. {times}."]  # fmt: skip
    if t := rep.get("target"):
        out += ["", "## Target", "", f"Mode 3 result ({t['status']}), {t['faces']} faces, "
                f"{t['nodes']} nodes, largest displacement {t['largest_displacement_mm']:.4f} mm."]
        out += [f"- {w}" for w in t["warnings"]]
        out += _table(("File", "SHA-256"), [*t["checksums"].items(),
                                            *(rep.get("about") or {}).items()])  # fmt: skip
    return "\n".join(out) + "\n"


def write(outcome: Outcome, folder: Path) -> list[Path]:
    """The report files in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    files = {"report.json": json.dumps(record(outcome), indent=1, default=str),
             "report.md": text(outcome)}  # fmt: skip
    for when, history in outcome.histories.items():
        files[f"history_{when}.json"] = json.dumps(history, indent=1, default=str)
    out = []
    for name, content in files.items():
        (path := folder / name).write_text(content, encoding="utf-8", newline="\n")
        out.append(path)
    return out


__all__ = ["record", "text", "write"]

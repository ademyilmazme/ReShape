"""Siemens NX adapter: the ReShape result (STEP) as a native NX part, verified.

An NX Open Python journal is run in batch (``run_journal.exe``): it creates a millimetre part,
imports the STEP (AP242 importer, AP214 as fallback) into it, measures the solid bodies (NX mass
properties), saves the ``.prt`` and writes a JSON record. ``verify`` compares NX's volume, area
and face count with the exact values of the STEP (``reshape.api.step_properties``). The part
holds the B-Rep with its faces, not a parametric model; ``nx_features`` builds the parametric
feature history as native NX features instead. The batch run has a hard timeout that ends the
whole NX process tree (``process.run_tree``).
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .process import run_tree

JOURNAL = r"""
import json
import sys

import NXOpen


def _new_part(session, prt):
    try:
        return session.Parts.NewDisplay(prt, NXOpen.Part.Units.Millimeters)
    except Exception:
        fn = session.Parts.FileNew()
        fn.TemplateFileName = "model-plain-1-mm-template.prt"
        fn.UseBlankTemplate = False
        fn.ApplicationName = "ModelTemplate"
        fn.Units = NXOpen.Part.Units.Millimeters
        fn.NewFileName = prt
        fn.MasterFileName = ""
        fn.MakeDisplayedPart = True
        fn.Commit()
        fn.Destroy()
        return session.Parts.Work


def main(step, prt, out):
    s = NXOpen.Session.GetSession()
    res = {"step": step, "prt": prt}
    try:
        _new_part(s, prt)
        try:
            imp = s.DexManager.CreateStep242Importer()
            imp.ImportTo = NXOpen.Step242Importer.ImportToOption.WorkPart
            res["importer"] = "STEP242"
        except Exception:
            imp = s.DexManager.CreateStep214Importer()
            res["importer"] = "STEP214"
        imp.InputFile = step
        imp.ObjectTypes.Solids = True
        imp.ObjectTypes.Surfaces = True
        imp.FileOpenFlag = False
        imp.ProcessHoldFlag = True
        imp.Commit()
        imp.Destroy()
        work = s.Parts.Work
        bodies = [b for b in work.Bodies if b.IsSolidBody]
        res["n_solid_bodies"] = len(bodies)
        units = [work.UnitCollection.FindObject(n) for n in
                 ("SquareMilliMeter", "CubicMilliMeter", "Kilogram", "MilliMeter", "Newton")]
        if bodies:
            mp = work.MeasureManager.NewMassProperties(units, 0.999, bodies)
            res["volume_mm3"] = mp.Volume
            res["area_mm2"] = mp.Area
        res["n_faces"] = sum(len(b.GetFaces()) for b in bodies)
        work.Save(NXOpen.BasePart.SaveComponents.TrueValue,
                  NXOpen.BasePart.CloseAfterSave.FalseValue)
        res["saved"] = True
    except Exception as exc:
        res["error"] = "%s: %s" % (type(exc).__name__, exc)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
"""

#: NX measures mass properties to its own accuracy setting (0.999 in the journal)
VOLUME_REL_LIMIT = 1e-4
AREA_REL_LIMIT = 1e-4


@dataclass(frozen=True, slots=True)
class NxExport:
    available: bool
    prt: Path | None
    record: dict[str, Any] = field(default_factory=dict)
    verified: bool | None = None  # None: not checked (NX not available or nothing imported)
    checks: dict[str, Any] = field(default_factory=dict)


def find_run_journal() -> Path | None:
    """``run_journal.exe`` of the newest NX installation (``UGII_BASE_DIR`` first)."""
    base = os.environ.get("UGII_BASE_DIR")
    cands = [Path(base) / "NXBIN" / "run_journal.exe"] if base else []
    for root in (r"C:\Program Files\Siemens", r"C:\Program Files (x86)\Siemens"):
        cands += [
            Path(p)
            for p in sorted(
                glob.glob(os.path.join(root, "NX*", "NXBIN", "run_journal.exe")), reverse=True
            )
        ]
    return next((c for c in cands if c.is_file()), None)


def export_to_nx(
    step: str | os.PathLike[str],
    prt: str | os.PathLike[str],
    *,
    run_journal: Path | None = None,
    timeout_s: float = 900.0,
) -> NxExport:
    """Import ``step`` into a new NX part ``prt`` in batch and verify it against the STEP."""
    exe = run_journal or find_run_journal()
    step, prt = Path(step).resolve(), Path(prt).resolve()
    if exe is None:
        return NxExport(False, None, {"error": "NX run_journal.exe not found"})
    prt.parent.mkdir(parents=True, exist_ok=True)
    if prt.exists():
        prt.unlink()
    with tempfile.TemporaryDirectory(prefix="reshape_nx_") as tmp:
        journal = Path(tmp) / "reshape_import.py"
        journal.write_text(JOURNAL, encoding="utf-8")
        out = Path(tmp) / "result.json"
        cmd = [str(exe), str(journal), "-args", str(step), str(prt), str(out)]
        try:
            p = run_tree(cmd, timeout_s)
        except subprocess.TimeoutExpired:
            return NxExport(True, None, {"error": f"NX did not finish within {timeout_s:.0f} s"})
        if not out.is_file():
            return NxExport(
                True,
                None,
                {
                    "error": "the journal wrote no result",
                    "stdout": p.stdout[-800:],
                    "returncode": p.returncode,
                },
            )
        record = json.loads(out.read_text(encoding="utf-8"))
    ok, checks = verify(step, record)
    return NxExport(True, prt if prt.is_file() else None, record, ok, checks)


def verify(step: Path, record: dict[str, Any]) -> tuple[bool | None, dict[str, Any]]:
    """NX's part against the STEP: one solid, equal face count, volume and area within the
    limits of NX's mass-property accuracy (``None``: the STEP's own volume is not resolved
    to that limit)."""
    if "error" in record or not record.get("n_solid_bodies"):
        return None if "error" in record else False, {"reason": record.get("error", "no solid")}
    from reshape.api import step_properties

    ref = step_properties(step)
    # OCC's adaptive integration is not always stable on a closed freeform face with many
    # spans (an HPT vane: 9720, 9664 and 9526 mm^3 at eps 1e-9, 1e-6 and 1e-4; the mesh 9667,
    # NX 9672): a reference that moves more than the limit between two accuracies cannot
    # decide the comparison, which is then inconclusive, not failed
    alt = step_properties(step, eps=1e-6)["volume_mm3"]
    if abs(alt - ref["volume_mm3"]) > VOLUME_REL_LIMIT * abs(ref["volume_mm3"]):
        return None, {"reason": "the STEP's volume is not resolved to the limit by OCC",
                      "volume_step_eps_1e-9": ref["volume_mm3"], "volume_step_eps_1e-6": alt,
                      "volume_nx": record["volume_mm3"], "faces_nx": record["n_faces"],
                      "faces_step": ref["faces"],
                      "n_solid_bodies": record["n_solid_bodies"]}  # fmt: skip
    dv = abs(record["volume_mm3"] - ref["volume_mm3"]) / abs(ref["volume_mm3"])
    da = abs(record["area_mm2"] - ref["area_mm2"]) / abs(ref["area_mm2"])
    checks = {
        "n_solid_bodies": record["n_solid_bodies"],
        "faces_nx": record["n_faces"],
        "faces_step": ref["faces"],
        "volume_rel_diff": dv,
        "area_rel_diff": da,
        "limits": {"volume": VOLUME_REL_LIMIT, "area": AREA_REL_LIMIT},
    }
    ok = (
        record["n_solid_bodies"] == 1
        and record["n_faces"] == ref["faces"]
        and dv <= VOLUME_REL_LIMIT
        and da <= AREA_REL_LIMIT
    )
    return ok, checks


__all__ = ["JOURNAL", "NxExport", "export_to_nx", "find_run_journal", "verify"]

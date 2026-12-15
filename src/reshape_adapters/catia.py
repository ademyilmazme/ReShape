"""Dassault CATIA V5 adapter: a CATScript macro that opens the ReShape STEP and saves it as a
native ``.CATPart``.

No CATIA installation was available while this was built, so the macro has never been run:
``export_to_catia`` writes it and runs it only where ``CNEXT.exe`` is found (``-batch -macro``);
otherwise the result is ``available=False`` and nothing is claimed. Verification, where CATIA
runs, is the same as for NX (volume, area and face count of the native part against the STEP)
and is left to the user's environment.
"""

from __future__ import annotations

import glob
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MACRO = """' ReShape: STEP -> CATPart (CATIA V5 CATScript)
Language="VBSCRIPT"
Sub CATMain()
    Dim doc
    Set doc = CATIA.Documents.Open("{step}")
    doc.SaveAs "{catpart}"
    doc.Close
End Sub
"""


@dataclass(frozen=True, slots=True)
class CatiaExport:
    available: bool
    macro: Path
    catpart: Path | None
    record: dict[str, Any] = field(default_factory=dict)


def find_cnext() -> Path | None:
    for root in (
        r"C:\Program Files\Dassault Systemes",
        r"C:\Program Files (x86)\Dassault Systemes",
    ):
        hits = sorted(
            glob.glob(os.path.join(root, "*", "win_b64", "code", "bin", "CNEXT.exe")), reverse=True
        )
        if hits:
            return Path(hits[0])
    return None


def write_macro(step: Path, catpart: Path, macro: Path) -> Path:
    macro.write_text(MACRO.format(step=str(step), catpart=str(catpart)), encoding="utf-8")
    return macro


def export_to_catia(
    step: str | os.PathLike[str], catpart: str | os.PathLike[str], *, timeout_s: float = 900.0
) -> CatiaExport:
    """Write the macro next to ``catpart``; run it in CATIA batch mode if CATIA is installed."""
    step, catpart = Path(step).resolve(), Path(catpart).resolve()
    catpart.parent.mkdir(parents=True, exist_ok=True)
    macro = write_macro(step, catpart, catpart.with_suffix(".CATScript"))
    exe = find_cnext()
    if exe is None:
        return CatiaExport(
            False, macro, None, {"note": "CATIA V5 not found: macro written, not run, not verified"}
        )
    try:
        p = subprocess.run(
            [str(exe), "-batch", "-macro", str(macro)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return CatiaExport(True, macro, None, {"error": f"CATIA did not finish in {timeout_s} s"})
    ok = catpart.is_file()
    return CatiaExport(
        True,
        macro,
        catpart if ok else None,
        {"returncode": p.returncode, "stdout": p.stdout[-800:]},
    )


__all__ = ["CatiaExport", "MACRO", "export_to_catia", "find_cnext", "write_macro"]

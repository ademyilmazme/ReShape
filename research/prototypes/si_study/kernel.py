"""The three kernel self-interference checkers, as they are.

* ``analyzer``  ``BOPAlgo_ArgumentAnalyzer`` with *only* the self-interference mode on, set
  through the setter methods (assigning attributes silently does nothing).
* ``api_check`` ``BRepAlgoAPI_Check(shape, test_small_edges=False, test_self_interference=True)``.
* ``checker_si`` ``BOPAlgo_CheckerSI`` (``HasErrors``).

Each returns ``flagged`` (True = the kernel reports a self-interference), plus the runtime.
"""

from __future__ import annotations

from OCC.Core.BOPAlgo import BOPAlgo_ArgumentAnalyzer, BOPAlgo_CheckerSI
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Check
from OCC.Core.TopAbs import TopAbs_FACE

from .common import Timer, tmap

CHECKERS = ("analyzer", "api_check", "checker_si")


def analyzer(shape) -> dict:
    fm = tmap(shape, TopAbs_FACE)
    with Timer() as t:
        an = BOPAlgo_ArgumentAnalyzer()
        an.SetShape1(shape)
        for name in (
            "SetArgumentTypeMode",
            "SetSmallEdgeMode",
            "SetRebuildFaceMode",
            "SetTangentMode",
            "SetMergeVertexMode",
            "SetMergeEdgeMode",
            "SetContinuityMode",
            "SetCurveOnSurfaceMode",
        ):
            getattr(an, name)(False)
        an.SetSelfInterMode(True)
        an.Perform()
        res = list(an.GetCheckResult())
    faces = set()
    for r in res:
        for s in list(r.GetFaultyShapes1()) + list(r.GetFaultyShapes2()):
            if s.ShapeType() == TopAbs_FACE:
                faces.add(int(fm.FindIndex(s)))
    return {"flagged": len(res) > 0, "n_reports": len(res), "faces": sorted(faces), "s": t.s}


def api_check(shape) -> dict:
    with Timer() as t:
        ok = bool(BRepAlgoAPI_Check(shape, False, True).IsValid())
    return {"flagged": not ok, "s": t.s}


def checker_si(shape) -> dict:
    with Timer() as t:
        ch = BOPAlgo_CheckerSI()
        ch.AddArgument(shape)
        ch.Perform()
        errors = bool(ch.HasErrors())
        warnings = bool(ch.HasWarnings())
    return {"flagged": errors, "has_warnings": warnings, "s": t.s}


def run_all(shape) -> dict:
    out = {}
    for name in CHECKERS:
        try:
            out[name] = globals()[name](shape)
        except Exception as exc:  # noqa: BLE001 - a checker crash is a result, not a stop
            out[name] = {
                "flagged": None,
                "error": f"{type(exc).__name__}: {str(exc)[:120]}",
                "s": 0.0,
            }
    return out

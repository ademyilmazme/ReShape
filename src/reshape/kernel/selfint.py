"""S4: self-interference of a shape, behind one function so the method can be replaced.

``BOPAlgo_ArgumentAnalyzer`` is used with *only* the self-interference mode switched on. Every
mode is set through its **setter method**: assigning the properties of the wrapper silently
does nothing (probe finding). ``BOPAlgo_CheckerSI.HasErrors()`` was not used because it did not
report cases the analyser finds. The result is three-valued: ``clear``, ``flagged`` or
``error`` (the check could not be completed); ``error`` is never reported as ``clear``.

Known limitation (06 section 8): closed B-spline faces at the default face tolerance can be
flagged although the solid is valid (risk R-22). A parallel study refines this in VS2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from OCC.Core.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCC.Core.TopAbs import TopAbs_FACE

from ..core.errors import KernelError
from .guard import occ_guard
from .shapes import ShapeHandle

_MODES_OFF = (
    "SetArgumentTypeMode",
    "SetSmallEdgeMode",
    "SetRebuildFaceMode",
    "SetTangentMode",
    "SetMergeVertexMode",
    "SetMergeEdgeMode",
    "SetContinuityMode",
    "SetCurveOnSurfaceMode",
)


@dataclass(frozen=True, slots=True)
class SelfInterferenceResult:
    state: Literal["clear", "flagged", "error"]
    n_reports: int = 0
    flagged_faces: tuple[str, ...] = ()
    method: str = "BOPAlgo_ArgumentAnalyzer (self-interference mode only, setter methods)"
    detail: str = ""


def check_self_interference(handle: ShapeHandle) -> SelfInterferenceResult:
    """Run the self-interference analysis on ``handle``."""
    try:
        with occ_guard("self_interference"):
            an = BOPAlgo_ArgumentAnalyzer()
            an.SetShape1(handle.shape)
            for name in _MODES_OFF:
                getattr(an, name)(False)
            an.SetSelfInterMode(True)
            an.Perform()
            results = list(an.GetCheckResult())
            faces: set[str] = set()
            for r in results:
                for s in list(r.GetFaultyShapes1()) + list(r.GetFaultyShapes2()):
                    if s.ShapeType() == TopAbs_FACE:
                        try:
                            faces.add(handle.index.id_of(s))
                        except KeyError:
                            continue
    except KernelError as exc:
        return SelfInterferenceResult("error", detail=exc.issue.message)
    if results:
        return SelfInterferenceResult("flagged", len(results), tuple(sorted(faces)))
    return SelfInterferenceResult("clear")

"""The kernel's validity check runs in one thread. With several, its answer for one and the same
shape varied: a sound part with B-spline edges was called invalid in 22 of 3600 checks."""

from __future__ import annotations

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder

from reshape.kernel import ShapeHandle, analyzer_report, checks
from reshape.kernel.convert import nurbs_convert


def test_the_check_of_a_shape_uses_one_thread(monkeypatch):
    seen = []

    def watched(*args):
        seen.append(args[1:])
        return BRepCheck_Analyzer(*args)

    monkeypatch.setattr(checks, "BRepCheck_Analyzer", watched)
    part = BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(20.0, 20.0, 10.0).Shape(),
                           BRepPrimAPI_MakeCylinder(5.0, 30.0).Shape()).Shape()  # fmt: skip
    copy = nurbs_convert(ShapeHandle.from_shape(part, "part")).handle
    copy.cache.pop("analyzer", None)
    assert analyzer_report(copy).valid
    assert seen
    assert all(len(args) == 1 or not args[1] for args in seen)

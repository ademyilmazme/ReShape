"""What one solid has that another has not, or has too, as solids of their own."""

from __future__ import annotations

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCC.Core.TopAbs import TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from .booleans import boolean
from .guard import occ_guard
from .history_build import _merged
from .queries import area, volume
from .shapes import ShapeHandle


def _solids(kind, a: ShapeHandle, b: ShapeHandle, thin: float) -> list[ShapeHandle]:
    with occ_guard("leftover"):
        left = boolean(kind, a.shape, b.shape)
        if left is None:
            raise RuntimeError("the difference of two solids failed")
        exp, out = TopExp_Explorer(_merged(left), TopAbs_SOLID), []
        while exp.More():
            piece = ShapeHandle.from_shape(topods.Solid(exp.Current()), "leftover")
            exp.Next()
            if (size := volume(piece)) > 0.0 and 2.0 * size > thin * area(piece):
                out.append((size, len(out), piece))
    return [piece for _, _, piece in sorted(out, key=lambda q: (-q[0], q[1]))]


def leftover(a: ShapeHandle, b: ShapeHandle, thin: float) -> list[ShapeHandle]:
    """The solids of ``a`` without ``b``, the largest first, faces on one surface merged; wafers
    (twice the volume by the area) thinner than ``thin`` are none."""
    return _solids(BRepAlgoAPI_Cut, a, b, thin)


def shared(a: ShapeHandle, b: ShapeHandle, thin: float) -> list[ShapeHandle]:
    """The solids that ``a`` and ``b`` have in common, in the same way."""
    return _solids(BRepAlgoAPI_Common, a, b, thin)


__all__ = ["leftover", "shared"]

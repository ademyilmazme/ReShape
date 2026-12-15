"""``ShapeHandle``: the immutable owner of one ``TopoDS_Shape`` (architecture 05).

The reference CAD is never mutated. A stage that must change geometry calls
``copy_for_update()`` and becomes the single writer of the copy until it returns a new handle.
"""

from __future__ import annotations

from dataclasses import dataclass

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.TopoDS import TopoDS_Shape

from .guard import check_done, occ_guard
from .topology import TopologyIndex


@dataclass(frozen=True, slots=True, eq=False)
class ShapeHandle:
    """A shape, its ``TopologyIndex`` and where it came from (``step:<sha256>``, ...)."""

    shape: TopoDS_Shape
    index: TopologyIndex
    origin: str

    @classmethod
    def from_shape(cls, shape: TopoDS_Shape, origin: str, *, prefix: str = "ref") -> ShapeHandle:
        if shape.IsNull():
            raise ValueError("cannot wrap a null shape")
        return cls(shape=shape, index=TopologyIndex.build(shape, prefix), origin=origin)

    def copy_for_update(self) -> ShapeHandle:
        """Deep copy (``BRepBuilderAPI_Copy`` with geometry copied, triangulation dropped).

        The copy shares no ``Geom_*`` object with this handle, so geometry attached to it
        can never change the reference. Entity ids of the copy equal those of the original
        (same structure, same ``MapShapes`` order).
        """
        with occ_guard("shape_copy"):
            copier = BRepBuilderAPI_Copy(self.shape, True, False)
            check_done(copier, "shape_copy")
            new = copier.Shape()
        return ShapeHandle.from_shape(new, f"copy:{self.origin}", prefix=self.index.prefix)

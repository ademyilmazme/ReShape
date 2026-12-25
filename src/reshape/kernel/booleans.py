"""Boolean operations that leave their arguments as they are.

By default OpenCascade widens the tolerances of the shapes it intersects, for good: six bases
compared with a body of 18 faces widened its largest one from 0.05 to 16.6 mm, and a history that
was built on the body afterwards gave no valid solid any more.
"""

from __future__ import annotations

from OCC.Core.TopTools import TopTools_ListOfShape


def boolean(kind, a, b, near: float = 0.0):
    """The ``kind`` (``BRepAlgoAPI_Cut``, ``_Fuse`` or ``_Common``) of ``a`` and ``b``, or nothing
    where it fails; what is no farther apart than ``near`` counts as touching."""
    op = kind()
    for shape, take in ((a, op.SetArguments), (b, op.SetTools)):
        only = TopTools_ListOfShape()
        only.Append(shape)
        take(only)
    op.SetNonDestructive(True)
    if near:
        op.SetFuzzyValue(near)
    op.Build()
    return op.Shape() if op.IsDone() and not op.HasErrors() else None


__all__ = ["boolean"]

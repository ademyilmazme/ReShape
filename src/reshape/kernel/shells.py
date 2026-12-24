"""The shells of a solid: one round it, and one more round every cavity that is closed on all
sides.

Sewing joins faces along their common edges, so those of a cavity come out as a shell of their own
(a hollow ball: as a face of its own), and a solid made of the first shell is the part without its
cavity. The faces go into one shell instead (``joined_shell``), which ShapeFix parts again, with the
inner ones inside, as it does for a faceted solid (``facets``). How many there must be is known from
the mesh (``mesh_shells``); a face beside the largest ones does not meet its neighbours
(``largest_shells``).

The kernel's check compares a shell only with those stored before it. So it does not always see
that one is not the wall of a cavity but the outside of a body of its own: a hollow ball with a ball
in it is one valid solid, when the wall is stored last (``loose_shells``). Closed shells that no
solid holds are put into solids by what lies in what (``nested_solids``), unless two of them meet.
"""

from __future__ import annotations

from itertools import combinations
from typing import NamedTuple

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepLib import breplib
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import (
    TopAbs_FACE,
    TopAbs_IN,
    TopAbs_SHAPE,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
)
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shell, TopoDS_Solid, topods

FLAT_MM = 1e-7  # a closed shell no thicker than this (the kernel's own confusion) holds nothing
ASKED = 8  # vertices of a shell that are looked for in another one: some may lie on both


def joined_shell(sewn, whole: bool = True) -> TopoDS_Shell | None:
    """The one shell that sewing gave, else a shell with all its faces (``None``: no face). Not
    ``whole``: with those of the closed shells only. A stray face of an imported part bounds
    nothing, and a solid with it is not valid; where nothing is closed, the largest shell."""
    found = [topods.Shell(s) for s in _parts(sewn, TopAbs_SHELL)]
    found += [_shell([f]) for f in _parts(sewn, TopAbs_FACE, TopAbs_SHELL)]
    if len(found) > 1 and not whole:
        closed = [s for s in found if BRep_Tool.IsClosed(s) and _enclosed(s)]
        found = closed or [max(found, key=lambda s: len(_parts(s, TopAbs_FACE)))]
    if len(found) < 2:
        return found[0] if found else None
    return _shell([f for s in found for f in _parts(s, TopAbs_FACE)])


def largest_shells(solid, n: int) -> list:
    """The faces of the ``n`` shells of ``solid`` with the most faces."""
    parts = [_parts(s, TopAbs_FACE) for s in _parts(solid, TopAbs_SHELL)]
    return [topods.Face(f) for p in sorted(parts, key=len, reverse=True)[:n] for f in p]


def _parts(shape, kind, outside=TopAbs_SHAPE) -> list:
    """The parts of ``shape`` of a kind, those that are in none of the kind ``outside``."""
    out, ex = [], TopExp_Explorer(shape, kind, outside)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _shell(faces: list) -> TopoDS_Shell:
    shell, builder = TopoDS_Shell(), BRep_Builder()
    builder.MakeShell(shell)
    for f in faces:
        builder.Add(shell, f)
    return shell


def _enclosed(shell) -> float:
    """The volume a closed shell encloses (mm^3), negative with the material outside it; 0 when it
    holds nothing: a stray face and a new one over its rim."""
    volume, area = GProp_GProps(), GProp_GProps()
    brepgprop.VolumeProperties(shell, volume)
    brepgprop.SurfaceProperties(shell, area)
    return volume.Mass() if abs(volume.Mass()) > FLAT_MM * abs(area.Mass()) else 0.0


class _Alone(NamedTuple):
    """A closed shell as the outside of a solid of its own, and some of its vertices."""

    shell: TopoDS_Shell
    points: list
    box: Bnd_Box
    solid: TopoDS_Solid


def _alone(shell) -> _Alone:
    box, solid = Bnd_Box(), BRepBuilderAPI_MakeSolid(topods.Shell(shell)).Solid()
    brepbndlib.Add(shell, box)
    breplib.OrientClosedSolid(solid)
    points = [BRep_Tool.Pnt(topods.Vertex(v)) for v in _parts(shell, TopAbs_VERTEX)[:ASKED]]
    return _Alone(shell, points, box, solid)


def _lies_in(a: _Alone, b: _Alone) -> bool:
    return any(BRepClass3d_SolidClassifier(b.solid, p, FLAT_MM).State() == TopAbs_IN
               for p in a.points if not b.box.IsOut(p))  # fmt: skip


def sheets(shape, closed: bool = False) -> int:
    """How many shells of a shape no solid holds, and faces no shell: they bound no material.
    ``closed``: only those without a free edge."""
    found = [topods.Shell(s) for s in _parts(shape, TopAbs_SHELL, TopAbs_SOLID)]
    found += [_shell([f]) for f in _parts(shape, TopAbs_FACE, TopAbs_SHELL)]
    return sum(1 for s in found if not closed or BRep_Tool.IsClosed(s))


def _meet(a: _Alone, b: _Alone) -> bool:
    """Do two shells cross or touch? Then neither lies in the other, nor beside it."""
    if a.box.IsOut(b.box):
        return False
    apart = BRepExtrema_DistShapeShape(a.shell, b.shell)
    return not apart.IsDone() or apart.Value() <= FLAT_MM


def nested_solids(shells: list) -> list | None:
    """The solids that closed shells are the borders of. One that lies in no other is the outside of
    a body, those next inside it are the walls of its cavities, and what lies in a cavity is the
    outside of a body again. ``None`` when two of them meet: their places do not tell the bodies."""
    own = [_alone(s) for s in shells]
    if any(_meet(a, b) for a, b in combinations(own, 2)):
        return None
    around = [[j for j, b in enumerate(own) if j != i and _lies_in(a, b)]
              for i, a in enumerate(own)]  # fmt: skip
    builder = BRep_Builder()
    for i, by in enumerate(around):
        if len(by) % 2:
            body = max(by, key=lambda j: len(around[j]))  # the innermost of those round it
            builder.Add(own[body].solid, _parts(own[i].solid, TopAbs_SHELL)[0].Reversed())
    return [a.solid for a, by in zip(own, around, strict=True) if len(by) % 2 == 0]


def loose_shells(solid) -> int:
    """How many shells of a solid are the outside of a body of its own: besides the outermost one
    those with the material inside, and those that lie in a cavity."""
    shells = _parts(solid, TopAbs_SHELL)
    if len(shells) < 2:
        return 0
    volume = [_enclosed(s) for s in shells]
    outermost = max(range(len(shells)), key=lambda i: abs(volume[i]))
    walls, loose = [], 0
    for i, shell in enumerate(shells):
        if i == outermost:
            continue
        if volume[i] > 0.0:
            loose += 1
            continue
        walls.append(_alone(shell))
    for i, a in enumerate(walls):
        loose += any(_lies_in(a, b) for j, b in enumerate(walls) if j != i)
    return loose


def mesh_shells(T: np.ndarray) -> int:
    """The number of parts of a closed triangle mesh that no edge connects: its surface and those
    of its cavities. Each triangle takes the smallest number of its neighbours until none
    changes."""
    T = np.asarray(T, np.int64)
    ends = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    order = np.lexsort(ends.T)
    ends, own = ends[order], np.tile(np.arange(len(T)), 3)[order]
    same = np.flatnonzero((ends[1:] == ends[:-1]).all(axis=1))
    a, b = own[same], own[same + 1]
    part = np.arange(len(T))
    while True:
        low, new = np.minimum(part[a], part[b]), part.copy()
        np.minimum.at(new, part[a], low)  # the triangle that stands for a part leads all of it
        np.minimum.at(new, part[b], low)
        new = new[new]
        if (new[part] == part).all():
            return len(np.unique(part))
        part = new[part]


__all__ = [
    "joined_shell",
    "largest_shells",
    "loose_shells",
    "mesh_shells",
    "nested_solids",
    "sheets",
]

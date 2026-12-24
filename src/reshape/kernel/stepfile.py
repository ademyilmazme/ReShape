"""Shapes as a STEP file can say them, and whether a file says what the solid is (report 40).

- **Left-handed surfaces** (``writable``). A STEP placement is always right-handed. The kernel also
  builds cylinders, cones, spheres and tori in left-handed frames (its fillets do); its writer
  turns them first, which leaves a face whose wire runs against it. On a face whose surface closes
  both ways (a torus) it then writes the boundary the wrong way round: the file describes the rest
  of the surface, beyond the boundary. The kernel's own reader repairs that without a word, so the
  solid read back looks right; Siemens NX takes the file at its word (3666 mm^2 became 5838).
- **Walls across the end of a period** (``ownperiod``) are written with a surface that begins where
  the wall does; NX otherwise loses the seam now and then, and the wall with it.
- **The file's own word** (``edge_faults``). In a closed shell every edge is used twice, once in
  each direction (ISO 10303-42). This is read from the text of the file, without geometry and
  without the kernel, so it also sees what the kernel's reader repairs.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.Geom import Geom_ElementarySurface, Geom_RectangularTrimmedSurface
from OCC.Core.ShapeCustom import shapecustom
from OCC.Core.TopAbs import (
    TopAbs_COMPOUND,
    TopAbs_COMPSOLID,
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_FORWARD,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_WIRE,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Iterator, TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .ownperiod import begun_at_faces

_GROUPS = (TopAbs_COMPOUND, TopAbs_COMPSOLID, TopAbs_SOLID, TopAbs_SHELL)


def _found(shape: TopoDS_Shape, kind) -> list:
    out, ex = [], TopExp_Explorer(shape, kind)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _children(shape: TopoDS_Shape) -> list:
    """The direct parts as stored: without the orientation and the location of ``shape``."""
    out, it = [], TopoDS_Iterator(shape, False, False)
    while it.More():
        out.append(it.Value())
        it.Next()
    return out


def left_handed(face) -> bool:
    """The face lies on an elementary surface in a left-handed frame."""
    surface = BRep_Tool.Surface(topods.Face(face), TopLoc_Location())
    name = surface.DynamicType().Name()
    if name == "Geom_RectangularTrimmedSurface":
        surface = Geom_RectangularTrimmedSurface.DownCast(surface).BasisSurface()
        name = surface.DynamicType().Name()
    if name not in ("Geom_Plane", "Geom_CylindricalSurface", "Geom_ConicalSurface",
                    "Geom_SphericalSurface", "Geom_ToroidalSurface"):  # fmt: skip
        return False
    return not Geom_ElementarySurface.DownCast(surface).Position().Direct()


def _against(face) -> bool:
    """A wire runs against the face, and its surface closes both ways: the writer then orders the
    wire's edges anew and turns them. On a surface that closes one way it writes them rightly."""
    surface = BRep_Tool.Surface(topods.Face(face), TopLoc_Location())
    return bool(surface.IsUClosed() and surface.IsVClosed()) and any(
        w.Orientation() == TopAbs_REVERSED for w in _children(face)
    )


def _copied(shape: TopoDS_Shape, parts: list) -> TopoDS_Shape:
    """``shape`` with other direct parts; its own geometry, location, orientation and closedness."""
    new, bld = shape.EmptyCopied(), BRep_Builder()
    into = new.Oriented(TopAbs_FORWARD).Located(TopLoc_Location())
    for p in parts:
        bld.Add(into, p)
    into.Closed(shape.Closed())
    return new


def _with_wires_forward(face) -> TopoDS_Shape:
    wires = []
    for w in _children(face):
        if w.ShapeType() == TopAbs_WIRE and w.Orientation() == TopAbs_REVERSED:
            w = _copied(w, [e.Reversed() for e in _children(w)]).Oriented(TopAbs_FORWARD)
        wires.append(w)
    new = _copied(face, wires)
    BRep_Builder().NaturalRestriction(
        topods.Face(new), BRep_Tool.NaturalRestriction(topods.Face(face))
    )
    return new


def _rebuilt(shape: TopoDS_Shape) -> TopoDS_Shape:
    kind = shape.ShapeType()
    if kind == TopAbs_FACE:
        return _with_wires_forward(shape) if _against(shape) else shape
    if kind not in _GROUPS:
        return shape
    old = _children(shape)
    new = [_rebuilt(p) for p in old]
    same = all(a.IsEqual(b) for a, b in zip(old, new, strict=True))
    return shape if same else _copied(shape, new)


def writable(shape: TopoDS_Shape) -> TopoDS_Shape:
    """``shape`` as the kernel's STEP writer writes it rightly and other systems read it so: no
    face across the end of its surface's period, every elementary surface in a right-handed frame,
    and no wire that runs against a face on a torus. The same points, edges, vertices and
    tolerances; ``shape`` itself where nothing is to do, else a new shape (``shape`` is not
    changed)."""
    shape = begun_at_faces(shape)
    faces = _found(shape, TopAbs_FACE)
    if any(left_handed(f) for f in faces):
        shape = shapecustom.DirectFaces(shape)
        faces = _found(shape, TopAbs_FACE)
    return _rebuilt(shape) if any(_against(f) for f in faces) else shape


# -- what the file says -------------------------------------------------------------------------

_ENTITY = re.compile(
    r"#(\d+)\s*=\s*(ADVANCED_FACE|FACE_SURFACE|FACE_BOUND|FACE_OUTER_BOUND|EDGE_LOOP|"
    r"ORIENTED_EDGE|CLOSED_SHELL|OPEN_SHELL)\s*\(([^;]*)\)\s*;"
)
_REF = re.compile(r"#(\d+)")


def _faulty(uses, closed: bool) -> int:
    """Edges used exactly twice, both times the same way; in a closed shell also those whose
    uses do not cancel out (used once, for instance)."""
    return sum(abs(sum(u)) == 2 if len(u) == 2 else closed and sum(u) != 0 for u in uses)


def edge_faults(path: str | Path) -> int:
    """The number of edges of the shells in a STEP file that are not used once in each direction,
    from its text alone. 0 for a file whose faces fit together as they are written."""
    text = Path(path).read_text(encoding="latin-1")
    ent = {m[1]: (m[2], _REF.findall(m[3]), m[3].rstrip().endswith(".T."))
           for m in _ENTITY.finditer(text)}  # fmt: skip
    n = 0
    for kind, faces, _ in ent.values():
        if kind not in ("CLOSED_SHELL", "OPEN_SHELL"):
            continue
        uses: dict[str, list[int]] = defaultdict(list)
        for f in faces:
            for b in ent[f][1] if f in ent else ():
                if b not in ent or "BOUND" not in ent[b][0]:
                    continue  # the face's surface
                (loop, *_), with_face = ent[b][1], ent[b][2]
                for o in ent[loop][1] if loop in ent else ():  # none in a VERTEX_LOOP
                    along = ent[o][2] == with_face
                    uses[ent[o][1][-1]].append(1 if along else -1)
        n += _faulty(uses.values(), kind == "CLOSED_SHELL")
    return n


def edge_faults_of(shape: TopoDS_Shape) -> int:
    """The same count of a shape in memory."""
    names, n = TopTools_IndexedMapOfShape(), 0
    topexp.MapShapes(shape, TopAbs_EDGE, names)
    for shell in _found(shape, TopAbs_SHELL):
        uses: dict[int, list[int]] = defaultdict(list)
        for f in _found(shell, TopAbs_FACE):
            for e in _found(f, TopAbs_EDGE):
                if not BRep_Tool.Degenerated(topods.Edge(e)):  # not written
                    uses[names.FindIndex(e)].append(1 if e.Orientation() == TopAbs_FORWARD else -1)
        n += _faulty(uses.values(), bool(shell.Closed()))
    return n


__all__ = ["edge_faults", "edge_faults_of", "left_handed", "writable"]

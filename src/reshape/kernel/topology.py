"""``TopologyIndex``: stable entity ids and adjacency of a B-Rep (architecture 05 section 2).

Faces, edges, vertices, shells and solids are numbered in ``TopExp.MapShapes`` order, which is
deterministic for a given shape: ``ref:F1``, ``ref:E1``, ``ref:V1``, ``ref:SH1``, ``ref:SO1``
(1-based). Shape-to-id lookups use ``TopTools_IndexedMapOfShape`` (``IsSame`` semantics);
Python ``hash``/``==`` on shapes is never used (orientation-sensitive and address-based).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import (
    GeomAbs_BezierSurface,
    GeomAbs_BSplineSurface,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_OffsetSurface,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCC.Core.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Edge, TopoDS_Face, TopoDS_Shape, topods
from OCC.Core.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
)

from .guard import occ_guard

SURFACE_TYPE_NAMES = {
    GeomAbs_Plane: "plane",
    GeomAbs_Cylinder: "cylinder",
    GeomAbs_Cone: "cone",
    GeomAbs_Sphere: "sphere",
    GeomAbs_Torus: "torus",
    GeomAbs_BSplineSurface: "bspline",
    GeomAbs_BezierSurface: "bezier",
    GeomAbs_SurfaceOfRevolution: "revolution",
    GeomAbs_SurfaceOfExtrusion: "extrusion",
    GeomAbs_OffsetSurface: "offset",
}

_KINDS = {
    "F": ("faces", TopAbs_FACE),
    "E": ("edges", TopAbs_EDGE),
    "V": ("vertices", TopAbs_VERTEX),
    "SH": ("shells", TopAbs_SHELL),
    "SO": ("solids", TopAbs_SOLID),
}


@dataclass(frozen=True, slots=True)
class EdgeFaceFlags:
    """Properties of one (edge, face) incidence."""

    seam: bool  # the edge is closed on the face (appears twice in its wires)
    degenerate: bool  # the edge has no 3D extent (pole of a sphere or cone apex)


def seam_uses(edge, face) -> list:
    """The uses ``face`` makes of an edge at the seam of its surface: two if the face closes on
    itself there, one if it ends there. Two faces may share one closed surface and meet at its
    seam: the kernel calls their edge closed on both. Empty for any other edge."""
    if not BRep_Tool.IsClosed(edge, face):
        return []
    ex, out = TopExp_Explorer(face, TopAbs_EDGE), []
    while ex.More():
        if ex.Current().IsSame(edge):
            out.append(topods.Edge(ex.Current()))
        ex.Next()
    return out


def _map(shape: TopoDS_Shape, kind) -> TopTools_IndexedMapOfShape:
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, kind, m)
    return m


def _ids(prefix: str, letter: str, n: int) -> tuple[str, ...]:
    return tuple(f"{prefix}:{letter}{i}" for i in range(1, n + 1))


@dataclass(frozen=True, slots=True, eq=False)
class TopologyIndex:
    """Ids, adjacency, seam/degenerate flags and surface types of one shape."""

    faces: tuple[str, ...]
    edges: tuple[str, ...]
    vertices: tuple[str, ...]
    shells: tuple[str, ...]
    solids: tuple[str, ...]
    surface_types: tuple[str, ...]  # per face, same order as ``faces``
    edge_faces: tuple[tuple[int, ...], ...]  # per edge: 0-based face indices, ascending
    flags: dict[tuple[int, int], EdgeFaceFlags]  # (edge index, face index), both 0-based
    prefix: str = "ref"
    _maps: dict[str, TopTools_IndexedMapOfShape] = field(default_factory=dict, repr=False,
                                                         compare=False)  # fmt: skip

    @classmethod
    def build(cls, shape: TopoDS_Shape, prefix: str = "ref") -> TopologyIndex:
        """Number the sub-shapes of ``shape`` and compute adjacency and flags."""
        with occ_guard("topology_index"):
            maps = {letter: _map(shape, kind) for letter, (_, kind) in _KINDS.items()}
            fmap, emap = maps["F"], maps["E"]
            surface_types = tuple(
                SURFACE_TYPE_NAMES.get(
                    BRepAdaptor_Surface(topods.Face(fmap.FindKey(i))).GetType(), "other"
                )
                for i in range(1, fmap.Size() + 1)
            )
            anc = TopTools_IndexedDataMapOfShapeListOfShape()
            topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, anc)
            edge_faces: list[tuple[int, ...]] = []
            flags: dict[tuple[int, int], EdgeFaceFlags] = {}
            for ei in range(emap.Size()):
                edge = topods.Edge(emap.FindKey(ei + 1))
                degenerate = bool(BRep_Tool.Degenerated(edge))
                faces: set[int] = set()
                a = anc.FindIndex(edge)
                if a:
                    for f in anc.FindFromIndex(a):
                        fi = fmap.FindIndex(f) - 1
                        if fi >= 0:
                            faces.add(fi)
                for fi in sorted(faces):
                    face = topods.Face(fmap.FindKey(fi + 1))
                    flags[(ei, fi)] = EdgeFaceFlags(
                        seam=len(seam_uses(edge, face)) > 1, degenerate=degenerate
                    )
                edge_faces.append(tuple(sorted(faces)))
        return cls(
            faces=_ids(prefix, "F", fmap.Size()),
            edges=_ids(prefix, "E", emap.Size()),
            vertices=_ids(prefix, "V", maps["V"].Size()),
            shells=_ids(prefix, "SH", maps["SH"].Size()),
            solids=_ids(prefix, "SO", maps["SO"].Size()),
            surface_types=surface_types,
            edge_faces=tuple(edge_faces),
            flags=flags,
            prefix=prefix,
            _maps=maps,
        )

    # -- lookup by id ----------------------------------------------------------------------
    def _locate(self, eid: str) -> tuple[str, int]:
        head, _, tail = eid.partition(":")
        if head != self.prefix:
            raise KeyError(eid)
        letters = tail.rstrip("0123456789")
        digits = tail[len(letters) :]
        if letters not in _KINDS or not digits:
            raise KeyError(eid)
        number = int(digits)
        if not 1 <= number <= self._maps[letters].Size():
            raise KeyError(eid)
        return letters, number

    def shape_of(self, eid: str) -> TopoDS_Shape:
        letters, number = self._locate(eid)
        return self._maps[letters].FindKey(number)

    def face(self, eid: str) -> TopoDS_Face:
        return topods.Face(self.shape_of(eid))

    def edge(self, eid: str) -> TopoDS_Edge:
        return topods.Edge(self.shape_of(eid))

    def vertex(self, eid: str):
        return topods.Vertex(self.shape_of(eid))

    # -- lookup by shape (IsSame semantics) ----------------------------------------------------
    def id_of(self, sub_shape: TopoDS_Shape) -> str:
        """Id of a face, edge, vertex, shell or solid of the indexed shape (``KeyError`` if
        it does not belong to it). Orientation is ignored."""
        for letters, (_, kind) in _KINDS.items():
            if sub_shape.ShapeType() == kind:
                n = self._maps[letters].FindIndex(sub_shape)
                if n:
                    return f"{self.prefix}:{letters}{n}"
                break
        raise KeyError("shape is not part of this TopologyIndex")

    def _place(self, letters: str, sub_shape: TopoDS_Shape) -> int:
        n = self._maps[letters].FindIndex(sub_shape)
        if not n:
            raise KeyError(f"{_KINDS[letters][0]}: shape is not part of this TopologyIndex")
        return n - 1

    def face_index(self, face: TopoDS_Shape) -> int:
        """0-based index of ``face`` in ``faces`` (``KeyError`` if absent)."""
        return self._place("F", face)

    def edge_index(self, edge: TopoDS_Shape) -> int:
        """0-based index of ``edge`` in ``edges`` (``KeyError`` if absent)."""
        return self._place("E", edge)

    def vertices_of(self, sub_shape: TopoDS_Shape) -> tuple[int, ...]:
        """0-based indices in ``vertices`` of those of a face or an edge, ascending."""
        own = _map(sub_shape, TopAbs_VERTEX)
        return tuple(sorted(self._place("V", own.FindKey(i)) for i in range(1, own.Size() + 1)))

    # -- adjacency ---------------------------------------------------------------------------
    def adjacent_faces(self, edge_id: str) -> tuple[str, ...]:
        letters, number = self._locate(edge_id)
        if letters != "E":
            raise KeyError(edge_id)
        return tuple(self.faces[i] for i in self.edge_faces[number - 1])

    def flags_of(self, edge_id: str, face_id: str) -> EdgeFaceFlags:
        """Seam/degenerate flags of an incidence (``KeyError`` if the edge is not on the face)."""
        (_, e), (_, f) = self._locate(edge_id), self._locate(face_id)
        return self.flags[(e - 1, f - 1)]

    def surface_type(self, face_id: str) -> str:
        letters, number = self._locate(face_id)
        if letters != "F":
            raise KeyError(face_id)
        return self.surface_types[number - 1]

    @property
    def counts(self) -> dict[str, int]:
        return {
            "faces": len(self.faces),
            "edges": len(self.edges),
            "vertices": len(self.vertices),
            "shells": len(self.shells),
            "solids": len(self.solids),
        }

    def surface_type_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(self.surface_types).items()))

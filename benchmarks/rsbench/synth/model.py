"""Feature-tracking solid model.

``Model`` wraps a ``TopoDS_Shape`` and a set of named face groups. After every
boolean or fillet/chamfer operation, the kernel history (``Modified`` /
``IsDeleted``) is used to carry the groups over to the new shape. Faces that are
new in the result (not a descendant of an old face) are the faces *created* by
the operation. This gives exact face-to-feature ground truth without any
geometric guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCC.Core.GCPnts import GCPnts_AbscissaPoint
from OCC.Core.TopoDS import TopoDS_Shape, topods

from .. import occ_utils as ou


@dataclass
class FeatureRecord:
    feature_id: str
    kind: str
    params: dict[str, Any]
    group: str  # key of the face group that holds the faces created by the feature


@dataclass
class Model:
    shape: TopoDS_Shape
    groups: dict[str, list] = field(default_factory=dict)
    features: list[FeatureRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # -- bookkeeping -----------------------------------------------------
    def _faces(self, shape: TopoDS_Shape) -> list:
        fm = ou.face_map(shape)
        return [fm.FindKey(i) for i in range(1, fm.Size() + 1)]

    def add_group(self, key: str, faces) -> None:
        self.groups.setdefault(key, []).extend(faces)

    def add_feature(self, feature_id: str, kind: str, params: dict[str, Any]) -> str:
        key = f"feat:{feature_id}"
        self.groups.setdefault(key, [])
        self.features.append(FeatureRecord(feature_id, kind, params, key))
        return key

    def _advance(self, op, new_shape: TopoDS_Shape, base_old: TopoDS_Shape) -> list:
        """Carry groups over ``op`` and return the faces created by it."""
        new_faces = self._faces(new_shape)
        new_map = ou.face_map(new_shape)

        def descendants(face) -> list:
            if op.IsDeleted(face):
                return []
            mods = [m for m in op.Modified(face)]
            if mods:
                return [m for m in mods if new_map.Contains(m)]
            return [face] if new_map.Contains(face) else []

        carried: set[int] = set()
        for f in self._faces(base_old):
            for d in descendants(f):
                carried.add(new_map.FindIndex(d))
        for key, faces in self.groups.items():
            out = []
            for f in faces:
                out.extend(descendants(f))
            self.groups[key] = _unique(out, new_map)
        created = [f for f in new_faces if new_map.FindIndex(f) not in carried]
        self.shape = new_shape
        return created

    # -- operations ------------------------------------------------------
    def _assign(self, created: list, feature: str | list[str] | None) -> None:
        names = [feature] if isinstance(feature, str) else (feature or [])
        for name in names:
            self.groups.setdefault(f"feat:{name}", []).extend(created)

    def cut(self, tool: TopoDS_Shape, feature: str | list[str] | None = None) -> None:
        op = BRepAlgoAPI_Cut(self.shape, tool)
        self._boolean(op, feature)

    def fuse(self, tool: TopoDS_Shape, feature: str | list[str] | None = None) -> None:
        op = BRepAlgoAPI_Fuse(self.shape, tool)
        self._boolean(op, feature)

    def _boolean(self, op, feature: str | list[str] | None) -> None:
        if not op.IsDone():
            raise RuntimeError("boolean operation failed")
        created = self._advance(op, op.Shape(), self.shape)
        self._assign(created, feature)

    def fillet(
        self, edges: list, radius: float | list[float], feature: str | list[str] | None = None
    ) -> None:
        op = BRepFilletAPI_MakeFillet(self.shape)
        radii = radius if isinstance(radius, list) else [radius] * len(edges)
        for e, r in zip(edges, radii, strict=True):
            op.Add(r, topods.Edge(e))
        op.Build()
        if not op.IsDone():
            raise RuntimeError("fillet failed")
        created = self._advance(op, op.Shape(), self.shape)
        self.groups.setdefault("role:fillet", []).extend(created)
        self._assign(created, feature)

    def chamfer(self, edges: list, distance: float, feature: str | list[str] | None = None) -> None:
        op = BRepFilletAPI_MakeChamfer(self.shape)
        for e in edges:
            op.Add(distance, topods.Edge(e))
        op.Build()
        if not op.IsDone():
            raise RuntimeError("chamfer failed")
        created = self._advance(op, op.Shape(), self.shape)
        self.groups.setdefault("role:chamfer", []).extend(created)
        self._assign(created, feature)

    # -- resolution ------------------------------------------------------
    def group_indices(self, key: str) -> tuple[int, ...]:
        fm = ou.face_map(self.shape)
        return tuple(sorted({fm.FindIndex(f) for f in self.groups.get(key, []) if fm.Contains(f)}))

    def face_roles(self) -> dict[int, str]:
        roles: dict[int, str] = {}
        for role in ("fillet", "chamfer"):
            for i in self.group_indices(f"role:{role}"):
                roles[i] = role
        return roles

    def face_features(self) -> dict[int, str]:
        out: dict[int, str] = {}
        for rec in self.features:
            for i in self.group_indices(rec.group):
                out.setdefault(i, rec.feature_id)
        return out


def _unique(faces: list, face_map) -> list:
    seen: set[int] = set()
    out = []
    for f in faces:
        i = face_map.FindIndex(f)
        if i and i not in seen:
            seen.add(i)
            out.append(f)
    return out


# -- edge selection ---------------------------------------------------------
def edge_samples(shape: TopoDS_Shape) -> list[tuple[Any, np.ndarray, np.ndarray, str]]:
    """(edge, midpoint, unit tangent at midpoint, curve type) for each edge."""
    from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Line

    em = ou.edge_map(shape)
    out = []
    for i in range(1, em.Size() + 1):
        e = topods.Edge(em.FindKey(i))
        c = BRepAdaptor_Curve(e)
        length = GCPnts_AbscissaPoint.Length(c)
        if length < 1e-12:
            continue
        t = 0.5 * (c.FirstParameter() + c.LastParameter())
        p = c.Value(t)
        d = c.DN(t, 1)
        tangent = np.array([d.X(), d.Y(), d.Z()])
        n = np.linalg.norm(tangent)
        kind = {GeomAbs_Line: "line", GeomAbs_Circle: "circle"}.get(c.GetType(), "other")
        out.append((e, np.array([p.X(), p.Y(), p.Z()]), tangent / n if n > 0 else tangent, kind))
    return out


def select_edges(shape: TopoDS_Shape, pred) -> list:
    """Edges for which ``pred(midpoint, tangent, kind)`` is true."""
    return [e for e, p, t, k in edge_samples(shape) if pred(p, t, k)]

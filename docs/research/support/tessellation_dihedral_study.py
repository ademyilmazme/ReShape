"""How CAD tessellation settings shape the dihedral angles of an STL mesh.

Research support script for Phase 1. It is not production code. Question:
can a dihedral-angle threshold separate true sharp edges from the facet-to-facet
angles inside smooth curved faces and across tangent (G1) edges, for meshes
produced the way CAD systems export STL?

Method:
1. Build a test part with OpenCascade whose B-Rep is known exactly: planes,
   a cylindrical boss and hole (sharp 90 degree edges), filleted vertical
   edges (tangent edges), and a shallow 10 degree sharp edge between two
   planes.
2. Tessellate it with several (linear deflection, angular deflection) pairs,
   keep for each triangle the B-Rep face it came from, and merge the nodes
   exactly as an STL reader would.
3. For every mesh edge, compute the dihedral angle (angle between the two
   facet normals) and classify the edge by ground truth: inside a planar
   face, inside a curved face, on a tangent (G1) B-Rep edge, or on a sharp
   B-Rep edge.
4. Also report triangle shape statistics and the error introduced by storing
   coordinates as 32-bit floats in binary STL.

Run in the activated environment from the repository root:

    python docs/research/support/tessellation_dihedral_study.py
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeHalfSpace,
)
from OCC.Core.BRepTools import breptools
from OCC.Core.GeomAbs import GeomAbs_C0, GeomAbs_Line, GeomAbs_Plane
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pln, gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape

SETTINGS = [  # (linear deflection [mm], angular deflection [rad], label)
    (0.5, 0.5, "coarse (0.5 mm, 0.5 rad)"),
    (0.1, 0.5, "OCCT-like default angle (0.1 mm, 0.5 rad)"),
    (0.05, 0.2, "medium (0.05 mm, 0.2 rad)"),
    (0.01, 0.1, "fine (0.01 mm, 0.1 rad)"),
]


def build_part():
    """60 x 40 x 20 block; filleted vertical edges; boss; hole; 10-degree facet."""
    body = BRepPrimAPI_MakeBox(60.0, 40.0, 20.0).Shape()

    # Shallow sharp edge: remove a wedge so that a plane tilted by 10 degrees
    # meets the top face along x = 40.
    tilt = math.radians(10.0)
    normal = gp_Dir(math.sin(tilt), 0.0, math.cos(tilt))
    plane_face = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(40.0, 0.0, 20.0), normal)).Face()
    half_space = BRepPrimAPI_MakeHalfSpace(plane_face, gp_Pnt(60.0, 20.0, 40.0)).Solid()
    body = BRepAlgoAPI_Cut(body, half_space).Shape()

    # Fillet the four vertical edges (radius 5): tangent (G1) edges.
    fillet = BRepFilletAPI_MakeFillet(body)
    explorer = TopExp_Explorer(body, TopAbs_EDGE)
    while explorer.More():
        edge = topods.Edge(explorer.Current())
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() == GeomAbs_Line:
            d = curve.Line().Direction()
            if abs(d.Z()) > 0.999:
                fillet.Add(5.0, edge)
        explorer.Next()
    body = fillet.Shape()

    up = gp_Dir(0.0, 0.0, 1.0)
    boss = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20.0, 20.0, 20.0), up), 8.0, 6.0).Shape()
    body = BRepAlgoAPI_Fuse(body, boss).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(48.0, 20.0, -1.0), up), 3.0, 30.0).Shape()
    body = BRepAlgoAPI_Cut(body, hole).Shape()

    # Encode G1 regularity on edges so tangent edges are recognisable.
    breplib.EncodeRegularity(body, math.radians(0.01))
    return body


def face_index_map(shape):
    faces = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, faces)
    return faces


def edge_continuity_by_face_pair(shape, faces):
    """(face i, face j) -> set of 'sharp' / 'smooth' for the B-Rep edges they share."""
    edge_faces = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, edge_faces)
    kinds: dict[tuple[int, int], set[str]] = defaultdict(set)
    for i in range(1, edge_faces.Size() + 1):
        edge = topods.Edge(edge_faces.FindKey(i))
        adjacent = list(edge_faces.FindFromIndex(i))
        unique = []
        for f in adjacent:
            idx = faces.FindIndex(f)
            if idx not in unique:
                unique.append(idx)
        if len(unique) != 2:
            continue
        fa, fb = (topods.Face(faces.FindKey(k)) for k in unique)
        smooth = BRep_Tool.Continuity(edge, fa, fb) != GeomAbs_C0
        kinds[tuple(sorted(unique))].add("smooth" if smooth else "sharp")
    return kinds


def tessellate(shape, faces, linear, angular):
    breptools.Clean(shape)
    BRepMesh_IncrementalMesh(shape, linear, False, angular, True)
    points, triangles, owner = [], [], []
    offset = 0
    for fi in range(1, faces.Size() + 1):
        face = topods.Face(faces.FindKey(fi))
        location = TopLoc_Location()
        tri = BRep_Tool.Triangulation(face, location)
        transform = location.Transformation()
        for n in range(1, tri.NbNodes() + 1):
            p = tri.Node(n).Transformed(transform)
            points.append((p.X(), p.Y(), p.Z()))
        reverse = face.Orientation() == TopAbs_REVERSED
        for t in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(t).Get()
            if reverse:
                b, c = c, b
            triangles.append((offset + a - 1, offset + b - 1, offset + c - 1))
            owner.append(fi)
        offset += tri.NbNodes()
    points = np.asarray(points)
    # Merge coincident nodes the way an STL reader welds vertices.
    rounded = np.round(points, 9)
    unique, inverse = np.unique(rounded, axis=0, return_inverse=True)
    triangles = inverse.reshape(-1)[np.asarray(triangles)]
    return unique, triangles, np.asarray(owner)


def surface_kind(faces):
    kinds = {}
    for fi in range(1, faces.Size() + 1):
        kinds[fi] = (
            "plane"
            if BRepAdaptor_Surface(topods.Face(faces.FindKey(fi))).GetType() == GeomAbs_Plane
            else "curved"
        )
    return kinds


def mesh_edges(triangles):
    """Map each undirected mesh edge to the triangles that use it."""
    usage: dict[tuple[int, int], list[int]] = defaultdict(list)
    for t, (a, b, c) in enumerate(triangles):
        for u, v in ((a, b), (b, c), (c, a)):
            usage[(min(u, v), max(u, v))].append(t)
    return usage


def analyse(points, triangles, owner, kinds_by_pair, face_kind):
    v0, v1, v2 = (points[triangles[:, k]] for k in range(3))
    normals = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(normals, axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    groups: dict[str, list[float]] = defaultdict(list)
    non_manifold = 0
    for (_, _), tris in mesh_edges(triangles).items():
        if len(tris) != 2:
            non_manifold += 1
            continue
        t1, t2 = tris
        angle = math.degrees(math.acos(float(np.clip(normals[t1] @ normals[t2], -1.0, 1.0))))
        f1, f2 = int(owner[t1]), int(owner[t2])
        if f1 == f2:
            groups[f"inside {face_kind[f1]} face"].append(angle)
        else:
            kind = kinds_by_pair.get(tuple(sorted((f1, f2))), {"sharp"})
            groups[
                "on tangent (G1) B-Rep edge" if kind == {"smooth"} else "on sharp B-Rep edge"
            ].append(angle)

    # Triangle shape: ratio of longest edge to the height on it (1.15 = equilateral).
    e = np.stack(
        [
            np.linalg.norm(v1 - v0, axis=1),
            np.linalg.norm(v2 - v1, axis=1),
            np.linalg.norm(v0 - v2, axis=1),
        ],
        axis=1,
    )
    longest = e.max(axis=1)
    aspect = longest / (2.0 * areas / longest)
    return groups, aspect, non_manifold


def float32_error(points):
    stored = points.astype(np.float32).astype(np.float64)
    extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
    return float(np.max(np.abs(stored - points))), extent


def main() -> int:
    part = build_part()
    faces = face_index_map(part)
    kinds_by_pair = edge_continuity_by_face_pair(part, faces)
    face_kind = surface_kind(faces)
    n_smooth = sum(1 for k in kinds_by_pair.values() if k == {"smooth"})
    n_sharp = sum(1 for k in kinds_by_pair.values() if "sharp" in k)
    print(
        f"Test part: {faces.Size()} B-Rep faces; face pairs sharing a sharp edge: {n_sharp}, "
        f"sharing only tangent edges: {n_smooth}"
    )
    print(
        "Design dihedral angles at sharp edges: "
        "90 deg (box, boss, hole) and 10 deg (tilted facet).\n"
    )

    order = [
        "inside plane face",
        "inside curved face",
        "on tangent (G1) B-Rep edge",
        "on sharp B-Rep edge",
    ]
    for linear, angular, label in SETTINGS:
        points, triangles, owner = tessellate(part, faces, linear, angular)
        groups, aspect, non_manifold = analyse(points, triangles, owner, kinds_by_pair, face_kind)
        err32, extent = float32_error(points)
        print(
            f"## {label}: {len(triangles)} triangles, {len(points)} vertices, "
            f"non-manifold or boundary edges: {non_manifold}"
        )
        print(
            f"   triangle aspect (longest edge / its height): median {np.median(aspect):.1f}, "
            f"95th pct {np.percentile(aspect, 95):.1f}, max {aspect.max():.0f}"
        )
        print(f"   float32 STL coordinate error: max {err32:.1e} mm on a {extent:.0f} mm part")
        for name in order:
            values = np.asarray(groups.get(name, []))
            if values.size == 0:
                print(f"   {name:30s}: none")
                continue
            print(
                f"   {name:30s}: n={values.size:5d}  min {values.min():6.2f}  "
                f"median {np.median(values):6.2f}  99th pct {np.percentile(values, 99):6.2f}  "
                f"max {values.max():6.2f}  [deg]"
            )
        smooth_max = max(
            (np.max(groups[g]) for g in order[:3] if groups.get(g)), default=float("nan")
        )
        sharp_vals = np.asarray(groups.get("on sharp B-Rep edge", []))
        sharp_min = float(sharp_vals.min()) if sharp_vals.size else float("nan")
        verdict = "SEPARABLE" if smooth_max < sharp_min else "OVERLAP"
        print(
            f"   => largest non-sharp angle {smooth_max:.2f} vs smallest sharp-edge angle "
            f"{sharp_min:.2f}: {verdict} by a single global threshold\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

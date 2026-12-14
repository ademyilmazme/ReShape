"""Which mesh samples should an analytic fit use on a CAD-exported STL?

Research support script for Phase 1. It is not production code. In an STL
exported from a CAD kernel, mesh vertices are computed on the exact surface,
while facet interiors are chords that lie inside convex curved surfaces. This
script measures how much that matters for cylinder fitting, comparing three
sample sets taken from the same tessellation:

- the mesh vertices,
- the triangle centroids,
- points sampled uniformly by area on the facets,

on a full cylinder and on a 90-degree fillet strip (a partial cylinder of small
angular extent), for a coarse and a fine tessellation. The fit is a plain
geometric (orthogonal distance) least-squares cylinder fit started from a
perturbed initial guess.

Run in the activated environment from the repository root:

    python docs/research/support/fit_sampling_study.py
"""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.BRepTools import breptools
from OCC.Core.GeomAbs import GeomAbs_Cylinder
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods
from scipy.optimize import least_squares

RNG = np.random.default_rng(7)


def cylinder_faces(shape):
    out = []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = topods.Face(explorer.Current())
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() == GeomAbs_Cylinder:
            out.append((face, surface.Cylinder().Radius()))
        explorer.Next()
    return out


def face_mesh(face):
    location = TopLoc_Location()
    tri = BRep_Tool.Triangulation(face, location)
    trsf = location.Transformation()
    nodes = []
    for i in range(1, tri.NbNodes() + 1):
        p = tri.Node(i).Transformed(trsf)
        nodes.append((p.X(), p.Y(), p.Z()))
    tris = [tuple(k - 1 for k in tri.Triangle(i).Get()) for i in range(1, tri.NbTriangles() + 1)]
    # Same float32 rounding as a binary STL file.
    nodes = np.asarray(nodes).astype(np.float32).astype(np.float64)
    return nodes, np.asarray(tris)


def area_samples(nodes, tris, count):
    a, b, c = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    pick = RNG.choice(len(tris), size=count, p=areas / areas.sum())
    r1, r2 = RNG.random(count), RNG.random(count)
    s = np.sqrt(r1)
    return (
        (1 - s)[:, None] * a[pick] + (s * (1 - r2))[:, None] * b[pick] + (s * r2)[:, None] * c[pick]
    )


def fit_cylinder(points, axis0, point0, radius0):
    """Orthogonal-distance cylinder fit: parameters (point on axis, axis angles, radius)."""
    axis0 = axis0 / np.linalg.norm(axis0)

    def unpack(x):
        theta, phi = x[3], x[4]
        axis = np.array(
            [math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)]
        )
        return x[:3], axis, x[5]

    def residuals(x):
        p0, axis, radius = unpack(x)
        return np.linalg.norm(np.cross(points - p0, axis), axis=1) - radius

    theta0 = math.acos(float(np.clip(axis0[2], -1.0, 1.0)))
    phi0 = math.atan2(axis0[1], axis0[0])
    x0 = np.concatenate([point0, [theta0, phi0, radius0]])
    result = least_squares(residuals, x0, method="lm", xtol=1e-14, ftol=1e-14)
    _, axis, radius = unpack(result.x)
    return radius, axis


def run_case(label, shape, select, linear, angular):
    breptools.Clean(shape)
    BRepMesh_IncrementalMesh(shape, linear, False, angular, True)
    face, true_radius = select(cylinder_faces(shape))
    surface = BRepAdaptor_Surface(face).Cylinder()
    true_axis = np.array(
        [
            surface.Axis().Direction().X(),
            surface.Axis().Direction().Y(),
            surface.Axis().Direction().Z(),
        ]
    )
    loc = surface.Location()
    true_point = np.array([loc.X(), loc.Y(), loc.Z()])

    nodes, tris = face_mesh(face)
    centroids = nodes[tris].mean(axis=1)
    samples = area_samples(nodes, tris, 2000)

    # Perturbed start: axis tilted by 2 degrees, centre moved, radius off by 10 %.
    tilt = np.cross(true_axis, [0.3, 0.5, 0.8])
    tilt /= np.linalg.norm(tilt)
    axis0 = true_axis + math.tan(math.radians(2.0)) * tilt
    point0 = true_point + 0.05 * true_radius * np.array([1.0, -1.0, 0.5])

    print(
        f"## {label}: tessellation ({linear} mm, {angular} rad), {len(tris)} triangles, "
        f"{len(nodes)} vertices, true radius {true_radius:g} mm"
    )
    for name, pts in (
        ("vertices", nodes),
        ("triangle centroids", centroids),
        ("area samples", samples),
    ):
        radius, axis = fit_cylinder(pts, axis0, point0, 1.1 * true_radius)
        angle = math.degrees(math.acos(min(1.0, abs(float(axis @ true_axis)))))
        print(
            f"   {name:18s}: n={len(pts):5d}  radius error {radius - true_radius:+.2e} mm "
            f"({(radius - true_radius) / true_radius:+.2e} rel)  axis error {angle:.2e} deg"
        )
    print()


def first(faces):
    return faces[0]


def largest_radius(faces):
    return max(faces, key=lambda f: f[1])


def main() -> int:
    for linear, angular in ((0.5, 0.5), (0.01, 0.1)):
        run_case(
            "full cylinder R=10, height 30",
            BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape(),
            first,
            linear,
            angular,
        )
        box = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
        fillet = BRepFilletAPI_MakeFillet(box)
        fillet.Add(3.0, topods.Edge(TopExp_Explorer(box, TopAbs_EDGE).Current()))
        run_case(
            "90-degree fillet strip R=3, length 20", fillet.Shape(), largest_radius, linear, angular
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

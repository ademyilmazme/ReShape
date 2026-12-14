"""Verify which reconstruction-related APIs exist in the installed ReShape stack.

Research support script for Phase 1 (literature review). It is not production
code and implements no reconstruction algorithm. It answers one question:
"is this class or function really available in the installed versions?"

Part 1 checks that names can be imported from pythonocc-core, trimesh and SciPy.
Part 2 runs a few minimal calls on generated geometry to confirm that key
operations behave as the OpenCascade documentation describes.

Run from the repository root in the activated environment:

    python docs/research/support/probe_stack_capabilities.py

It prints a Markdown report to stdout. The verified results are recorded in
docs/research/13_technology_compatibility.md.
"""

from __future__ import annotations

import importlib
import math
import sys
import traceback
from collections.abc import Callable

import numpy as np

# --------------------------------------------------------------------------
# Part 1: name availability
# --------------------------------------------------------------------------
# capability group -> list of (module, [names]); a name may be "Class.method".
OCC_NAMES: dict[str, list[tuple[str, list[str]]]] = {
    "Elementary geometry (gp, Geom)": [
        ("OCC.Core.gp", ["gp_Pln", "gp_Cylinder", "gp_Cone", "gp_Sphere", "gp_Torus", "gp_Ax3"]),
        (
            "OCC.Core.Geom",
            [
                "Geom_Plane",
                "Geom_CylindricalSurface",
                "Geom_ConicalSurface",
                "Geom_SphericalSurface",
                "Geom_ToroidalSurface",
                "Geom_SurfaceOfRevolution",
                "Geom_SurfaceOfLinearExtrusion",
                "Geom_BSplineSurface",
                "Geom_BSplineCurve",
                "Geom_RectangularTrimmedSurface",
                "Geom_OffsetSurface",
            ],
        ),
        ("OCC.Core.Geom2d", ["Geom2d_Line", "Geom2d_Circle", "Geom2d_BSplineCurve"]),
        ("OCC.Core.GC", ["GC_MakeCircle", "GC_MakeArcOfCircle", "GC_MakeSegment"]),
        ("OCC.Core.ElSLib", ["elslib"]),
    ],
    "Curve and surface fitting / approximation": [
        ("OCC.Core.GeomAPI", ["GeomAPI_PointsToBSpline", "GeomAPI_PointsToBSplineSurface"]),
        ("OCC.Core.GeomAPI", ["GeomAPI_Interpolate", "GeomAPI_ProjectPointOnSurf"]),
        ("OCC.Core.Geom2dAPI", ["Geom2dAPI_PointsToBSpline", "Geom2dAPI_Interpolate"]),
        (
            "OCC.Core.GeomPlate",
            [
                "GeomPlate_BuildPlateSurface",
                "GeomPlate_PointConstraint",
                "GeomPlate_CurveConstraint",
                "GeomPlate_MakeApprox",
                "GeomPlate_Surface",
            ],
        ),
        ("OCC.Core.AppDef", ["AppDef_BSplineCompute", "AppDef_Variational", "AppDef_MultiLine"]),
        ("OCC.Core.Approx", ["Approx_Curve3d", "Approx_CurveOnSurface"]),
        ("OCC.Core.GProp", ["GProp_PEquation"]),
        ("OCC.Core.GeomConvert", ["geomconvert", "GeomConvert_ApproxSurface"]),
        ("OCC.Core.GeomConvert", ["GeomConvert_SurfToAnaSurf", "GeomConvert_CurveToAnaCurve"]),
        ("OCC.Core.BRepOffsetAPI", ["BRepOffsetAPI_MakeFilling"]),
        ("OCC.Core.BRepFill", ["BRepFill_Filling"]),
        ("OCC.Core.GeomFill", ["GeomFill_BSplineCurves", "GeomFill_ConstrainedFilling"]),
        ("OCC.Core.GeomFill", ["GeomFill_Gordon", "GeomFill_NSections"]),
        ("OCC.Core.GeomLib", ["geomlib", "GeomLib_IsPlanarSurface"]),
        ("OCC.Core.GeomLProp", ["GeomLProp_SLProps"]),
        ("OCC.Core.ShapeAnalysis", ["ShapeAnalysis_Surface", "ShapeAnalysis_Curve"]),
        ("OCC.Core.Extrema", ["Extrema_ExtPS"]),
        ("OCC.Core.math", ["math_BFGS", "math_FunctionSetRoot", "math_NewtonMinimum"]),
    ],
    "Surface and curve intersection": [
        ("OCC.Core.GeomAPI", ["GeomAPI_IntSS", "GeomAPI_IntCS", "GeomAPI_ExtremaCurveCurve"]),
        ("OCC.Core.IntAna", ["IntAna_QuadQuadGeo", "IntAna_Int3Pln", "IntAna_IntConicQuad"]),
        ("OCC.Core.GeomInt", ["GeomInt_IntSS"]),
        ("OCC.Core.IntPatch", ["IntPatch_Intersection"]),
        ("OCC.Core.IntTools", ["IntTools_FaceFace", "IntTools_EdgeEdge"]),
        ("OCC.Core.BRepAlgoAPI", ["BRepAlgoAPI_Section"]),
        ("OCC.Core.Geom2dAPI", ["Geom2dAPI_InterCurveCurve"]),
        ("OCC.Core.BRepExtrema", ["BRepExtrema_DistShapeShape"]),
    ],
    "B-Rep construction": [
        (
            "OCC.Core.BRepBuilderAPI",
            [
                "BRepBuilderAPI_MakeVertex",
                "BRepBuilderAPI_MakeEdge",
                "BRepBuilderAPI_MakeWire",
                "BRepBuilderAPI_MakeFace",
                "BRepBuilderAPI_MakeShell",
                "BRepBuilderAPI_MakeSolid",
                "BRepBuilderAPI_Sewing",
                "BRepBuilderAPI_NurbsConvert",
                "BRepBuilderAPI_MakeShapeOnMesh",
            ],
        ),
        ("OCC.Core.BRep", ["BRep_Builder", "BRep_Tool"]),
        ("OCC.Core.BRepLib", ["breplib", "BRepLib_FindSurface"]),
        ("OCC.Core.BRepTools", ["breptools", "BRepTools_ReShape", "BRepTools_WireExplorer"]),
        ("OCC.Core.BRepPrimAPI", ["BRepPrimAPI_MakePrism", "BRepPrimAPI_MakeRevol"]),
        ("OCC.Core.BRepOffsetAPI", ["BRepOffsetAPI_MakePipe", "BRepOffsetAPI_ThruSections"]),
        ("OCC.Core.BRepOffsetAPI", ["BRepOffsetAPI_NormalProjection"]),
        ("OCC.Core.BRepFilletAPI", ["BRepFilletAPI_MakeFillet", "BRepFilletAPI_MakeChamfer"]),
        ("OCC.Core.BRepFeat", ["BRepFeat_MakePrism", "BRepFeat_MakeCylindricalHole"]),
        ("OCC.Core.BRepFeat", ["BRepFeat_SplitShape"]),
        ("OCC.Core.ShapeConstruct", ["ShapeConstruct_ProjectCurveOnSurface"]),
    ],
    "Boolean operations and cell complexes": [
        ("OCC.Core.BRepAlgoAPI", ["BRepAlgoAPI_Fuse", "BRepAlgoAPI_Cut", "BRepAlgoAPI_Common"]),
        ("OCC.Core.BRepAlgoAPI", ["BRepAlgoAPI_Splitter", "BRepAlgoAPI_Defeaturing"]),
        ("OCC.Core.BRepAlgoAPI", ["BRepAlgoAPI_Check"]),
        ("OCC.Core.BOPAlgo", ["BOPAlgo_Builder", "BOPAlgo_CellsBuilder", "BOPAlgo_MakerVolume"]),
        ("OCC.Core.BOPAlgo", ["BOPAlgo_BuilderSolid", "BOPAlgo_RemoveFeatures"]),
        ("OCC.Core.BOPAlgo", ["BOPAlgo_ArgumentAnalyzer", "BOPAlgo_CheckerSI"]),
    ],
    "Shape healing and analysis": [
        (
            "OCC.Core.ShapeFix",
            [
                "ShapeFix_Shape",
                "ShapeFix_Face",
                "ShapeFix_Wire",
                "ShapeFix_Shell",
                "ShapeFix_Solid",
                "ShapeFix_ShapeTolerance",
                "ShapeFix_Wireframe",
                "ShapeFix_FixSmallFace",
            ],
        ),
        (
            "OCC.Core.ShapeUpgrade",
            [
                "ShapeUpgrade_UnifySameDomain",
                "ShapeUpgrade_ShapeDivideContinuity",
                "ShapeUpgrade_RemoveInternalWires",
            ],
        ),
        ("OCC.Core.ShapeCustom", ["shapecustom", "ShapeCustom_Surface"]),
        (
            "OCC.Core.ShapeAnalysis",
            [
                "ShapeAnalysis_ShapeTolerance",
                "ShapeAnalysis_FreeBounds",
                "ShapeAnalysis_CanonicalRecognition",
                "ShapeAnalysis_Edge",
                "ShapeAnalysis_Wire",
                "ShapeAnalysis_CheckSmallFace",
                "ShapeAnalysis_ShapeContents",
            ],
        ),
    ],
    "Topology traversal, classification and properties": [
        ("OCC.Core.TopExp", ["TopExp_Explorer", "topexp"]),
        ("OCC.Core.TopTools", ["TopTools_IndexedDataMapOfShapeListOfShape"]),
        ("OCC.Core.TopTools", ["TopTools_IndexedMapOfShape", "TopTools_ListOfShape"]),
        ("OCC.Core.BRepAdaptor", ["BRepAdaptor_Surface", "BRepAdaptor_Curve"]),
        ("OCC.Core.BRepClass3d", ["BRepClass3d_SolidClassifier"]),
        ("OCC.Core.BRepClass", ["BRepClass_FaceClassifier"]),
        ("OCC.Core.BRepGProp", ["brepgprop"]),
        ("OCC.Core.BRepBndLib", ["brepbndlib"]),
        ("OCC.Core.Bnd", ["Bnd_Box", "Bnd_OBB"]),
    ],
    "Validation": [
        ("OCC.Core.BRepCheck", ["BRepCheck_Analyzer"]),
        ("OCC.Core.BRepExtrema", ["BRepExtrema_ShapeProximity", "BRepExtrema_SelfIntersection"]),
        ("OCC.Core.BRepMesh", ["BRepMesh_IncrementalMesh"]),
        ("OCC.Core.BRepLib", ["BRepLib_ValidateEdge"]),
    ],
    "Mesh data inside OpenCascade": [
        ("OCC.Core.RWStl", ["rwstl"]),
        ("OCC.Core.StlAPI", ["StlAPI_Reader", "StlAPI_Writer"]),
        ("OCC.Core.Poly", ["Poly_Triangulation", "Poly_Connect", "Poly_MergeNodesTool"]),
        ("OCC.Core.MeshVS", ["MeshVS_Mesh"]),
    ],
    "Data exchange": [
        ("OCC.Core.STEPControl", ["STEPControl_Writer", "STEPControl_Reader"]),
        ("OCC.Core.STEPCAFControl", ["STEPCAFControl_Writer", "STEPCAFControl_Reader"]),
        ("OCC.Core.Interface", ["Interface_Static"]),
        ("OCC.Core.IGESControl", ["IGESControl_Writer", "IGESControl_Reader"]),
        ("OCC.Core.XCAFDoc", ["XCAFDoc_DocumentTool"]),
        ("OCC.Core.TDocStd", ["TDocStd_Document"]),
    ],
    "Native visualization": [
        ("OCC.Core.V3d", ["V3d_View", "V3d_Viewer"]),
        ("OCC.Core.AIS", ["AIS_InteractiveContext", "AIS_Shape", "AIS_ColoredShape"]),
        ("OCC.Core.AIS", ["AIS_Triangulation", "AIS_PointCloud", "AIS_ViewCube"]),
        ("OCC.Display.OCCViewer", ["Viewer3d", "OffscreenRenderer"]),
    ],
}

OTHER_NAMES: dict[str, list[tuple[str, list[str]]]] = {
    "trimesh": [
        ("trimesh", ["Trimesh", "load_mesh"]),
        ("trimesh.repair", ["fix_normals", "fix_winding", "fix_inversion", "fill_holes"]),
        ("trimesh.repair", ["broken_faces"]),
        ("trimesh.graph", ["face_adjacency", "connected_components", "split", "facets"]),
        ("trimesh.grouping", ["merge_vertices", "group_rows", "unique_rows"]),
        ("trimesh.curvature", ["discrete_gaussian_curvature_measure"]),
        ("trimesh.curvature", ["discrete_mean_curvature_measure", "vertex_defects"]),
        ("trimesh.registration", ["icp", "procrustes", "mesh_other"]),
        ("trimesh.registration", ["nricp_amberg", "nricp_sumner"]),
        ("trimesh.proximity", ["closest_point", "signed_distance", "ProximityQuery"]),
        ("trimesh.sample", ["sample_surface", "sample_surface_even"]),
        ("trimesh.smoothing", ["filter_laplacian", "filter_taubin", "filter_humphrey"]),
        ("trimesh.remesh", ["subdivide", "subdivide_to_size"]),
        ("trimesh.points", ["plane_fit", "major_axis"]),
        ("trimesh.nsphere", ["fit_nsphere", "minimum_nsphere"]),
        (
            "trimesh.triangles",
            ["mass_properties", "barycentric_to_points", "points_to_barycentric"],
        ),
        ("trimesh.comparison", ["identifier_simple"]),
        ("trimesh.bounds", ["oriented_bounds", "minimum_cylinder"]),
        ("trimesh.inertia", ["principal_axis"]),
    ],
    "SciPy": [
        ("scipy.optimize", ["least_squares", "minimize", "linear_sum_assignment", "lsq_linear"]),
        ("scipy.optimize", ["NonlinearConstraint", "LinearConstraint"]),
        ("scipy.linalg", ["lstsq", "svd", "eigh", "null_space", "qr", "solve"]),
        ("scipy.sparse", ["csr_array", "coo_array"]),
        ("scipy.sparse.linalg", ["lsqr", "lsmr", "spsolve", "eigsh", "splu"]),
        ("scipy.sparse.csgraph", ["connected_components", "minimum_spanning_tree", "dijkstra"]),
        ("scipy.spatial", ["cKDTree", "ConvexHull", "Delaunay", "distance"]),
        ("scipy.spatial.transform", ["Rotation"]),
        ("scipy.interpolate", ["BSpline", "make_lsq_spline", "LSQBivariateSpline"]),
        ("scipy.interpolate", ["RBFInterpolator", "bisplrep", "splprep"]),
        ("scipy.stats", ["chi2", "f", "median_abs_deviation"]),
        ("scipy.cluster.hierarchy", ["linkage", "fcluster"]),
    ],
}

OPTIONAL_MODULES = [
    "rtree",
    "networkx",
    "shapely",
    "embreex",
    "pyembree",
    "manifold3d",
    "mapbox_earcut",
    "open3d",
    "pymeshlab",
    "igl",
    "sklearn",
    "torch",
    "vtk",
    "OCP",
    "cadquery",
    "numba",
    "PIL",
    "lxml",
    "sympy",
]


def check_names(table: dict[str, list[tuple[str, list[str]]]]) -> tuple[list[str], int, int]:
    lines: list[str] = []
    ok = missing = 0
    for group, entries in table.items():
        lines.append(f"\n### {group}\n")
        lines.append("| Module | Name | Available |")
        lines.append("|---|---|---|")
        for module_name, names in entries:
            try:
                module = importlib.import_module(module_name)
                error = None
            except Exception as exc:  # noqa: BLE001 - report any import failure
                module, error = None, f"{type(exc).__name__}: {exc}"
            for name in names:
                if module is None:
                    status = f"NO (import failed: {error})"
                else:
                    target: object = module
                    found = True
                    for part in name.split("."):
                        if not hasattr(target, part):
                            found = False
                            break
                        target = getattr(target, part)
                    status = "yes" if found else "NO"
                ok += status == "yes"
                missing += status != "yes"
                lines.append(f"| `{module_name}` | `{name}` | {status} |")
    return lines, ok, missing


# --------------------------------------------------------------------------
# Part 2: minimal behaviour probes
# --------------------------------------------------------------------------
def probe_intersection_plane_cylinder() -> str:
    from OCC.Core.Geom import Geom_CylindricalSurface, Geom_Plane
    from OCC.Core.GeomAPI import GeomAPI_IntSS
    from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt

    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5.0)
    results = []
    for label, normal in (
        ("perpendicular", (0, 0, 1)),
        ("oblique", (0, 1, 1)),
        ("parallel", (1, 0, 0)),
    ):
        plane = Geom_Plane(gp_Pln(gp_Pnt(0, 0, 3), gp_Dir(*normal)))
        inter = GeomAPI_IntSS(plane, cyl, 1e-7)
        kinds = [inter.Line(i + 1).DynamicType().Name() for i in range(inter.NbLines())]
        results.append(f"{label}: done={inter.IsDone()}, curves={kinds}")
    return "; ".join(results)


def probe_intersection_tangent() -> str:
    """Plane tangent to a cylinder: the ill-conditioned smooth-edge case."""
    from OCC.Core.Geom import Geom_CylindricalSurface, Geom_Plane
    from OCC.Core.GeomAPI import GeomAPI_IntSS
    from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt

    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5.0)
    out = []
    for offset in (5.0, 5.0 - 1e-6, 5.0 + 1e-6):
        plane = Geom_Plane(gp_Pln(gp_Pnt(offset, 0, 0), gp_Dir(1, 0, 0)))
        inter = GeomAPI_IntSS(plane, cyl, 1e-7)
        out.append(f"x={offset!r}: done={inter.IsDone()}, n_curves={inter.NbLines()}")
    return "; ".join(out)


def probe_bspline_surface_fit() -> str:
    from OCC.Core.GeomAbs import GeomAbs_C2
    from OCC.Core.GeomAPI import GeomAPI_PointsToBSplineSurface, GeomAPI_ProjectPointOnSurf
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.TColgp import TColgp_Array2OfPnt

    n = 25
    us = np.linspace(-1.0, 1.0, n)

    def height(x: float, y: float) -> float:
        return 0.3 * math.sin(2.0 * x) * math.cos(1.5 * y)

    grid = TColgp_Array2OfPnt(1, n, 1, n)
    for i, x in enumerate(us, start=1):
        for j, y in enumerate(us, start=1):
            grid.SetValue(i, j, gp_Pnt(float(x), float(y), height(x, y)))
    fitter = GeomAPI_PointsToBSplineSurface(grid, 3, 8, GeomAbs_C2, 1e-4)
    surf = fitter.Surface()
    rng = np.random.default_rng(0)
    worst = 0.0
    for x, y in rng.uniform(-0.95, 0.95, size=(200, 2)):
        proj = GeomAPI_ProjectPointOnSurf(gp_Pnt(float(x), float(y), height(x, y)), surf)
        worst = max(worst, proj.LowerDistance())
    return (
        f"gridded points only (Array2OfPnt); result degree=({surf.UDegree()},{surf.VDegree()}), "
        f"poles={surf.NbUPoles()}x{surf.NbVPoles()}, requested tol=1e-4, "
        f"max distance at 200 off-grid test points={worst:.2e}"
    )


def probe_plate_surface_scattered() -> str:
    from OCC.Core.GeomPlate import (
        GeomPlate_BuildPlateSurface,
        GeomPlate_MakeApprox,
        GeomPlate_PointConstraint,
    )
    from OCC.Core.gp import gp_Pnt

    rng = np.random.default_rng(1)
    pts = rng.uniform(-1.0, 1.0, size=(60, 2))
    builder = GeomPlate_BuildPlateSurface(3, 15, 2)
    for x, y in pts:
        z = 0.2 * x * x - 0.1 * y
        builder.Add(GeomPlate_PointConstraint(gp_Pnt(float(x), float(y), float(z)), 0))
    builder.Perform()
    if not builder.IsDone():
        return "GeomPlate_BuildPlateSurface.Perform() did not finish"
    approx = GeomPlate_MakeApprox(builder.Surface(), 1e-4, 8, 8, 1e-3, 0)
    surf = approx.Surface()
    return (
        f"scattered (unorganised) points accepted; G0 error reported={builder.G0Error():.2e}; "
        f"approximated B-spline degree=({surf.UDegree()},{surf.VDegree()}), "
        f"poles={surf.NbUPoles()}x{surf.NbVPoles()}"
    )


def probe_canonical_recognition() -> str:
    """Convert an analytic cylinder face to NURBS, then ask OCCT to recognise it again."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCC.Core.gp import gp_Cylinder
    from OCC.Core.ShapeAnalysis import ShapeAnalysis_CanonicalRecognition
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer

    solid = BRepPrimAPI_MakeCylinder(5.0, 20.0).Shape()
    nurbs = BRepBuilderAPI_NurbsConvert(solid, True).Shape()
    explorer = TopExp_Explorer(nurbs, TopAbs_FACE)
    found = []
    while explorer.More():
        recogniser = ShapeAnalysis_CanonicalRecognition(explorer.Current())
        cylinder = gp_Cylinder()
        if recogniser.IsCylinder(1e-6, cylinder):
            found.append(f"cylinder R={cylinder.Radius():.6f}, gap={recogniser.GetGap():.1e}")
        explorer.Next()
    return f"faces recognised as cylinder after NURBS conversion: {found}"


def probe_sewing_to_solid() -> str:
    """Explode a solid into faces, sew them back, build a solid, check validity."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SHELL
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    solid = BRepPrimAPI_MakeCylinder(5.0, 20.0).Shape()
    sewing = BRepBuilderAPI_Sewing(1e-6)
    explorer = TopExp_Explorer(solid, TopAbs_FACE)
    n_faces = 0
    while explorer.More():
        sewing.Add(explorer.Current())
        n_faces += 1
        explorer.Next()
    sewing.Perform()
    sewn = sewing.SewedShape()
    shell_explorer = TopExp_Explorer(sewn, TopAbs_SHELL)
    shell = topods.Shell(shell_explorer.Current()) if shell_explorer.More() else topods.Shell(sewn)
    maker = BRepBuilderAPI_MakeSolid(shell)
    rebuilt = maker.Solid()
    props = GProp_GProps()
    brepgprop.VolumeProperties(rebuilt, props)
    exact = math.pi * 25.0 * 20.0
    return (
        f"{n_faces} faces sewn; free edges={sewing.NbFreeEdges()}; "
        f"valid={BRepCheck_Analyzer(rebuilt).IsValid()}; "
        f"|volume| relative error={abs(abs(props.Mass()) - exact) / exact:.1e} "
        f"(sign={'+' if props.Mass() > 0 else '-'}; orientation must be fixed if negative)"
    )


def probe_trimmed_face_from_surface_and_wire() -> str:
    """Build a face from an analytic surface and a closed 3D wire lying on it."""
    from OCC.Core.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.Geom import Geom_Plane
    from OCC.Core.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pln, gp_Pnt
    from OCC.Core.GProp import GProp_GProps

    plane = Geom_Plane(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)))
    circle = gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 4.0)
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circle).Edge()).Wire()
    maker = BRepBuilderAPI_MakeFace(plane, wire, True)
    face = maker.Face()
    props = GProp_GProps()
    brepgprop.SurfaceProperties(face, props)
    return (
        f"IsDone={maker.IsDone()}; valid={BRepCheck_Analyzer(face).IsValid()}; "
        f"area relative error={abs(props.Mass() - math.pi * 16.0) / (math.pi * 16.0):.1e}"
    )


def probe_defeaturing() -> str:
    """Fillet a box edge, then remove the fillet face with BRepAlgoAPI_Defeaturing."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.GeomAbs import GeomAbs_Cylinder
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    box = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
    fillet = BRepFilletAPI_MakeFillet(box)
    fillet.Add(2.0, topods.Edge(TopExp_Explorer(box, TopAbs_EDGE).Current()))
    filleted = fillet.Shape()
    remover = BRepAlgoAPI_Defeaturing()
    remover.SetShape(filleted)
    explorer = TopExp_Explorer(filleted, TopAbs_FACE)
    n_removed = 0
    while explorer.More():
        if BRepAdaptor_Surface(topods.Face(explorer.Current())).GetType() == GeomAbs_Cylinder:
            remover.AddFaceToRemove(explorer.Current())
            n_removed += 1
        explorer.Next()
    remover.Build()
    result = remover.Shape()
    props = GProp_GProps()
    brepgprop.VolumeProperties(result, props)
    return (
        f"fillet faces removed={n_removed}; done={remover.IsDone()}; "
        f"valid={BRepCheck_Analyzer(result).IsValid()}; "
        f"volume={props.Mass():.6f} (sharp box = 1000)"
    )


def probe_maker_volume() -> str:
    """Build solids from unconnected faces of a box (cell-complex route to a solid)."""
    from OCC.Core.BOPAlgo import BOPAlgo_MakerVolume
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCC.Core.TopExp import TopExp_Explorer

    box = BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape()
    maker = BOPAlgo_MakerVolume()
    explorer = TopExp_Explorer(box, TopAbs_FACE)
    while explorer.More():
        maker.AddArgument(explorer.Current())
        explorer.Next()
    maker.Perform()
    result = maker.Shape()
    n_solids = 0
    solids = TopExp_Explorer(result, TopAbs_SOLID)
    while solids.More():
        n_solids += 1
        solids.Next()
    props = GProp_GProps()
    brepgprop.VolumeProperties(result, props)
    return (
        f"errors={maker.HasErrors()}; solids={n_solids}; "
        f"valid={BRepCheck_Analyzer(result).IsValid()}; volume={props.Mass():.3f} (expected 6000)"
    )


def probe_shape_on_mesh() -> str:
    """BRepBuilderAPI_MakeShapeOnMesh: the one-face-per-triangle conversion to avoid."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeShapeOnMesh
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopLoc import TopLoc_Location
    from OCC.Core.TopoDS import topods

    solid = BRepPrimAPI_MakeCylinder(5.0, 20.0).Shape()
    BRepMesh_IncrementalMesh(solid, 0.05, False, 0.2, True)
    explorer = TopExp_Explorer(solid, TopAbs_FACE)
    from OCC.Core.BRep import BRep_Tool

    tri = BRep_Tool.Triangulation(topods.Face(explorer.Current()), TopLoc_Location())
    maker = BRepBuilderAPI_MakeShapeOnMesh(tri)
    maker.Build()
    n_faces = 0
    faces = TopExp_Explorer(maker.Shape(), TopAbs_FACE)
    while faces.More():
        n_faces += 1
        faces.Next()
    return (
        f"lateral face triangulation with {tri.NbTriangles()} triangles -> "
        f"{n_faces} planar B-Rep faces"
    )


def probe_trimesh_functions() -> str:
    import trimesh

    mesh = trimesh.creation.cylinder(radius=5.0, height=20.0, sections=32)
    out = []

    def attempt(label: str, func: Callable[[], object]) -> None:
        try:
            value = func()
            out.append(f"{label}: ok ({value})")
        except Exception as exc:  # noqa: BLE001 - the point is to record what fails
            out.append(f"{label}: FAILS ({type(exc).__name__}: {str(exc)[:80]})")

    attempt("facets (coplanar groups)", lambda: len(mesh.facets))
    attempt("face_adjacency_angles", lambda: mesh.face_adjacency_angles.shape)
    attempt("split (components)", lambda: len(mesh.split(only_watertight=False)))
    attempt("vertex_defects", lambda: mesh.vertex_defects.shape)
    attempt(
        "discrete_mean_curvature_measure",
        lambda: (
            trimesh.curvature.discrete_mean_curvature_measure(mesh, mesh.vertices[:5], 1.0).shape
        ),
    )
    attempt(
        "proximity.closest_point",
        lambda: trimesh.proximity.closest_point(mesh, [[9.0, 0.0, 0.0]])[1],
    )
    attempt("nearest.signed_distance", lambda: mesh.nearest.signed_distance([[0.0, 0.0, 0.0]]))
    attempt("contains (ray)", lambda: mesh.contains([[0.0, 0.0, 0.0]]))
    attempt("sample_surface", lambda: trimesh.sample.sample_surface(mesh, 100, seed=0)[0].shape)
    attempt(
        "registration.icp",
        lambda: trimesh.registration.icp(mesh.vertices, mesh, max_iterations=2)[2],
    )
    attempt("nsphere.fit_nsphere", lambda: trimesh.nsphere.fit_nsphere(mesh.vertices)[1])
    attempt("points.plane_fit", lambda: trimesh.points.plane_fit(mesh.vertices[:10])[1])
    attempt(
        "smoothing.filter_taubin",
        lambda: trimesh.smoothing.filter_taubin(mesh.copy(), iterations=1).is_watertight,
    )
    attempt(
        "simplify_quadric_decimation",
        lambda: len(mesh.simplify_quadric_decimation(face_count=40).faces),
    )
    attempt("repair.fill_holes", lambda: trimesh.repair.fill_holes(mesh.copy()))
    attempt("kdtree", lambda: type(mesh.kdtree).__name__)
    return "\n  - " + "\n  - ".join(out)


def probe_intersection_basis_types() -> str:
    """Which analytic curve types come back from analytic surface pairs?"""
    from OCC.Core.Geom import (
        Geom_ConicalSurface,
        Geom_CylindricalSurface,
        Geom_Plane,
        Geom_SphericalSurface,
        Geom_TrimmedCurve,
    )
    from OCC.Core.GeomAPI import GeomAPI_IntSS
    from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt

    z_axis = gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    x_axis = gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0))
    pairs = {
        "plane(z=3) x cylinder(z,R5)": (
            Geom_Plane(gp_Pln(gp_Pnt(0, 0, 3), gp_Dir(0, 0, 1))),
            Geom_CylindricalSurface(z_axis, 5.0),
        ),
        "oblique plane x cylinder": (
            Geom_Plane(gp_Pln(gp_Pnt(0, 0, 3), gp_Dir(0, 1, 1))),
            Geom_CylindricalSurface(z_axis, 5.0),
        ),
        "plane x sphere(R5)": (
            Geom_Plane(gp_Pln(gp_Pnt(0, 0, 3), gp_Dir(0, 0, 1))),
            Geom_SphericalSurface(z_axis, 5.0),
        ),
        "plane(z=3) x cone(z,30deg)": (
            Geom_Plane(gp_Pln(gp_Pnt(0, 0, 3), gp_Dir(0, 0, 1))),
            Geom_ConicalSurface(z_axis, math.radians(30.0), 2.0),
        ),
        "cylinder(z,R5) x cylinder(x,R3)": (
            Geom_CylindricalSurface(z_axis, 5.0),
            Geom_CylindricalSurface(x_axis, 3.0),
        ),
        "cylinder(z,R5) x cylinder(x,R5) equal radii": (
            Geom_CylindricalSurface(z_axis, 5.0),
            Geom_CylindricalSurface(x_axis, 5.0),
        ),
    }
    out = []
    for label, (s1, s2) in pairs.items():
        inter = GeomAPI_IntSS(s1, s2, 1e-7)
        kinds = []
        for i in range(inter.NbLines()):
            curve = inter.Line(i + 1)
            if curve.DynamicType().Name() == "Geom_TrimmedCurve":
                curve = Geom_TrimmedCurve.DownCast(curve).BasisCurve()
            kinds.append(curve.DynamicType().Name())
        out.append(f"{label}: {kinds}")
    return "\n  - " + "\n  - ".join(out)


def probe_quadquadgeo() -> str:
    from OCC.Core.gp import gp_Ax3, gp_Cylinder, gp_Dir, gp_Pln, gp_Pnt
    from OCC.Core.IntAna import IntAna_QuadQuadGeo

    cyl = gp_Cylinder(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5.0)
    out = []
    for label, normal in (
        ("perpendicular", (0, 0, 1)),
        ("oblique", (0, 1, 1)),
        ("parallel", (1, 0, 0)),
    ):
        plane = gp_Pln(gp_Pnt(0, 0, 3), gp_Dir(*normal))
        inter = IntAna_QuadQuadGeo(plane, cyl, 1e-9, 1e-9, 1e-9)
        out.append(
            f"{label}: done={inter.IsDone()}, type={inter.TypeInter()}, n={inter.NbSolutions()}"
        )
    return "closed-form plane/cylinder: " + "; ".join(out)


def probe_surf_to_ana() -> str:
    """GeomConvert_SurfToAnaSurf: recover an analytic surface from a B-spline surface."""
    from OCC.Core.Geom import Geom_CylindricalSurface, Geom_RectangularTrimmedSurface
    from OCC.Core.GeomConvert import GeomConvert_SurfToAnaSurf, geomconvert
    from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt

    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(1, 2, 3), gp_Dir(0, 0, 1)), 5.0)
    patch = Geom_RectangularTrimmedSurface(cyl, 0.0, 1.0, 0.0, 10.0)
    bspline = geomconvert.SurfaceToBSplineSurface(patch)
    converter = GeomConvert_SurfToAnaSurf(bspline)
    result = converter.ConvertToAnalytical(1e-6)
    kind = result.DynamicType().Name() if result is not None else None
    return f"B-spline patch of a cylinder (1 rad sector) -> {kind}, gap={converter.Gap():.1e}"


def probe_projection_speed() -> str:
    """Cost of point-to-surface distance through the Python wrapper."""
    import time

    from OCC.Core.Geom import Geom_CylindricalSurface, Geom_RectangularTrimmedSurface
    from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCC.Core.GeomConvert import geomconvert
    from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt
    from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface

    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5.0)
    patch = Geom_RectangularTrimmedSurface(cyl, 0.0, 1.5, 0.0, 10.0)
    bspline = geomconvert.SurfaceToBSplineSurface(patch)
    rng = np.random.default_rng(0)
    angles = rng.uniform(0.1, 1.4, 2000)
    heights = rng.uniform(0.5, 9.5, 2000)
    pts = np.column_stack([5.2 * np.cos(angles), 5.2 * np.sin(angles), heights])

    start = time.perf_counter()
    worst = 0.0
    for x, y, z in pts:
        proj = GeomAPI_ProjectPointOnSurf(gp_Pnt(float(x), float(y), float(z)), bspline)
        worst = max(worst, abs(proj.LowerDistance() - 0.2))
    t_proj = (time.perf_counter() - start) / len(pts)

    sas = ShapeAnalysis_Surface(bspline)
    start = time.perf_counter()
    for x, y, z in pts:
        p = gp_Pnt(float(x), float(y), float(z))
        uv = sas.ValueOfUV(p, 1e-6)
        sas.Value(uv).Distance(p)
    t_sas = (time.perf_counter() - start) / len(pts)

    start = time.perf_counter()
    np.abs(np.hypot(pts[:, 0], pts[:, 1]) - 5.0)
    t_np = (time.perf_counter() - start) / len(pts)
    return (
        f"per point on a B-spline surface: GeomAPI_ProjectPointOnSurf {t_proj * 1e6:.0f} us "
        f"(max error vs exact {worst:.1e}), ShapeAnalysis_Surface.ValueOfUV {t_sas * 1e6:.0f} us; "
        f"closed-form cylinder distance in NumPy {t_np * 1e9:.0f} ns"
    )


def probe_step_preserves_types() -> str:
    """Do analytic surface types survive a STEP round trip?"""
    import tempfile
    from pathlib import Path

    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCC.Core.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeSphere,
        BRepPrimAPI_MakeTorus,
    )
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCC.Core.IFSelect import IFSelect_RetDone
    from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    names = {0: "Plane", 1: "Cylinder", 2: "Cone", 3: "Sphere", 4: "Torus", 6: "BSpline"}

    def census(shape: object) -> dict[str, int]:
        counts: dict[str, int] = {}
        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More():
            kind = int(BRepAdaptor_Surface(topods.Face(explorer.Current())).GetType())
            label = names.get(kind, f"type{kind}")
            counts[label] = counts.get(label, 0) + 1
            explorer.Next()
        return dict(sorted(counts.items()))

    shape = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
    up = gp_Dir(0, 0, 1)
    shape = BRepAlgoAPI_Fuse(
        shape, BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(10, 15, 20), up), 6.0, 2.0, 8.0).Shape()
    ).Shape()
    shape = BRepAlgoAPI_Fuse(shape, BRepPrimAPI_MakeSphere(gp_Pnt(30, 15, 20), 6.0).Shape()).Shape()
    shape = BRepAlgoAPI_Fuse(
        shape, BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(20, 15, 0), up), 8.0, 2.0).Shape()
    ).Shape()
    before = census(shape)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "types.step"
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        if writer.Write(str(path)) != IFSelect_RetDone:
            return "STEP write failed"
        reader = STEPControl_Reader()
        reader.ReadFile(str(path))
        reader.TransferRoots()
        after = census(reader.OneShape())
    return f"before={before}; after STEP round trip={after}; preserved={before == after}"


def probe_faceted_then_unify() -> str:
    """Baseline route: one planar face per triangle, then merge same-plane faces."""
    import trimesh
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeShapeOnMesh, BRepBuilderAPI_Sewing
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.Poly import Poly_Triangle, Poly_Triangulation
    from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer

    mesh = trimesh.creation.box(extents=(10.0, 20.0, 30.0))
    tri = Poly_Triangulation(len(mesh.vertices), len(mesh.faces), False)
    for i, (x, y, z) in enumerate(mesh.vertices, start=1):
        tri.SetNode(i, gp_Pnt(float(x), float(y), float(z)))
    for i, (a, b, c) in enumerate(mesh.faces, start=1):
        tri.SetTriangle(i, Poly_Triangle(int(a) + 1, int(b) + 1, int(c) + 1))
    maker = BRepBuilderAPI_MakeShapeOnMesh(tri)
    maker.Build()
    sewing = BRepBuilderAPI_Sewing(1e-6)
    sewing.Add(maker.Shape())
    sewing.Perform()
    unify = ShapeUpgrade_UnifySameDomain(sewing.SewedShape(), True, True, False)
    unify.Build()

    def count(shape: object) -> int:
        n = 0
        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More():
            n += 1
            explorer.Next()
        return n

    return (
        f"box mesh with {len(mesh.faces)} triangles -> {count(maker.Shape())} faces -> "
        f"{count(unify.Shape())} faces after ShapeUpgrade_UnifySameDomain"
    )


def probe_scipy_spline_tools() -> str:
    from scipy.interpolate import BSpline, LSQBivariateSpline
    from scipy.optimize import least_squares

    knots = np.concatenate([[0.0] * 4, [0.25, 0.5, 0.75], [1.0] * 4])
    x = np.linspace(0.0, 1.0, 50)
    design = BSpline.design_matrix(x, knots, 3)
    rng = np.random.default_rng(0)
    u, v = rng.uniform(0, 1, 400), rng.uniform(0, 1, 400)
    z = np.sin(3 * u) * np.cos(2 * v)
    fit = LSQBivariateSpline(u, v, z, [0.33, 0.66], [0.33, 0.66], kx=3, ky=3)
    rms = float(np.sqrt(fit.get_residual() / len(z)))
    robust = least_squares(lambda p: p[0] * x + p[1] - (2 * x + 1), [0.0, 0.0], loss="huber")
    return (
        f"BSpline.design_matrix sparse shape={design.shape}, nnz={design.nnz}; "
        f"LSQBivariateSpline on 400 scattered points: coefficients={fit.get_coeffs().shape}, "
        f"RMS residual={rms:.1e}; least_squares(loss='huber') success={robust.success}"
    )


PROBES: list[tuple[str, Callable[[], str]]] = [
    ("GeomAPI_IntSS basis curve types for analytic pairs", probe_intersection_basis_types),
    ("IntAna_QuadQuadGeo (closed form)", probe_quadquadgeo),
    ("GeomConvert_SurfToAnaSurf", probe_surf_to_ana),
    ("Point-to-surface distance cost", probe_projection_speed),
    ("STEP round trip keeps analytic surface types", probe_step_preserves_types),
    ("Faceted conversion + UnifySameDomain on a box", probe_faceted_then_unify),
    ("SciPy spline and robust fitting tools", probe_scipy_spline_tools),
    ("GeomAPI_IntSS plane/cylinder curve types", probe_intersection_plane_cylinder),
    ("GeomAPI_IntSS tangent plane/cylinder (ill-conditioned case)", probe_intersection_tangent),
    ("GeomAPI_PointsToBSplineSurface on a point grid", probe_bspline_surface_fit),
    ("GeomPlate on scattered points + GeomPlate_MakeApprox", probe_plate_surface_scattered),
    ("ShapeAnalysis_CanonicalRecognition after NURBS conversion", probe_canonical_recognition),
    ("BRepBuilderAPI_Sewing -> MakeSolid -> BRepCheck", probe_sewing_to_solid),
    ("BRepBuilderAPI_MakeFace(surface, wire)", probe_trimmed_face_from_surface_and_wire),
    ("BRepAlgoAPI_Defeaturing removes a fillet", probe_defeaturing),
    ("BOPAlgo_MakerVolume from loose faces", probe_maker_volume),
    ("BRepBuilderAPI_MakeShapeOnMesh (faceted conversion)", probe_shape_on_mesh),
    ("trimesh functions with the installed optional dependencies", probe_trimesh_functions),
]


def main() -> int:
    import OCC
    import scipy
    import trimesh

    print("# Stack capability probe\n")
    print(
        f"Python {sys.version.split()[0]}, pythonocc-core {OCC.VERSION}, NumPy {np.__version__}, "
        f"SciPy {scipy.__version__}, trimesh {trimesh.__version__}\n"
    )

    print("## Part 1a: OpenCascade names")
    lines, ok, missing = check_names(OCC_NAMES)
    print("\n".join(lines))
    print(f"\nOpenCascade names available: {ok}; missing: {missing}\n")

    print("## Part 1b: trimesh and SciPy names")
    lines, ok2, missing2 = check_names(OTHER_NAMES)
    print("\n".join(lines))
    print(f"\ntrimesh/SciPy names available: {ok2}; missing: {missing2}\n")

    print("## Part 1c: optional modules present in the environment\n")
    for name in OPTIONAL_MODULES:
        try:
            importlib.import_module(name)
            print(f"- `{name}`: installed")
        except Exception as exc:  # noqa: BLE001
            print(f"- `{name}`: not available ({type(exc).__name__})")

    print("\n## Part 2: behaviour probes\n")
    failures = 0
    for label, probe in PROBES:
        try:
            print(f"- **{label}**: {probe()}")
        except Exception:  # noqa: BLE001 - a failed probe is a finding, not a crash
            failures += 1
            last = traceback.format_exc().strip().splitlines()[-1]
            print(f"- **{label}**: PROBE FAILED ({last})")
    print(f"\nProbes failed: {failures} of {len(PROBES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# 13 — Technology compatibility

This document checks each reconstruction stage against the installed ReShape stack.
Every capability claim is backed by one of three kinds of evidence:

- **[probe]**: verified by running `support/probe_stack_capabilities.py` in the
  project environment on 2026-12-14. The output is in
  [`support/stack_capability_report.md`](support/stack_capability_report.md).
- **[doc]**: stated in official documentation that a literature note cites (see
  [16_bibliography.md](16_bibliography.md)).
- **[lit]**: reported in a reviewed paper (see [papers/](papers/)).

Statements without one of these tags are engineering judgement and say so.

## 1. Installed stack

| Component | Version | Role in reconstruction |
|---|---|---|
| Python | 3.14.11 | runtime |
| pythonocc-core / OpenCascade | 8.0.1.2 / 8.0.1 (`novtk` build) | geometry kernel: analytic and B-spline geometry, intersection, B-Rep construction, healing, Booleans, validation, STEP, native viewer |
| NumPy | 2.5.5 (MKL BLAS) | vectorised residuals, linear algebra |
| SciPy | 1.18.1 | nonlinear least squares, sparse solvers, graphs, k-d tree, splines, statistics |
| trimesh | 5.2.5 | STL I/O, vertex merging, adjacency, components, sampling |
| PySide6 / Qt | 6.12.1 | GUI host for the native OpenCascade viewer (later phases) |

Optional Python modules that the probe found **absent** [probe]: `rtree`,
`networkx`, `shapely`, `embreex`, `pyembree`, `manifold3d`, `mapbox_earcut`,
`open3d`, `pymeshlab`, `igl`, `sklearn`, `torch`, `vtk`, `OCP`, `cadquery`,
`numba`, `PIL`, `lxml`, `sympy`.

## 2. Name availability

All 177 OpenCascade names and all 81 trimesh/SciPy names probed are importable in
the installed versions [probe]. The table below lists the names the methodology
relies on, grouped by purpose. "Static" classes (for example `BRepGProp`,
`BRepTools`, `TopExp`) are used through the lowercase singletons that pythonocc
8.0 exposes (`brepgprop`, `breptools`, `topexp`), as confirmed in Phase 0.

| Purpose | Verified OpenCascade names |
|---|---|
| Analytic surfaces | `Geom_Plane`, `Geom_CylindricalSurface`, `Geom_ConicalSurface`, `Geom_SphericalSurface`, `Geom_ToroidalSurface`, `Geom_SurfaceOfRevolution`, `Geom_SurfaceOfLinearExtrusion`, `Geom_OffsetSurface`, `gp_Ax3` |
| Freeform geometry | `Geom_BSplineSurface`, `Geom_BSplineCurve`, `Geom2d_BSplineCurve` |
| Fitting and approximation | `GeomAPI_PointsToBSpline`, `GeomAPI_PointsToBSplineSurface`, `GeomAPI_Interpolate`, `Geom2dAPI_PointsToBSpline`, `GeomPlate_BuildPlateSurface` + `GeomPlate_PointConstraint` / `GeomPlate_CurveConstraint` + `GeomPlate_MakeApprox`, `AppDef_Variational`, `AppDef_BSplineCompute`, `BRepOffsetAPI_MakeFilling`, `BRepFill_Filling`, `GeomFill_ConstrainedFilling`, `GeomFill_Gordon` (surface through a curve network), `GeomFill_NSections`, `GProp_PEquation` |
| Analytic recognition | `ShapeAnalysis_CanonicalRecognition`, `GeomConvert_SurfToAnaSurf`, `GeomConvert_CurveToAnaCurve`, `GeomLib_IsPlanarSurface` |
| Projection and distance | `GeomAPI_ProjectPointOnSurf`, `ShapeAnalysis_Surface`, `Extrema_ExtPS`, `BRepExtrema_DistShapeShape` |
| Intersection | `GeomAPI_IntSS`, `GeomInt_IntSS`, `IntAna_QuadQuadGeo`, `IntAna_Int3Pln`, `GeomAPI_IntCS`, `IntTools_FaceFace`, `BRepAlgoAPI_Section`, `Geom2dAPI_InterCurveCurve` |
| B-Rep construction | `BRepBuilderAPI_MakeVertex` / `MakeEdge` / `MakeWire` / `MakeFace` / `MakeShell` / `MakeSolid`, `BRepBuilderAPI_Sewing`, `BRep_Builder`, `BRepLib_FindSurface`, `ShapeConstruct_ProjectCurveOnSurface`, `BRepOffsetAPI_NormalProjection` |
| Features | `BRepPrimAPI_MakePrism`, `BRepPrimAPI_MakeRevol`, `BRepOffsetAPI_MakePipe`, `BRepOffsetAPI_ThruSections`, `BRepFilletAPI_MakeFillet`, `BRepFilletAPI_MakeChamfer`, `BRepFeat_MakePrism`, `BRepFeat_MakeCylindricalHole` |
| Booleans and cell complexes | `BRepAlgoAPI_Fuse` / `Cut` / `Common` / `Splitter`, `BOPAlgo_Builder`, `BOPAlgo_CellsBuilder`, `BOPAlgo_MakerVolume`, `BOPAlgo_BuilderSolid` |
| Defeaturing | `BRepAlgoAPI_Defeaturing`, `BOPAlgo_RemoveFeatures` |
| Healing | `ShapeFix_Shape` / `Face` / `Wire` / `Shell` / `Solid` / `ShapeTolerance` / `Wireframe` / `FixSmallFace`, `ShapeUpgrade_UnifySameDomain`, `ShapeUpgrade_ShapeDivideContinuity` |
| Validation | `BRepCheck_Analyzer`, `BRepAlgoAPI_Check`, `BOPAlgo_ArgumentAnalyzer`, `BOPAlgo_CheckerSI`, `BRepExtrema_SelfIntersection`, `BRepLib_ValidateEdge`, `brepgprop` |
| Mesh data in OpenCascade | `Poly_Triangulation`, `Poly_MergeNodesTool`, `RWStl`, `StlAPI_Reader`, `BRepBuilderAPI_MakeShapeOnMesh` |
| Exchange | `STEPControl_Writer` / `Reader`, `STEPCAFControl_Writer`, `XCAFDoc_DocumentTool`, `IGESControl_Writer` |
| Visualisation | `V3d_View`, `AIS_InteractiveContext`, `AIS_Shape`, `AIS_ColoredShape`, `AIS_Triangulation`, `AIS_PointCloud`, `AIS_ViewCube`, `OCC.Display.OCCViewer.Viewer3d` / `OffscreenRenderer` |

## 3. Behaviour verified on generated geometry

Each row is one probe in `support/probe_stack_capabilities.py` [probe].

| Probe | Result | Consequence for ReShape |
|---|---|---|
| `GeomAPI_IntSS`, plane × cylinder | perpendicular: `Geom_Circle`; oblique: `Geom_Ellipse`; parallel: two `Geom_Line` | Sharp edges between planes and quadrics come out as exact conics, not approximations. |
| `GeomAPI_IntSS`, plane × sphere, plane × cone (perpendicular) | `Geom_Circle` | Same. |
| `GeomAPI_IntSS`, cylinder × cylinder, radii 5 and 3, orthogonal axes | three `Geom_BSplineCurve` pieces | Quartic intersection curves are returned as B-spline approximations. |
| `GeomAPI_IntSS`, cylinder × cylinder, equal radii | seven `Geom_Ellipse` pieces | The degenerate (Steinmetz) case splits into exact ellipse pieces; edges must be assembled from several pieces. |
| `IntAna_QuadQuadGeo`, plane × cylinder | result types consistent with circle, ellipse, two lines | A closed-form route exists for plane × quadric pairs. |
| `GeomAPI_IntSS`, plane tangent to cylinder, offset 0 / −1e-6 / +1e-6 | 1 / 2 / 0 curves | **Smooth (tangent) edges cannot be computed by surface intersection.** A micrometre change in a fitted parameter changes the topology of the result. This confirms the rule of Benkő et al. [lit: P03, Sec. 5] that tangent edges must come from constrained fitting or sweep profiles. |
| `GeomAPI_PointsToBSplineSurface` on a 25 × 25 grid, `DegMin=3`, `DegMax=8`, tol 1e-4 | degree (8, 7), 10 × 8 poles, off-grid error 8.4e-5 | Requires a **regular grid** of points (`TColgp_Array2OfPnt`), so it cannot fit a scattered mesh region directly. It **raises the degree** to meet the tolerance; CAD-friendly output needs `DegMax = 3` and more knots instead. |
| `GeomPlate_BuildPlateSurface` with 60 scattered point constraints + `GeomPlate_MakeApprox` | accepted; approximated surface degree (7, 8), 8 × 9 poles | Accepts unorganised points and boundary-curve constraints, so it is a candidate for N-sided and fill patches. The approximation degree must be controlled for CAD export. |
| `ShapeAnalysis_CanonicalRecognition` on a cylinder face converted to NURBS | recognised as cylinder, R = 5.000000, gap 3.6e-15 | OpenCascade can test whether a freeform face is analytic within a tolerance. Useful to downgrade fitted B-splines to analytic faces and as a cross-check of the custom recogniser. |
| `GeomConvert_SurfToAnaSurf` on a B-spline cylinder sector | `Geom_CylindricalSurface`, gap 3.2e-15 | Same, at the `Geom` level. |
| Sewing three cylinder faces → `MakeSolid` → `BRepCheck_Analyzer` | 0 free edges, valid, volume error 1.4e-16 | The basic assembly route (faces → shell → solid) works. The volume sign shows orientation and must be checked. |
| `BRepBuilderAPI_MakeFace(surface, wire)` with a circle on a plane | valid face, area error 4.2e-16 | Trimmed analytic faces can be built from a surface and a 3D wire on it. |
| `BRepAlgoAPI_Defeaturing` on a filleted box edge | fillet face removed, valid, volume 1000.000000 (sharp box) | Fillets can be suppressed to recover the sharp "pre-blend" body, a design-intent operation. |
| `BOPAlgo_MakerVolume` from the 6 loose faces of a box | 1 valid solid, volume 6000 | Solids can be built from faces that are not sewn, as a cell-complex alternative to sewing. |
| `BRepBuilderAPI_MakeShapeOnMesh` on a cylinder triangulation | 126 triangles → 126 planar faces | This is the "one CAD face per triangle" conversion ReShape must avoid; keep it only as a fallback or baseline. |
| `MakeShapeOnMesh` + `Sewing` + `ShapeUpgrade_UnifySameDomain` on a 12-triangle box | 12 → 6 faces | Merging same-domain faces repairs coplanar facets only. Curved regions stay faceted. |
| STEP write/read of a solid with plane, cone, sphere and torus faces | face types identical before and after | Analytic surface types survive STEP export, which design-intent output needs. |
| Point-to-surface distance | `GeomAPI_ProjectPointOnSurf` ≈ 180–215 µs per point; `ShapeAnalysis_Surface.ValueOfUV` ≈ 90–120 µs; closed-form NumPy cylinder distance ≈ 22–29 ns | Per-point OpenCascade calls through the Python wrapper are about 10^4 times slower than vectorised NumPy. Residuals inside fitting loops must be closed-form NumPy (analytic surfaces) or vectorised B-spline evaluation; OpenCascade projection is for final validation on samples. Timings are machine dependent. |
| SciPy splines and robust fitting | `BSpline.design_matrix` (sparse), `LSQBivariateSpline` on scattered data, `least_squares(loss="huber")` | Least-squares B-spline fitting of scattered data and robust nonlinear least squares can be written with SciPy. |

### trimesh with the installed optional dependencies

| Function | Status [probe] |
|---|---|
| `facets`, `face_adjacency`, `face_adjacency_angles`, `split`, `vertex_defects`, `sample_surface`, `nsphere.fit_nsphere`, `points.plane_fit`, `smoothing.filter_taubin`, `repair.fill_holes`, `kdtree` (SciPy `cKDTree`) | work |
| `proximity.closest_point`, `nearest.signed_distance`, `contains`, `registration.icp`, `curvature.discrete_mean_curvature_measure` | **fail**: need the optional `rtree` package |
| `simplify_quadric_decimation` | **fails**: needs the optional `fast_simplification` package |

Point-to-mesh distance is needed for validation metrics and for mesh-to-CAD
correspondence (deformed geometry, scenario 2), so the missing `rtree` matters. Two
options, to be decided in the architecture phase:

1. Implement closest-point queries with SciPy `cKDTree` candidate search plus an
   exact vectorised point–triangle distance in NumPy (no new dependency).
2. Add `rtree` as a dependency. Its benefit, license and integration cost are
   discussed in Section 6.

Decimation is not needed: simplification before reconstruction destroys the
information the fit needs (see [03_mesh_preprocessing.md](03_mesh_preprocessing.md)).

## 4. Stage-by-stage capability map

Legend: **OCC** = provided by OpenCascade; **TM** = provided by trimesh; **NS** =
implementable with NumPy/SciPy; **C** = custom algorithm (no library provides it);
**D** = would benefit from an additional dependency.

| Stage | Capability | Provider | Evidence and notes |
|---|---|---|---|
| Input | STL parsing, vertex welding | TM (OCC `RWStl` as alternative) | Phase 0 tests read binary STL with trimesh. |
| Preprocessing | adjacency, components, boundary loops, dihedral angles | TM + NS | [probe] `face_adjacency_angles`, `split`. |
| Preprocessing | degenerate / sliver triangle detection, non-manifold edges | NS | Simple array tests; no library call needed. |
| Preprocessing | normal orientation, winding | TM | `fix_normals`, `fix_winding` importable [probe]. |
| Preprocessing | curvature estimation robust on CAD tessellations | C (NS) | trimesh's curvature measures need `rtree`, and ball-based measures are unsuitable for sliver triangles anyway (see 03). |
| Segmentation | region growing, graph clustering, dual-graph merging | NS + C | `scipy.sparse.csgraph` for components and shortest paths. |
| Segmentation | RANSAC primitive detection | C (NS) | Efficient RANSAC [lit: P05] is not in the stack; CGAL has it but is not a Python dependency (see §6 and [15](15_additional_papers_required.md)). |
| Recognition and fitting | plane / sphere / cylinder / cone / torus fitting with faithful distances | C (NS) | `scipy.optimize.least_squares` (`lm`, `trf`, robust losses); formulas verified by `support/check_fitting_formulas.py`. |
| Recognition | cross-check of a fitted freeform face against analytic types | OCC | `ShapeAnalysis_CanonicalRecognition`, `GeomConvert_SurfToAnaSurf` [probe]. |
| Constraints | constrained multi-surface fitting with priorities | C (NS) | Benkő et al. 2002 elimination scheme [lit: P09]; SciPy has no prioritised constraint solver. SLSQP or a custom KKT solve is possible. |
| Freeform | least-squares B-spline surface on scattered data | NS (+ OCC for the result object) | `BSpline.design_matrix`, sparse LSQ, then `Geom_BSplineSurface` from poles and knots. |
| Freeform | grid-based B-spline approximation | OCC | `GeomAPI_PointsToBSplineSurface` [probe], gridded input only. |
| Freeform | N-sided fill with boundary constraints | OCC | `GeomPlate`, `BRepOffsetAPI_MakeFilling` [probe: GeomPlate]. |
| Freeform | parameterisation of a mesh region (harmonic / mean-value) | NS + C | Sparse Laplacian solve [lit: P10]. |
| Topology | region adjacency graph, boundary polylines, corner detection | C (NS) | From segmentation labels on the mesh [lit: P01, P03]. |
| Topology | sharp edges by surface–surface intersection | OCC | `GeomAPI_IntSS`, `IntAna_QuadQuadGeo` [probe]. |
| Topology | smooth edges, freeform boundary curves | C (NS) + OCC | Boundary polyline fit with `GeomAPI_PointsToBSpline` or constrained fit; projection with `ShapeConstruct_ProjectCurveOnSurface`. |
| Topology | trimmed faces, sewing, solid, orientation | OCC | [probe] MakeFace, Sewing, MakeSolid, MakerVolume. |
| Healing and validation | tolerance repair, small-face removal, validity, self-intersection | OCC | `ShapeFix_*`, `BRepCheck_Analyzer`, `BOPAlgo_CheckerSI` [probe: names]. |
| Features | extrude, revolve, sweep, loft, fillet, chamfer, holes | OCC | Feature builders importable [probe]; fillet suppression verified [probe: Defeaturing]. |
| Features | feature recognition and history inference | C | No library provides it. |
| Deformed geometry | rigid registration (ICP) | TM with `rtree`, or C (NS) | trimesh ICP fails without `rtree` [probe]. |
| Deformed geometry | non-rigid registration | TM with `rtree` (`nricp_amberg`, `nricp_sumner` importable), or C | Behaviour not yet probed. |
| Deformed geometry | displacement interpolation (RBF, shape functions) | NS | `scipy.interpolate.RBFInterpolator` importable [probe]. |
| Validation metrics | point-to-surface, Hausdorff, Chamfer, normals, volume, area | NS + OCC (+ `rtree` optional) | `brepgprop` for B-Rep volume and area; mesh metrics in NumPy. |
| Exchange | STEP AP214/AP242 with analytic types | OCC | [probe] STEP round trip. |
| Visualisation | B-Rep, mesh, point cloud, coloured segmentation | OCC + PySide6 | Verified in Phase 0 (native viewer in a PySide6 widget); `AIS_Triangulation`, `AIS_PointCloud`, `AIS_ColoredShape` importable [probe]. |

## 5. Consequences for the methodology

1. **Reuse the kernel for everything topological and geometric that is exact.**
   Intersection of analytic surfaces, face construction, sewing, solid assembly,
   healing, Booleans, fillets, defeaturing, validation and STEP export are all
   present and behave as expected on clean input. ReShape should not re-implement
   any of them.
2. **Write the numerical core in NumPy/SciPy.** Fitting, recognition, segmentation
   and constraint solving need millions of residual evaluations. Per-call
   OpenCascade evaluation through the wrapper costs roughly 0.1–0.2 ms per point
   [probe], so it is unsuitable inside optimisation loops.
3. **Never compute tangent edges by intersection.** [probe] reproduces the failure
   mode that Benkő et al. describe [lit: P03].
4. **Control B-spline degree explicitly.** OpenCascade's approximation tools raise
   the degree to meet a tolerance [probe], which gives degree 7–8 surfaces that CAD
   users and downstream systems handle badly.
5. **Faceted conversion is a baseline, not a method.**
   `BRepBuilderAPI_MakeShapeOnMesh` with `UnifySameDomain` is the reference point
   that every real reconstruction must beat on face count and editability.

## 6. Additional dependency candidates

No dependency is installed in Phase 1. Candidates are listed for a later decision;
licences and maintenance status come from the literature note on open-source
software where it was verified, otherwise they are marked "to verify".

### 6.1 Assessment

Licences were read from LICENSE/COPYING files or official licence pages, maintenance
from the latest push or release, and Python 3.14 support from published wheel tags; nothing
was installed [L8 §4, as of 2026-12-14].

| Software | Licence (verified) | Python 3.14 | Verdict | Reason |
|---|---|---|---|---|
| **rtree** 1.4.1 + libspatialindex 2.1.0 | MIT (both, conda-forge metadata) | conda-forge: `rtree` noarch, `libspatialindex` win-64; dry-run solve adds only these two packages (348 KB) and changes nothing else | **recommended for Phase 2, not installed** | unlocks trimesh proximity, signed distance, ray queries, `contains`, ICP / non-rigid ICP and the mean-curvature measure (§6.3) |
| **planegcs** (derived from FreeCAD PlaneGCS) | LGPL-2.1-or-later | cp312–cp314 wheels including win_amd64 | **candidate dependency** for 2D sketch constraint solving (later phases) | the only solver found with Windows 3.14 wheels and a permissive-enough licence; young project |
| **pycatia** | MIT | pure Python (COM) | **candidate** for the CATIA V5 adapter | wraps CATIA Automation; needs a CATIA licence on Windows |
| libigl | core MPL-2.0; some modules GPL/LGPL/AGPL | cp312-abi3 wheels (untested on 3.14) | optional, not needed now | curvature, geodesics, harmonic maps; all implementable with SciPy |
| geomdl (NURBS-Python) | MIT | pure Python | prototyping only | OpenCascade preferred for geometry objects |
| G+Smo / pygismo | MPL-2.0 | not checked | future (THB-spline fitting) [L3] | see [06 §9.3](06_freeform_reconstruction.md) |
| CGAL | GPL-3+ (the relevant packages) or commercial | `cgal` wheels only up to cp312 | reference to study | algorithms re-implementable from the manuals |
| PCL | BSD-3 | no usable binding | reference | |
| Open3D | MIT | cp314 wheels exist | excluded by project decision | possible offline comparison tool |
| PyMeshLab / MeshLab | GPL-3.0 | cp314 wheels | not a dependency; external tool at most | |
| Gmsh | GPL-2+ with linking exceptions | wheels | reference | its own tutorial calls the STL reparametrisation pipeline less suited to CAD triangulations with elongated triangles [L8 §2.2] |
| slvs (SolveSpace binding) | packaging says MIT, but SolveSpace is GPL-3 | cp314 wheels | **avoid until clarified**; treat as GPL-3 | licence contradiction |
| python-solvespace | GPL-3.0, archived | no | unsuitable | |
| Point2CAD code | **contradictory**: LICENSE Apache-2.0, README CC-BY-NC 4.0 | no (PyTorch, PyMesh, GPU) | reference only | ML stack, licence ambiguity |
| ParSeNet code | no licence file (all rights reserved) | no | unsuitable | |
| Schnabel et al. PrimitiveShapes | "research purposes only" | no | reference only | algorithm reproducible from the paper |
| GlobFit code | unknown | no (MATLAB) | reference only | |
| ComplexGen | MIT | no (ML) | reference | |
| PolyFit, QuadWild | GPL-3.0 | no | reference | |
| QuadriFlow, Instant Meshes | BSD-style | no | reference (unmaintained) | |
| SINTEF GoTools, LR-splines | AGPL-3.0, GPL-2 | no | reference | |
| ML frameworks (PyTorch) | — | — | not justified by current evidence | [10](10_algorithm_comparison.md) |

No open-source tool performs deterministic analytic-plus-freeform B-Rep reconstruction from
CAD tessellations; the open mesh-to-B-Rep conversions found are faceted (FreeCAD "Shape from
mesh", OpenCascade `MakeShapeOnMesh`), meshing-oriented (Gmsh) or learned (Point2CAD,
ComplexGen) [L8 §4].

### 6.2 Recommendation

- **rtree**: add at the start of Phase 2 (benchmarks need point-to-mesh distances and
  registration); assessment in §6.3. Not installed in Phase 1B.
- **planegcs**: evaluate when sketch constraints are implemented (feature phase).
- **pycatia**: evaluate for the CATIA adapter; NX Open is provided by the NX installation.
- Everything else: study as reference, do not depend on.

### 6.3 `rtree` assessment (Phase 1B)

**What it enables in trimesh 5.2.5** (source read in the project environment): the
triangle R-tree `Trimesh.triangles_tree` and `util.bounds_tree` back
`proximity.nearby_faces`, `closest_point`, `signed_distance`, `ProximityQuery`,
`thickness`, the pure-Python ray intersector (`ray.intersects_*`, hence `contains` and
`sample.volume_mesh`), `registration.icp` and `nricp_*` (through `closest_point`),
voxelisation of surfaces, and `curvature.discrete_mean_curvature_measure` (through
`face_adjacency_tree`; the code uses the batch query `intersection_v`, which its comment
says works from rtree 1.4.1). `discrete_gaussian_curvature_measure` uses SciPy's
`cKDTree` and works without `rtree`.

**Compatibility.** `conda install --dry-run` against `.venv` with conda-forge only: adds
`rtree` 1.4.1 (noarch, Python >= 3.9) and `libspatialindex` 2.1.0 (win-64, MSVC runtime
already present); no other package is added, upgraded or downgraded. Licences: MIT for
both (conda-forge metadata).

**Where ReShape needs it.** Not in the reconstruction core: fitting evaluates distances
to its own analytic or B-spline surfaces (NumPy, 02), and segmentation works on mesh
adjacency. It is needed for **validation and benchmarks** (mesh-to-CAD and CAD-to-mesh
distances, Hausdorff, two-sided deviation reports), for **S2 registration** (ICP,
non-rigid ICP), and for face-label transfer.

**Alternatives.**

| Alternative | Works for | Weakness |
|---|---|---|
| SciPy `cKDTree` on triangle centroids + exact point–triangle distance (`trimesh.triangles.closest_point` is vectorised and needs no `rtree`) | closest point, ICP | the candidate radius must include the largest triangle circumradius; CAD tessellations have needle triangles (longest-edge-to-height ratio up to 584, 02 §9.4), so candidate sets grow large; correctness needs care |
| SciPy `cKDTree` on densely sampled surface points | approximate distances | error bounded by sampling density only |
| OpenCascade `BRepExtrema_DistShapeShape`, `GeomAPI_ProjectPointOnSurf` | distances to B-Rep faces | about 180–215 µs per point through the Python binding (probe); per-triangle faces are impractical for meshes |

**Performance.** Not measured (it would require installing `rtree`). An AABB R-tree is the
appropriate index for needle triangles because each triangle enters once with its own box;
a centroid KD-tree needs a global search radius. A timing comparison is a Phase 2 item.

**Status (Phase 2).** Installed (`rtree` 1.4.1, `libspatialindex` 2.1.0); `environment.yml`
and the lock updated. E9 measured both backends ([20 §9](20_phase2_experiments.md)).

**Recommendation (Phase 1B).** Add `rtree` at the start of Phase 2, before benchmark metrics and S2
registration are implemented. It is small, MIT-licensed, conda-forge-native and changes no
other package. It is not needed to start implementing the reconstruction stages
themselves.

## 7. OpenCascade robustness notes

From official documentation [via L4, L8]:

- Sewing does not change geometry and does not fill gaps; use the smallest working tolerance,
  no larger than the smallest intended free boundary; non-manifold sewing with a large
  tolerance sews all nearby geometry.
- Boolean arguments must be valid, not self-interfering and at least C1; `BRepCheck` validity
  is "necessary but insufficient"; post-processing enlarges tolerances.
- `BRepBuilderAPI_MakeFace(surface, wire)` on non-planar surfaces needs pcurves on every
  edge, "otherwise the wrong shape will be created".
- `BRepOffsetAPI_MakeFilling` silently ignores incompatible constraints;
  `GeomPlate_MakeApprox` meets its targets only "if possible".
- The documentation read was for 8.0.2; the installed version is 8.0.1. Release notes: 8.0.1
  guarded missing-pcurve paths in `ShapeUpgrade_UnifySameDomain`; 8.0.2 corrected Boolean
  result handling and tolerance-growth limits [via L8]. **Whether to move to 8.0.2 should be
  decided when pythonocc-core builds against it on conda-forge** (Phase 0 found
  pythonocc-core 8.0.1.2 pinned to OCCT 8.0.1).

Anecdotal (user-filed GitHub issues, open unless stated) [via L8]: a cut of two tangent
radius-3 cylinders returns the first operand unchanged in 8.0.1; `UnifySameDomain` turning a
valid cut into an invalid shape; `UnifySameDomain` with `SafeInputMode` modifying its input.
**Near-tangent configurations, exactly what fillet-to-plane transitions produce, are the
weakest area**, consistent with the tangent-intersection probe of Section 3. ReShape should
construct blends directly rather than through near-tangent Booleans, and run validity checks
after every kernel operation.

## 8. Phase 3 kernel findings (2026-12-15)

Phase 3 feasibility probes ([../architecture/10_execution_performance_memory.md](../architecture/10_execution_performance_memory.md) §1,
[../architecture/06_brep_reconstruction_strategy.md](../architecture/06_brep_reconstruction_strategy.md) §3) found the following.

- **No progress or cancellation from Python.** `Message_ProgressIndicator` cannot be
  subclassed ("No constructor defined"), `Message_ProgressScope` is not wrapped, and
  `Start(None)` segfaults. Cancellation of long kernel calls needs a worker process.
- **Long OCC calls hold the GIL.** BRepMesh, Booleans, BRepCheck and STEP reading all do,
  including BRepMesh in parallel mode, so threads give no speedup. BRepMesh `InParallel`
  (up to 4.4×) and Boolean `SetRunParallel` (2.0×) parallelise inside the call.
- **Exceptions.** `Standard_Failure` arrives as `RuntimeError`/`TypeError` with the text
  `OpenCASCADE Error [Name]`. pythonocc's `ClassNotWrappedError` derives from `BaseException`.
  Some failures are silent: a missing STEP file only returns a status, and `MakeBox(-1, …)`
  builds a solid.
- **Topology-preserving updates through `BRep_Builder` work.** They need care in two places:
  - `BRep_Tool.CurveOnSurface` follows the face orientation, so seam pcurves on `REVERSED`
    faces come out swapped;
  - `BOPAlgo_CheckerSI.HasErrors()` missed self-interferences that `BOPAlgo_ArgumentAnalyzer`
    reports.
- **Shape transfer.** BinTools binary is 2.3–3× smaller than BREP text, and reading it is
  70–90× faster than re-reading STEP.


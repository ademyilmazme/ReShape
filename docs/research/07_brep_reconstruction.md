# 07 — B-Rep topology reconstruction

Scope: turning a segmented mesh with one fitted surface per region into a valid B-Rep:
edges, vertices, trimmed faces with loops and pcurves, a sewn shell and a closed solid,
with **one CAD face per region, never one per triangle**.

Sources: [L4](literature_notes/L4_brep_topology.md); local papers P01, P03, P10, P11;
ReShape capability probe.

## 1. Four ways to obtain topology

| Route | How | Strengths | Failure modes | Sources |
|---|---|---|---|---|
| 1. region adjacency graph (RAG) of the segmentation | mesh edges shared by two regions form polylines (model edges); mesh vertices shared by three or more regions at polyline ends are model vertices; connected triangle sets are faces | one face per region by construction; topology is read, not computed | vertices with four or more edges (noise creates short spurious edges), slivers, regions touching at a point | [Benko2001, P03]; [Beniere2013, P01]; [HuangMenq2002]; [Varady2008] |
| 2. intersections of extended fitted surfaces | intersect surfaces; faces emerge from the curve arrangement | exact edge geometry | all-pairs intersection creates spurious branches; **always used in hybrid form**: the RAG decides which pairs to intersect, and the mesh selects the branch | [Beniere2013, P01]; [Liu2024SF]; [Liu2024, P11] |
| 3. arrangement or cell complex with inside/outside labelling (including CSG) | split space by all surfaces, label cells | validity by construction (PolyFit: each candidate edge has 0 or 2 selected faces → watertight 2-manifold) | needs every bounding surface, including fillets; tangent contacts are degenerate inputs; planar-only in PolyFit and Kinetic Shape Reconstruction; general curved separation "poorly understood" | [NanWonka2017; Bauchet2020; ShapiroVossler1993, via L4] |
| 4. learned chain complex | network predicts corners, curves, patches and their adjacency; ILP enforces consistency | consistent complexes from point clouds | trained on ABC point clouds; no paper reports the share of outputs that are valid closed solids in a CAD kernel | [Guo2022 (ComplexGen); Liu2024SF (Split-and-Fit), via L4] |

Várady's functional decomposition is the most mature version of route 1: a Morse-complex
segmentation, separator strips, a smooth feature skeleton through them, sharp contours
computed by intersection and smooth contours replaced by connecting features; he stresses
that it always processes a topologically valid structure of regions [Varady2008, via L4].

**Learned validity identities without learning.** ComplexGen's constraints (every curve
bounds two patches; an open curve has two corners, a closed one none; patch boundaries
close up) remove all topological inconsistency in its experiments (from 4.51/4.66/2.47
to 0/0/0 errors) [Guo2022, via L4]. They can be checked on ReShape's RAG directly, and
violations repaired by a small integer program (`scipy.optimize.milp`) that chooses the
most likely label changes [L4 §4.1, own adaptation].

Cross-paper comparisons of the learned methods are unreliable: one paper reports
ComplexGen's face–edge / edge–vertex F1 as 0.599/0.572, another as 0.186/0.298, under
different protocols [L4 §6, item 1].

## 2. Edge geometry

### 2.1 Sharp edges: exact intersection, branch chosen by the mesh

- Plane–quadric intersections are conics; quadric–quadric intersections are in general
  quartic space curves. OpenCascade's `IntAna_QuadQuadGeo` returns closed forms for natural
  quadrics (points, lines, circles, ellipses, parabolas, hyperbolas) with explicit
  tolerances, and reports `NoGeometricSolution` when a general quartic algorithm is needed
  [OCCT reference, via L4]. `GeomAPI_IntSS` returns exact circles, ellipses and lines for
  plane–quadric pairs and B-spline approximations for unequal cylinder pairs [probe].
- **Branch selection.** Every reconstruction system read uses mesh evidence: points common
  to both regions [Beniere2013], the curve closest to the shared points [Liu2024SF], or a
  bounding box from the boundary polyline [Benko2001]. For CAD and FE meshes the boundary
  polyline is an exact sample of the true edge up to the chord error, so selection by
  Hausdorff distance to the polyline is well founded [L4 §2.2].
- Exactly trimmed geometry cannot be closed in general: the intersection of two bicubic
  patches has algebraic degree 324, and CAD systems store the 3D curve and the two
  parameter-space trims as separate approximations, so gaps and overlaps may occur
  [Marussig2018, via L4].

### 2.2 Smooth (tangent) edges: never by intersection

A fitted fillet is never exactly tangent to its neighbours, so surface intersection is
ill-posed at tangent transitions. The ReShape probe reproduces this in OpenCascade: a plane
tangent to a cylinder gives 1 intersection curve, 2 when moved $10^{-6}$ into the cylinder,
and 0 when moved $10^{-6}$ away. Conventional marching also fails there: at a tangential
intersection the transversal direction vanishes and the contact is classified by the
discriminant of a quadratic in the normal curvatures [Patrikalakis2004, via L4]. Benkő et
al. state that intersection "is likely to fail" at smooth edges and derive them otherwise
[Benko2001, P03]. Alternatives:

| Method | When | Source |
|---|---|---|
| by-product of constrained fitting (auxiliary vertices, edge planes, points with orientation) | smooth edges in multiple smooth regions | [Benko2002, P09; Benko2001] |
| profile vertices of a swept surface | smooth edges of extrusions and revolutions | [Benko2001] |
| rolling-ball construction: the contact curves follow from the spine (intersection of offset surfaces) | recognised constant-radius fillets | [Kos2000, via Benko2001 and L4] |
| connecting surface fitted with prescribed tangency; its boundaries become the primaries' trims | blends in a feature skeleton | [Varady2008, via L4] |
| B-spline fitted to the boundary polyline and projected on both surfaces, edge tolerance set to the measured deviation | everything else | [Park2019, via L4; Benko2001 for silhouette edges] |

## 3. Vertices, loops, pcurves, seams

- **Vertices.** Three surfaces: Newton from the mesh vertex (closed form for three planes,
  `IntAna_Int3Pln`). At a smooth edge: intersect the smooth edge curve with the third
  surface [Benko2001]. Vertices with four or more edges: noise breaks the common point;
  Benkő et al. order the intersections along an edge and insert a short edge, Várady calls a
  constrained common-vertex fit hard and over-constrained, and OpenCascade tolerates gaps by
  enlarging the vertex tolerance while warning that large vertex tolerances leave edge
  trajectories undefined [L4 §2.3]. No source compares these options [L4 §6, item 3].
- **Loops.** `BRepCheck_Analyzer` requires closed, non-self-intersecting wires and one outer
  wire containing all others [OCCT, via L4]. Outer and inner loops are classified in each
  region's parameter domain (projected signed area for planes; unwrapped $(\theta,h)$ for
  cylinders and cones).
- **Pcurves.** For a non-planar surface, `BRepBuilderAPI_MakeFace(surface, wire)` needs
  pcurves on every edge already, "otherwise the wrong shape will be created"; it projects
  them itself only for planes [OCCT reference, via L4]. Lines and circles on planes,
  cylinders and cones have closed-form pcurves, which avoids projection error; otherwise
  `ShapeConstruct_ProjectCurveOnSurface`, then `BRepLib::SameParameter`.
- **Periodic surfaces.** An edge on a closed surface carries two pcurves (seam).
  `ShapeFix_Face` inserts missing seams and adds natural bounds for sphere and torus faces;
  faces without boundary (full sphere, torus) are built from natural bounds [OCCT shape
  healing guide, via L4].

## 4. Tolerances, sewing, healing, validity

| Item | Behaviour | Source |
|---|---|---|
| tolerance model | vertex, edge and face tolerances are the maximum distance to their representations; Booleans treat shapes as interfering within the sum of tolerances; tolerances only grow | BREP format and BOP specification [via L4] |
| `BRepLib::UpdateTolerances` | sets each tolerance to the maximum over connected shapes | [via L4]; the common rule Tol(V) ≥ Tol(E) ≥ Tol(F) was not found stated |
| `BRepBuilderAPI_Sewing` | merges coincident free boundaries within a working tolerance (default $10^{-6}$), does not change geometry or fill gaps; a large tolerance sews wrong neighbours | [via L4]; probe: 3 faces → closed valid solid |
| `ShapeFix_*` | precision and tolerance bounds default to $10^{-7}$; fixes needing more than `MaxTolerance` are skipped | [via L4] |
| `BRepCheck_Analyzer` | topology rules and SameParameter consistency | [via L4] |
| `ShapeUpgrade_UnifySameDomain` | merges faces on coincident surfaces only; a clean-up tool, not recognition | [via L4]; probe: 12 → 6 faces on a triangulated box |
| `BOPAlgo_MakerVolume` | builds only closed solids from faces; reports unused faces | probe: 6 loose faces → valid solid |

Literature view: tolerances "cannot guarantee robust algorithms", and topological decisions
should use a precision tighter than the data [Marussig2018, via L4]; robustness failures
trace to ambiguous incidence decisions [Hoffmann2001]; in 140 industrial parts geometry
errors were more common than topology errors and linked to inconsistent accuracy settings
[Gu2001]. Reconstruction systems choose tolerances from mesh edge length [Beniere2013],
leave them to the user [Benko2001], or use fixed values on normalised shapes (learned
methods); Autodesk freezes a tightly fitted boundary and fits the interior to a tolerance at
least ten times looser [Marinov2021pat, via L4].

**ReShape tolerance policy:** per-entity tolerances set from *measured* deviations (vertex
residuals, edge-to-polyline distances), bounded below by the kernel precision, with the
model-level value derived from the tolerance model of
[02 §9](02_mathematical_foundations.md), never a global guess.

## 5. Guaranteeing one face per region and a valid solid

- One face per triangle arises only from facet-by-facet conversion
  (`BRepBuilderAPI_MakeShapeOnMesh`: 126 triangles → 126 faces in the probe). The RAG route
  gives one face per region by construction.
- Validity routes [L4 §2.5]:
  1. **Shared topology:** create each edge once, use it in both faces with opposite
     orientation, assemble shell and solid; straightforward once consistency holds
     [Benko2001; Varady2008].
  2. **Independent faces, then sewing** at a measured tolerance; simpler, but gaps hide in
     tolerances.
  3. **Extended faces to `BOPAlgo_MakerVolume` / `BuilderSolid`**, which keep only closed
     solids: a repair and validation path.
- **Mixed analytic and freeform faces.** Analytic primaries are fitted first; freeform
  transitions take their boundaries from the analytic neighbours, not the reverse
  [Varady2008, via L4]. A freeform face's boundary is the exact intersection curve or
  iso-curve of its analytic neighbour where one exists, otherwise a shared fitted boundary
  curve ([06 §6](06_freeform_reconstruction.md)).
- **Fall-backs for unfittable regions:** a freeform B-spline with boundaries frozen to the
  neighbours' edges; GeomPlate / `BRepOffsetAPI_MakeFilling` for N-sided regions; as a last
  resort, the region's triangles as planar faces sharing its boundary edges, merged by
  `UnifySameDomain` and flagged, so the solid stays closed and the defect is local
  [L4 §4.1].

## 6. Coarse meshes and deformed geometry

- On CAD and FE meshes, boundary polylines are exact edge samples (good for branch selection
  and vertex seeding) but coarse along curved edges, which favours exact intersection for
  sharp edges and polylines only for selection and parameter ranges [L4 §2.6].
- After deformation, formerly tangent faces become even more ill-conditioned for
  intersection, analytic intersections lose meaning, but the RAG topology remains valid.
  Published routes keep the topology fixed and move the geometry [Hube2023; L6], which is
  ReShape's approach when nominal data exist ([09](09_deformed_geometry_reconstruction.md)).
  Without nominal data: RAG topology from the deformed mesh, freeform faces with shared
  boundary curves fitted to boundary polylines, and intersection only where the edge is
  clearly sharp.

## 7. Recommended approach

### 7.1 Initial implementation: topology first, from the region adjacency graph

Following L4's recommendation [L4 §4.1]:

1. **Topology extraction** (NumPy/SciPy): boundary half-edge chains between labels; chain
   ends at vertices with three or more labels are model vertices; closed chains without such
   a vertex are closed edges; loops classified in each region's parameter domain. Check the
   ComplexGen identities; repair violations with a small ILP or send them back to
   segmentation.
2. **Edge classification** along each chain by the normals of the fitted surfaces on both
   sides; the threshold is calibrated on test meshes (no source gives one).
3. **Sharp edges** by `IntAna_QuadQuadGeo`, falling back to `GeomAPI_IntSS` on trimmed
   surfaces; branch with the smallest Hausdorff distance to the chain polyline, rejected if
   above the edge tolerance; parameter range from the end vertices.
4. **Smooth edges without intersection**: rolling-ball contact curves for recognised
   fillets; profile vertices for swept faces; otherwise polyline fit and projection with
   measured tolerance.
5. **Vertices**: Newton on three surfaces; valence above three → least-squares point,
   short-edge insertion after ordering intersections if the gap exceeds tolerance, logged.
6. **Edges and pcurves**: each edge built once; closed-form pcurves on planes, cylinders and
   cones, projection otherwise; `SameParameter`.
7. **Faces**: `MakeFace(surface, outer wire)` plus inner wires; `ShapeFix_Face` for seams and
   natural bounds.
8. **Shell and solid** with shared edges; `MakeSolid`, orientation fix, `BRepCheck_Analyzer`,
   free-bounds check. Fallback: sewing at the maximum *measured* tolerance.
9. **Validation**: solid validity, free edges, per-face deviation to the mesh, volume and
   area against the mesh ([12](12_benchmark_and_validation_strategy.md)).

### 7.2 Alternatives

- Cell-complex route (`BOPAlgo_CellsBuilder` / `MakerVolume` with inside/outside labelling)
  for parts without fillets, and as a validation or repair path.
- Independent faces plus sewing (simpler, weaker).
- Exact global composition for deformed parts with nominal NURBS models [Hube2023].

### 7.3 Future improvements

- Constrained refitting at vertices of valence four or more and along smooth edges instead
  of tolerance enlargement [Benko2002; Varady2008].
- Setback vertex blends fitted with G1 constraints [Varady2008].
- Automatic choice between intersection and constructive edges by the tangential-contact
  discriminant [Patrikalakis2004].
- Learned edge or face proposals only if an ML dependency is ever accepted; no published
  validity rates justify it now.

### 7.1 Phase 1B additions

- Topology first, smooth edges never by intersection: confirmed by Langbein 2004,
  Várady 2007, Benkő–Várady 2004 and Mesh2Brep [P16, P18, P21, P22].
- Vertices of valence ≥ 4: Mesh2Brep's auxiliary-point constraint forces the intersecting
  primitives through one common point; one of the options of Q20, to test in E7 [P22].
- Blend networks: Várady's vocabulary (profile and spring curves, setback vertex blends,
  zero-length degeneration, loop merging) for the blend topology [P18].
- Fillet geometry: radius by per-vertex maximum ball against the fitted primaries; contact
  curves are not estimated by Kós et al. and must come from ReShape's own construction
  [Kos2000, P19].

## 8. Open questions

1. A numeric threshold for "sharp" at which intersection becomes safe (no source gives one).
2. The best treatment of vertices with four or more edges (three options, never compared).
3. Safe sewing tolerances for coarse FE meshes.
4. The validity rate (closed solids passing a kernel check) of any learned topology method.
5. Robustness of OpenCascade 8.0.1 on near-tangent configurations: L8 reports anecdotal
   near-tangent Boolean issues and a tolerance-growth fix in 8.0.2 that the pinned 8.0.1
   does not have ([13](13_technology_compatibility.md)).

# 03 — Mesh preprocessing

Scope: everything between reading the STL file and the first segmentation step:
parsing, vertex welding, topology, validity checks, normals, curvature, and the
classification of mesh edges into sharp and smooth. The central conclusion is that
**for CAD and FEA input, preprocessing must analyse the mesh without changing its
geometry.**

Sources: the literature note
[L1](literature_notes/L1_preprocessing_segmentation.md) (69 verified publications),
the local reviews, and three ReShape experiments in [support/](support/). Citation
keys are listed in [16_bibliography.md](16_bibliography.md).

## 1. Input classes and why they differ

| Property | CAD tessellation (exported STL) | FEA surface mesh (deformed or not) | Scan mesh (secondary) |
|---|---|---|---|
| vertex positions | on the exact surface, up to float32 rounding [ReShape: 02 §9.2] | at FE nodes: exact for the discretised model | noisy |
| triangle shape | strongly anisotropic; needles and slivers are legitimate | near-isotropic, roughly uniform size | near-isotropic, dense |
| density | adaptive to curvature; a plane can be two triangles, a cylinder a ring of long strips | roughly uniform | uniform |
| sharp edges | coincide with mesh edges | coincide with mesh edges if the FE mesh followed the CAD faces | cut across triangles |
| dominant error | chord (sag) error inside facets | discretisation and physical deformation | measurement noise |

The segmentation and curvature literature is dominated by the third column; ReShape's
main inputs are the first two [L1 §2.1]. Lavoué et al. are among the few to address
"optimally triangulated" CAD meshes directly, and state that sharp-edge detection is a
necessary first step there [Lavoue2005, via L1].

Three properties of CAD tessellations follow from how tessellators work (they bound the
chord deviation and the turning angle between facets; OpenCascade documents both
limits [OCCTMeshDoc, via L1]) [L1 §2.1, own analysis; consistent with ReShape
experiments]:

1. **Vertices lie on the exact surface; triangle interiors do not.** Fitting must use
   vertices (measured: radius error ~$10^{-8}$ from vertices versus ~$10^{-3}$ from
   centroids or area samples on a coarse tessellation;
   [support/fit_sampling_report.md](support/fit_sampling_report.md)).
2. **Facet normals are exact surface normals at interior points** of the facet (for a
   cylinder strip, at the strip's mid-generator). The Gauss map of facet normals is an
   exact sample of the true Gauss map; averaged vertex normals are not.
3. **Many vertices have no smooth neighbourhood.** On a cylinder of long strips
   between planar caps, every vertex lies on a sharp edge. Estimators that need a
   smooth one-ring around a vertex have no valid support there.

## 2. Parsing and vertex welding

- Binary STL stores each facet's three vertices separately, as 32-bit floats. The
  rounding is at most $2^{-24}\lvert x\rvert$ per coordinate: $1.9\times10^{-6}$ mm on a
  60 mm part at the origin ([support/tessellation_dihedral_report.md](support/tessellation_dihedral_report.md)).
  It grows with the distance from the origin, not with the part size.
- Shared vertices are written identically by the exporter, so exact (bitwise)
  duplicates are welded first. trimesh 5.2.5 merges vertices that agree after
  rounding to `tol.merge` $=10^{-8}$ model units [probe]; OpenCascade offers
  `Poly_MergeNodesTool` [probe: name].
- A second, tolerance-based weld closes tiny gaps between patches. Its tolerance must
  be tied to the float32 resolution of the coordinates and must stay far below the
  shortest legitimate edge; a tolerance relative to the bounding box can collapse
  small features [L1 §2.2, §4.1]. Any weld that would collapse an edge shorter than a
  few times the tolerance should be rejected and reported.

## 3. Topology and validity

Safe, information-preserving operations [L1 §2.2; Campen2012 via L1]:

| Operation | Tool | Notes |
|---|---|---|
| face–face and edge–face adjacency | trimesh `face_adjacency`, OpenCascade `Poly_Connect` | the basis of every later stage |
| non-manifold edges and vertices | NumPy on the edge–face incidence | report and split, do not delete |
| boundary loops, watertightness | edge incidence | an open mesh is a valid input; the B-Rep stage then produces a shell, not a solid |
| connected components | trimesh `split`, `scipy.sparse.csgraph` | each component is reconstructed separately |
| consistent orientation | trimesh `fix_winding`, `fix_normals` (breadth-first over manifold adjacency) | outward orientation checked by signed volume |
| degenerate (zero-area) faces | NumPy | remove only if adjacency stays valid; otherwise flag |
| needle and cap triangles | NumPy (angle and aspect statistics) | **flag, do not remove** |

Needle and cap triangles are legitimate geometry on CAD meshes. Campen et al. show that
removing needles while keeping the mesh manifold can be impossible, with a thin
cylinder as the example [Campen2012, via L1]. ReShape's own tessellation study shows
how extreme they are: the ratio of a triangle's longest edge to its height has a median
of 16 at a coarse setting and 77 at a fine setting, with maxima of 141 and 584; finer
CAD tessellation produces *more* slivers, because circles are refined and straight
edges are not ([support/tessellation_dihedral_report.md](support/tessellation_dihedral_report.md)).

## 4. Operations that destroy information

For CAD and FEA input the following are excluded [L1 §2.2]:

- **Smoothing and denoising** (bilateral filtering, normal filtering followed by vertex
  updates; Fleishman2003, Jones2003, Sun2007, Zheng2011 via L1). They move vertices off
  the exact surface and soften planarity. They remain the standard first step for
  noisy scans.
- **Remeshing and simplification.** Garland and Heckbert's quadric metric keeps
  planar regions, but relocates vertices in curved regions to quadric minimisers, and
  protects sharp boundaries only when edges are labelled beforehand [Garland1997, via
  L1]. Decimation also removes exactly the vertex samples that are exact.
- **Needle collapse and smooth hole filling**, which invent geometry.
- **Welding with a tolerance near the feature size.**

Under the As-Is intent the vertex positions *are* the measurement of the deformed shape;
altering them changes the result.

## 5. Normals

- **Facet normals** are exact for CAD tessellations (Section 1) and are the primary
  normal data.
- **Vertex normals** are needed by some estimators. They must be computed per smooth
  region, after the sharp edges are known; averaging across a sharp edge produces a
  normal that belongs to neither face [L1 §2.3, on Rusinkiewicz2004]. Max's weights are
  one standard choice [Max1999 via L1].
- In ABC's normal-estimation benchmark, normals computed from mesh connectivity
  (uniform face averaging) were near-exact and better than every learned estimator
  [Koch2019, P13 review]. Mesh connectivity carries the information; there is no case
  for learned normal estimation on mesh input.

## 6. Curvature

### 6.1 Theory

- If polyhedral surfaces converge to a smooth surface in Hausdorff distance, then
  convergence of normals, metric, area and Laplace–Beltrami operators are equivalent,
  but mean curvature converges only in the sense of distributions; the paper gives a
  counterexample to $L^2$ convergence [Hildebrandt2006, via L1].
- Meyer et al.'s cotangent operator has no convergence proof and behaves well only
  while triangles do not degenerate [Meyer2003, via L1]; its cotangent weights blow up
  on needle triangles.
- Rusinkiewicz's per-face estimator is exact on a sphere for any triangle shape if the
  vertex normals are exact [Rusinkiewicz2004, via L1], but vertex normals at sharp
  edges are not.
- Point- and normal-fitting estimators become unstable when the one-ring lies near two
  intersecting lines [Rusinkiewicz2004, Fig. 2, via L1], which is exactly the vertex
  layout of a strip-tessellated cylinder.
- Comparisons find the best estimator depends on the mesh class [Gatzke2003,
  Jin2005, via L1], and the literature disagrees on which is most stable on CAD meshes
  (Lavoué chose the normal-cycle tensor; Rusinkiewicz shows it degrading most under
  irregular tessellation) [L1 §6, item 2].

### 6.2 Consequence

Per-vertex curvature thresholds should not drive CAD-mesh segmentation. Instead, use
quantities that are exact or robust on CAD tessellations [L1 §2.3, own analysis;
supported by ReShape experiments]:

| Quantity | Why it works on CAD meshes |
|---|---|
| facet normals and their Gauss map | exact samples of the true normal field |
| per-edge dihedral angles | exact facet-to-facet rotation; divided by the centroid distance across the edge it approximates the normal curvature across that edge |
| region-level fits to vertices | vertices are exact samples (02 §9.2) |
| axis from the null direction of $\sum\mathbf n\mathbf n^T$ over facet normals | exact for cylinders and extrusions (02 §3.1) |
| slippage analysis on area-weighted facet samples | classifies planes, spheres, cylinders, surfaces of revolution, helices and extrusions by the null space of a $6\times6$ matrix [Gelfand2004, via L1] |

Vertex-based estimators (Meyer2003, Rusinkiewicz2004) remain appropriate for dense FEA
meshes and scans, with vertex normals computed per smooth region [L1 §4.2].

## 7. Sharp-edge detection

### 7.1 Practice in the literature

Most CAD-oriented methods mark an edge sharp when the angle between its facet normals
exceeds a fixed threshold: a user value [Lavoue2005], 30° [Yan2012], 35–55°
[Xu2026, secondary], or a user angle in radians in Gmsh's `classifySurfaces`
[GmshDoc] (all via L1). Noise-robust detectors (tensor voting, multiresolution
extraction, integral invariants) target scans. The one paper aimed specifically at
separating tangent ($C^1$) from sharp ($C^0$) transitions on triangle meshes
[DiAngelo2010] was read in Phase 1B [P15]: it predicts the facet tilt expected from local
curvature and flags vertices whose observed tilt exceeds it; thresholds still vary between
meshes (index 0.02–0.25), it has no tangent class and was not tested on CAD-kernel
tessellations. A reviewer proxy experiment found that a smoothness index of this type
scores a coarse tangent junction above a 45° sharp edge, so it cannot replace edge-run
logic (§7.3; [17](17_supplementary_review_and_scientific_audit.md)).

### 7.2 Why a single threshold fails on CAD tessellations

**Derivation** [L1 §2.4, own analysis; equivalent to 02 §9.1]. A circular arc of
radius $R$ tessellated with chord sag $s$ has a turning angle between adjacent facets of

$$
\theta=2\arccos\!\left(1-\frac{s}{R}\right),
$$

capped by the exporter's angular deflection. For $s=0.01$ mm: $\theta\approx7.3^\circ$
at $R=5$ mm and $16^\circ$ at $R=1$ mm; for $s=0.05$ mm and $R=0.5$ mm,
$\theta\approx52^\circ$; a 16-segment cylinder has $22.5^\circ$. Small holes and
fillets in coarse exports therefore exceed the 30–55° thresholds of the literature,
while a genuine shallow kink stays below the smooth-facet angles of a coarse cylinder.
Both errors occur in the same part.

**Measurement** ([support/tessellation_dihedral_report.md](support/tessellation_dihedral_report.md)):
on a test part with planes, tangent fillets, a boss, a hole and a 10° sharp edge,
facet angles inside smooth curved faces reach 13.9° at a coarse setting (0.5 mm,
0.5 rad), above the 10° sharp edge, so no single threshold separates them. At
0.05 mm / 0.2 rad and finer, they separate (largest smooth angle 5.7°).

### 7.3 Tessellation-aware classification (proposed)

Two signatures distinguish smooth-but-coarse edges from sharp edges [L1 §2.4, own
analysis]:

- **Runs.** A smooth-but-coarse edge belongs to a run of near-parallel edges
  (generators) with similar, same-sign dihedral angles, and the normals of the facets
  along the run lie on one great circle (cylinder) or small circle (cone) of the Gauss
  map. A sharp edge separates two Gauss-map clusters and is an isolated jump between
  two families of near-flat facets.
- **Tangent transitions.** Where a plane meets a tangent cylinder or fillet and the
  first vertex row lies on the tangency line, the first facet normal is the true
  normal at the middle of its angular span, so the dihedral angle at the tangency
  edge is $\theta/2$, followed by $\theta,\theta,\dots,\theta/2$. ReShape's measurement
  is consistent with this: at the coarsest setting, edges on tangent B-Rep edges
  measured 5.6–6.8°, against up to 13.9° inside curved faces.

Proposed classifier (to be validated; Section 10): compute for every edge the signed
dihedral angle and the centroid separation across it; estimate the mesh's angular
resolution $\hat\theta$ from the dihedral histogram or from the exporter's settings when
known; then label each edge as

| Label | Rule |
|---|---|
| sharp | angle well above $\hat\theta$, or an isolated jump between two near-flat families |
| smooth-tessellation | part of a consistent run whose facet normals lie on one Gauss-map circle |
| tangent-boundary candidate | the $\theta/2$ step next to a run of $\theta$ |
| undecided | everything else; resolved after fitting |

Shallow sharp edges below $\hat\theta$ can only be recovered after fitting, where two
faces of different type or orientation meet along a line. No paper states this test
for CAD tessellations [L1 §6, item 1]; it is ReShape's own proposal.

### 7.4 Phase 2 evidence (E2)

On kernel tessellations of 96 synthetic parts a single 25° dihedral threshold and the
tessellation-aware classifier of §7.3 performed equally on sharp edges (F1 0.997 / 0.996), because
no sharp edge was below 15° and smooth facet angles stayed below 13.8°. The run rules detected
shallow plane–plane kinks down to 1°, but kinks next to tangent arcs only from about 30°. The θ/2
tangent signature did **not** identify tangent edges (F1 0.09). Tangent boundaries must be found by
fitting ([20 §2–3](20_phase2_experiments.md)).

## 8. How tessellation density affects later stages

| Stage | Coarse tessellation | Fine tessellation |
|---|---|---|
| sharp-edge detection | smooth facet angles overlap shallow sharp edges (Section 7.2) | separable by angle |
| curvature | per-vertex estimators fail on strips (Section 6) | still unreliable on needles; region fits preferred |
| analytic fitting | few vertices per face but exact (a 90° fillet strip fitted from 16 vertices to $3\times10^{-8}$ relative radius error) | more vertices, same exactness |
| fillet recognition | a fillet may be one to three facets wide; type tests have little support | adequate support |
| freeform fitting | few samples per patch: control-point count must be limited, regularisation matters more | dense samples |
| B-Rep edges | boundary polylines coarse, but sharp edges come from exact surface intersections anyway | boundary polylines accurate |

## 9. Deformed FEA meshes

Sharp edges largely survive small strains, so the sharp-edge stage still applies
[L1 §2.6, own analysis]. When the undeformed and deformed meshes share connectivity,
which is common in FE exports, all topological and segmentation decisions can be made
on the undeformed configuration and transferred by vertex index (see
[09](09_deformed_geometry_reconstruction.md)). No segmentation paper evaluated on
deformed FE geometry was found [L1 §6, item 8].

## 10. Recommendations

### 10.1 Initial implementation

1. Read with trimesh; weld exact duplicates, then weld with a float32-scaled tolerance
   that never collapses a short edge.
2. Build adjacency; report non-manifold elements, boundary loops, components and
   orientation problems; orient consistently.
3. Flag (do not remove) degenerate, needle and cap triangles.
4. Do not smooth, remesh or simplify CAD or FEA input.
5. Use facet normals; compute vertex normals only per smooth region.
6. Classify edges with the tessellation-aware rules of Section 7.3. Expose the
   exporter's chord and angle tolerances as optional user inputs.
7. Record mesh statistics (edge-length range, angle histogram, estimated
   $\hat\theta$, quantisation level) for the tolerance model of
   [02 §9](02_mathematical_foundations.md) and for the validation reports.

### 10.2 Alternatives

- Fixed-angle classification as in Gmsh `classifySurfaces` as a baseline [L1 §4.2].
- Vertex curvature (Rusinkiewicz2004, normal-cycle tensor) for dense FEA meshes and
  scans.
- Feature-preserving normal filtering before segmentation, for scans only.

### 10.3 Future improvements

- Di Angelo's merit function as a ground-truth-free threshold calibrator, and its curvature-
  predicted tilt as one feature of the edge classifier, to be tested in Phase 2 (E2)
  [DiAngelo2010, P15].
- Robust feature detectors (tensor voting, integral invariants) for scan input.

### 10.4 Validation needed

- Edge classification accuracy against ground truth from STEP files tessellated with
  `BRepMesh_IncrementalMesh` at several deflections, keeping each triangle's source
  face; no such published benchmark for CAD tessellations was found [L1 §4.1].
- The same test on ABC meshes, whose Gmsh meshing parameters are not documented in
  the paper [Koch2019, P13 review].
- Whether commercial exporters place vertices exactly on the surface, as OpenCascade
  does.

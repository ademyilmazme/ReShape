# 09 — Deformed geometry reconstruction

Scope: reconstructing CAD geometry from shapes exported by finite element analysis
after deformation. This is a major application area for ReShape and the least mapped
part of the literature. It must serve two reconstruction intents:

- **Design Intent**: recover the idealised engineering geometry and its features.
- **As-Is**: keep the actual physical shape, including the deformation.

**Phase 1B terminology.** The scenarios of this document are ReShape's modes
([11 §0](11_proposed_reconstruction_methodology.md)): **S1 = Mode 1** (Mesh Reconstruction
of a deformed STL), **S2 = Mode 2** (Reference-Assisted Reconstruction: original CAD +
deformed STL), **S3 = Mode 3** (CAD Morphing: original CAD + FE nodal coordinates and
displacements; key reference [Gaun2014, P25]). Design Intent and As-Is are *intents*.
Hot-to-cold and cold-to-hot workflows, and why reversing displacement vectors does not
solve hot-to-cold in general, are treated in [11 §0.2](11_proposed_reconstruction_methodology.md)
and §10.6 below.

Sources: [L6](literature_notes/L6_deformed_geometry.md) (66 verified publications, 11
vendor documentation pages), the local papers (none addresses deformation), and the
ReShape experiments in [support/](support/).

## 1. What makes this problem different

A deformed FE result differs from a scan in three ways [L6 §2.1]:

1. It is noise-free but faceted at FE resolution.
2. When the analysis is available, every node of the deformed mesh is the image of a
   known node of the undeformed mesh, which was generated from the CAD: **material
   correspondence is exact**.
3. The B-Rep topology is normally unchanged: same faces, edges, vertices, adjacency.

The dedicated CAD/CAE literature builds on point 3. Louhichi et al. state that the
reconstructed deformed model has the same number of faces and edges as the nominal one,
so "only the geometry changes" [Louhichi2015, via L6]. Hube et al. reframe the task as
**shape modification rather than reconstruction**, because the initial CAD is available
[Hube2023, via L6]. This framing governs ReShape's approach whenever nominal data exist.

The literature is small. Hube et al. name essentially three prior dedicated works
[Louhichi2009IJCC; Louhichi2015; Becker2011]; L6 added the turbomachinery hot-to-cold
work [Gaun2014; Holder2020; Holder2022], the TUM isogeometric B-Rep mapping
[Baumgartner2017; Baumgartner2020], RBF morphing of B-Reps [Gagliardi2019], springback
die compensation [Lingbeek2005], AM compensation on native NURBS [Zhang2020] and
[Sarraga2004]. **No benchmark compares any of these methods on common data** [L6 §6.1].

## 2. Scenarios

| Scenario | Available | Correspondence | Literature support |
|---|---|---|---|
| S3 | nominal CAD, undeformed mesh, nodal displacement field | exact (by node) | best: four method families with reported accuracy |
| S2 | nominal CAD, deformed STL | must be computed (registration) | non-rigid metrology; no accuracy published for FEA-exported meshes |
| S1 | deformed STL only | none | rebuild every face; no published accuracy |

## 3. Method families for S3

| Family | Method | Strength | Weakness | Sources |
|---|---|---|---|---|
| A. per-face lattice refit | sample a $(u,v)$ lattice on each undeformed face, locate the samples in the undeformed mesh, move them with the mesh deformation (barycentric transfer, or a distance-weighted mean of nearby nodal displacements), interpolate a B-spline, trim with separately rebuilt edges | simple, per face | edges and faces fitted separately; inner-loop samples need a Coons patch | [Louhichi2009EJCM; Louhichi2015] |
| B. least squares on control-point displacements | with $(u_k,v_k)$ fixed, solve for control-point displacements; couple edges (special treatment, penalty or Lagrange terms) | linear, sparse; the surface stays parametrised by **material** coordinates, so original pcurves stay approximately valid | singularities at trimmed surfaces and with inadequate FE meshes [Gaun2014] | [Gaun2014; Baumgartner2017; Zhang2020] |
| C. one global deformation map composed with every spline | fit a trivariate Bézier volume $T$ to node pairs, compose $T\circ S$ exactly | watertightness largely preserved; carries features missing from the FE model | composed degree $m(n_1+n_2+n_3)$ (a biquadratic with a degree-4 volume reaches 24) needs degree reduction; $T$ must be a single Bézier span; moderate, smooth deformations only | [Hube2023] |
| D. space deformation of control points, then repair | move control points with an RBF or FFD field | uses existing morphing tools | "generally violates continuity"; gaps at trimmed edges need G0/G1 repair | [Gagliardi2019; Lingbeek2005; Brune2017] |

Generic form of family B [L6 §2.2, consistent with the sources]:

$$
\min_{\Delta\mathbf P}\ \sum_kw_k\Big\lVert\sum_iR_i(u_k,v_k)\,\Delta\mathbf P_i-\mathbf d_k\Big\rVert^2
+\lambda E_{\text{smooth}}(\Delta\mathbf P)
+\mu\sum_{\text{edges}}\sum_t\lVert S_a(c_a(t))-S_b(c_b(t))\rVert^2,
$$

with $\mathbf d_k$ the displacement of the material point at $(u_k,v_k)$ and the last term
coupling faces along shared edges.

### 3.1 The exactness issue

Moving control points by a non-affine field is not the same as moving the surface:
$\sum_iR_i(\mathbf P_i+\mathbf d(\mathbf P_i))\ne S+\mathbf d\circ S$ unless $\mathbf d$ is
affine. The discrepancy grows with the curvature of $\mathbf d$ and the distance between
control polygon and surface, and shrinks under knot refinement. A NURBS composed with an
RBF or a piecewise-linear FE field is not a NURBS of any degree. **Every practical route
for FE displacement fields is an approximation whose error must be measured** [L6 §2.2,
own analysis, matching the observations of Lingbeek2005 and Gagliardi2019]. Trimmed faces
add a further error: pcurves live in the parameter domain while edges and adjacent
surfaces are moved or fitted independently. Hube et al. cite Marussig and Hughes for the
statement that all trimmed CAD data are inherently approximate [L6 §2.6].

### 3.2 Reported accuracy

| Source | Case | Deformation | Reported error | Metric |
|---|---|---|---|---|
| Louhichi2015 | connecting rod, 16 faces | nodal displacement 0–0.17 mm | max 0.002 mm | distance from interpolation nodes to the fitted surface |
| Louhichi2015 | rocker toggle, 30 faces | 0–3.0 mm | max 0.015 mm | same |
| Louhichi2009EJCM | bars, pressurised cylinder (3–15 % volume change) | not given | about $10^{-4}$ for parts of size about $10^2$ | nodes projected on the fitted surface |
| Hube2023 | plate with hole, max deflection 18.88 mm | | mean 0.296 / max 1.08 mm (low degree), mean 0.021 / max 0.15 mm (high degree) | pointwise at samples |
| Hube2023 | sensor box, max 6.59 mm | | mean $3.5\times10^{-3}$ / max $4.6\times10^{-2}$ mm to mean $7.1\times10^{-4}$ / max $1.0\times10^{-2}$ mm; degree reduction adds about $10^{-8}$ mm | pointwise at samples |
| Lingbeek2005 | flange part, springback max 4.2 mm | | normal distance < 0.2 mm; two small gaps | CAD to modified mesh |
| Baumgartner2017 | crane hook compliance optimisation | | compliance gain 24.00 % (mesh) vs 24.01 % (CAD); no geometric error | performance |
| Gaun2014 (P25, read in Phase 1B) | compressor aerofoil faces (1502–1975 nodes per face) and exhaust mixer faces (2945–11285 nodes), max displacement about 3 mm | hot-to-cold FE field | max $1\times10^{-4}$ to $8\times10^{-3}$ mm, mean $6\times10^{-6}$ to $9\times10^{-5}$ mm (Tables 1–2) | residual at the fitted FE nodes (training error only) |
| Baumgartner2020 (P24, read in Phase 1B) | flow channel (diameter $2\times10^{-2}$ units) | optimised shape update | max mapping error $1.23\times10^{-5}$; edge gap max $4.58\times10^{-6}$; normal-angle jump max $1.14\times10^{-2}$° with displacement and rotation coupling; without coupling 1.57° (Table 4.7) | mapping error, gap and rotation along coupled edges |
| Baumgartner2020 | test plate, initial diameter 180 units | test fields | without coupling: gaps > 0.1 units (drawing tolerance 0.001), kinks up to almost 3° (Sec. 4.6.2); with coupling: max gap $1.68\times10^{-2}$ / $7.80\times10^{-3}$, max rotation $1.75\times10^{-2}$° / $1.10\times10^{-2}$° (Table 4.3) | same |

Rows up to Baumgartner2017 via L6 §2.3. The metrics differ (residuals at the fitted nodes
are not independent errors between nodes). *Phase 1B correction:* Phase 1 stated that no
paper reports edge gaps or G1 angles quantitatively; the Baumgärtner thesis does (rows
above), and shows that without explicit edge coupling the refit opens gaps and kinks far
above drawing tolerances. Gaun 2014 reports no gap or G1 numbers [P25].

## 4. S2: nominal CAD and deformed STL

A correspondence must be computed. Engineering practice is non-rigid metrology of
compliant parts [Sabri2013, via L6]: virtual distortion compensation with fixation points
[Weckenmann2005], GNIF (geodesic, near-isometric correspondences, then FE registration)
[RadvarEsfahlan2012], and IDI, based on optimal-step non-rigid ICP [Abenhaim2011;
Amberg2007]. Each needs assumptions: near isometry, smoothness and thickness-dependent
stiffness, or material data and boundary conditions. Graphics offers non-rigid ICP
[Amberg2007], correspondence optimisation [Li2008] and coherent point drift
[Myronenko2010] [L6 §2.4].

trimesh 5.2.5 implements Amberg's algorithm (`registration.nricp_amberg`), usable with
`use_faces=False` in the current environment because `rtree` is absent [L6 problems;
probe]. After non-rigid registration of a face-labelled nominal tessellation, each
deformed triangle takes the label of the nearest registered triangle; **no source
evaluates label-transfer accuracy at face boundaries** [L6 §6.1, item 8].

## 5. S1: deformed STL only

Published approaches rebuild every face as a B-spline after identifying the per-face
triangulation [BenMakhlouf2019; Elloumi2024; abstracts only], or build mesh-based
geometry [Owen2003]. **No published accuracy exists for S1** [L6 §6.1, item 3]. The only
explicit rule for keeping a face analytic is Louhichi's: keep the face type and update
its parameters for small deformations, use NURBS for large ones, chosen up front, with
automation named as future work [Louhichi2009EJCM, via L6]. Lingbeek et al. make the
converse point: a planar face remains flat unless converted to freeform, so keeping
analytic types silently discards deformation [Lingbeek2005, via L6].

## 6. Analytic or freeform? A per-face decision rule

No published, automatic, per-face criterion exists [L6 §6.1, item 4]. ReShape derives
one from two pieces of evidence.

**What an analytic face preserves** (ReShape experiment, corrected in Phase 1B:
[support/deformation_preservation_report.md](support/deformation_preservation_report.md),
[02 §9.5](02_mathematical_foundations.md)). Fit residual, reconstruction error against
the deformed geometry, and deformation relative to the nominal geometry are different
quantities. A *freely* fitted cylinder preserves rigid motion and uniform radial
expansion exactly: its residual is zero because the deformation is carried by the fitted
position and radius, not because it was lost. It loses the parts of a deformation that a
cylinder cannot represent: all of an ovalisation, about 0.66 of the amplitude of a
parabolic bending (the mean offset is kept as an axis shift), about 0.89 of a 5 mm wide
bump. The lost amount equals the reconstruction error. A cylinder whose parameters are
*constrained* to nominal values loses everything those parameters would have carried
(uniform expansion is lost entirely with the radius fixed). Displacement tangential to
the surface (axial elongation, sliding along the axis) is invisible to any surface fit and
appears only in edge and trim positions.

**What the data can resolve.** For node-based fitting, the noise floor is the float32
quantisation of the coordinates ([02 §9.6](02_mathematical_foundations.md)); for samples
taken on facets, it is the chord sag $s\approx h^2/(8R)$ of the FE mesh (edge length $h$,
radius $R$) [L6 §2.5, own analysis]. Deformation below the floor cannot be distinguished
from discretisation.

**Rule (provisional):**

| Mode | Face stays analytic when | Otherwise |
|---|---|---|
| As-Is | the *freely* fitted analytic surface (no parameter tied to a nominal value) has maximum reconstruction error against the deformed geometry $\le\tau_{\text{rec}}$. $\tau_{\text{rec}}$ is the use-case accuracy requirement (if the user names the smallest deformation $A_{\min}$ to keep, with relative accuracy $\eta$: $\tau_{\text{rec}}\le\eta A_{\min}$); it must lie above the noise floor. Because the lost deformation is bounded by the reconstruction error for every mode, no mode-specific factor is needed ([02 §9.5](02_mathematical_foundations.md)). Values of $\tau_{\text{rec}}$ and $\eta$ are user inputs to be calibrated in Phase 2 (Q27, Q32), not constants | B-spline face, optionally stored as analytic base surface + low-order normal deviation field over its $(u,v)$ [Samareh2004 template, via L6] |
| Design Intent | analytic type accepted by the model-selection rule of [04 §5](04_segmentation_and_recognition.md) | — (the deformation is idealised away **and reported per face**) |

"Same type, new parameters" (for example a uniformly expanded pressurised cylinder) is
recognised as analytic under the As-Is intent, provided no constraint snaps the parameter back to
nominal. Under the As-Is intent, relations between faces are detected and reported, never enforced
([05 §5.3](05_surface_fitting.md)), because GlobFit-style regularisation demonstrably
erases real sub-millimetre differences [Li2011, P08].

## 7. Isogeometric analysis as the limiting case

In isogeometric analysis the deformed geometry is the CAD geometry with displaced control
variables; nonlinear analysis on trimmed multi-patch B-Reps exists [Breitenberger2015,
metadata], which contradicts an older statement that IGA is limited to 2D linear
elasticity [Louhichi2015, §2.1] [L6 §6.2]. For ordinary FE results the bridge is to
*project* the FE displacement field onto the CAD's spline spaces with weak edge coupling,
which is the isogeometric B-Rep mapping of Baumgärtner et al. [Baumgartner2017]. The
error of that projection has not been analysed [L6 §6.1, item 5].

## 8. Commercial tools

Documentation fetched by L6 (§2.7) shows that FEA vendors export **faceted or mesh-based**
deformed bodies:

- Ansys Mechanical "Geometry from Deformation Results": mesh-based geometry with the
  limitations of imported mesh geometry.
- Abaqus/CAE "import deformed configuration": an orphan mesh; geometry is rebuilt manually
  from element faces.
- COMSOL "Remesh Deformed Configuration": a new geometry for remeshing; NURBS export not
  mentioned.
- HyperMesh "FE Geometry": topology on top of the mesh; many CAD operations unsupported.

NURBS-quality deformed CAD comes from morphing the nominal CAD (Siemens NX global
deformation per a 2024 Simcenter blog; vendor material, no accuracy given) or from
third-party fitting (CADfix claims a mesh-to-B-Rep gap below the typical mesh edge length;
vendor claim, unverified). Vendor forum posts describe SpaceClaim's facet route as not
robust for curved faces (reported, not verified).

## 9. Use cases and accuracy needs

| Use | Stated requirement | Source |
|---|---|---|
| assembly / interference in the deformed state | errors two orders below the displacements judged adequate | [Louhichi2015] |
| shape-optimisation feedback | performance preserved (24.00 % vs 24.01 %), G0/G1, meshable | [Baumgartner2017] |
| springback die compensation | CAD-to-mesh < 0.2 mm on 4.2 mm springback; smooth class-A panels; accuracy limited by the FE prediction | [Lingbeek2005] |
| AM distortion compensation | feature-based compensation: 0.087 % mean absolute percent error vs 1.82 % STL-based | [Bushra2026, partial] |
| hot-to-cold turbomachinery | within machining tolerances; cold shapes within 0.01 mm | [Holder2020; Holder2022, abstracts] |
| re-analysis on deformed geometry | **no stated requirement**; remeshed geometry carries no residual stress | [L6 §2.8] |

## 10. Recommended approach

### 10.1 Mode 3 / S3 (CAD + FE nodes + displacements): CAD morphing by material-coordinate refit

*Updated in Phase 1B after reading Gaun 2014 [P25] and the Baumgärtner thesis [P24]. The
core (least squares on control-point displacements at fixed material parameters) is
confirmed by Gaun 2014, Eqs. 26–38; the edge treatment is reopened as a benchmark
question.*

1. Sample each nominal face on a $(u,v)$ grid inside its trimmed domain
   (`BRepClass_FaceClassifier`) and every edge at Gauss points.
2. Evaluate the displacement at every sample by locating it on the undeformed FE surface
   and interpolating with the element shape functions (this is the thesis' direction,
   Algorithm 4.1: CAD samples projected onto the mesh). Gaun instead projects each FE node
   once onto the nominal surface to get its $(u,v)$ (P25 §5); both keep parameters fixed.
   Fallback where the FE surface and CAD do not coincide: `scipy.interpolate.RBFInterpolator`
   (cubic kernel, degree-1 polynomial).
3. **Analytic faces** (Phase 1B correction, [02 §9.5](02_mathematical_foundations.md)): refit
   the analytic type freely to the displaced samples; keep it if the reconstruction error is
   at most $\tau_{\text{rec}}$ (rigid motion and size changes are then preserved exactly in
   the parameters). Otherwise convert the face to B-spline. Neither Gaun nor Baumgärtner keeps
   analytic types: both work on B-splines only, which represent rigid and other affine
   motions exactly (control points moved by an affine map; reviewer check in P24) but
   lose the type.
4. **B-spline faces**: `BRepBuilderAPI_NurbsConvert` where needed, knot refinement so the
   net can follow the field (thesis rule: degree at least 3, element size between the
   filter radius and twice it, Sec. 4.8), artificial displacement samples by barycentric
   interpolation or extrapolation in empty or trimmed knot spans (Gaun Eqs. 39–55), and a
   rank-revealing or damped solver (truncated SVD in Gaun; `scipy.sparse.linalg.lsmr`), not
   normal equations.
5. **Edges**, two variants to compare in Phase 2:
   - *sequential* (Gaun): fit each shared edge once, then each face with its boundary
     control points fixed; exact G0 where faces share a boundary curve; G1 restored by
     correcting the second control-point row (Gaun Eqs. 73–75), applied to **both** faces
     (correcting one face only leaves half the angle, reviewer check in P25);
   - *joint penalty* (Baumgärtner Eqs. 4.29, 4.41, 4.55, 4.60): one system with
     displacement and rotation coupling along edges; also works for trimmed, non-matching
     edges; near-G0 and near-G1 only, penalty factors need a parameter study.
6. Rebuild faces with the original pcurves, recompute pcurves where the error exceeds the
   tolerance (`ShapeConstruct_ProjectCurveOnSurface`), sew, heal, validate.
7. Try type recovery on converted faces (`ShapeAnalysis_CanonicalRecognition`,
   `GeomConvert_SurfToAnaSurf`) at $\tau_{\text{rec}}$.
8. Report per face: maximum and RMS distance to the deformed FE surface measured on
   **held-out** nodes (Gaun reports only training residuals), edge gaps, and normal-angle
   jumps across edges that are G1 in the nominal model.

Topology and face identity are preserved, so the result maps one to one onto the nominal
feature tree, which matters for the CAD adapters.

### 10.2 Mode 2 / S2 (CAD + deformed STL): reference-assisted reconstruction

1. Rigid alignment: Procrustes on landmarks if available, then point-to-plane ICP written
   with `cKDTree` (trimesh's ICP needs `rtree`).
2. Non-rigid registration of the face-labelled nominal tessellation to the deformed STL
   (`trimesh.registration.nricp_amberg(use_faces=False)`, decreasing stiffness).
3. Use the registered vertex displacements as the S3 field and run 10.1.
4. Final refinement of control points against the STL itself, regularised towards the S3
   solution.

Risks: thin parts with large rotations, symmetric parts with ambiguous correspondence.

### 10.3 Mode 1 / S1 (deformed STL only)

Run the standard pipeline ([11](11_proposed_reconstruction_methodology.md)) with the
decision rule of Section 6: analytic faces only if their free fit reproduces the
deformed geometry within $\tau_{\text{rec}}$, B-spline faces otherwise ([06](06_freeform_reconstruction.md)); edges from exact intersections between
analytic neighbours and from fitted boundary polylines elsewhere. Under Design Intent,
idealise and report the removed deviation per face.

### 10.4 Cross-cutting

- Every run produces a verification report: per-face max and RMS deviation to the input
  mesh, edge-gap statistics, solid validity, volume change.
- Do not assume vertex or facet correspondence between undeformed and deformed exports
  unless verified for the exporting tool; if it holds, S2 becomes S3 for free [L6 §4.4].

### 10.5 Alternatives and future work

- GeomPlate constrained by deformed edges and interior samples (simple, no material
  parametrisation, may bulge on coarse data) [Louhichi2009EJCM].
- A global space map (RBF or B-spline volume) fitted to node pairs, then per-face refit on
  mapped samples: a numerical version of Hube et al., useful for defeatured models.
- Weak (penalty or Nitsche) coupling of all faces in one system for G1 across edges
  [Baumgartner2017]; Gagliardi's G0/G1 repair as a post-step; exact composition for
  low-order global deformations [Hube2023].
- Modal or DCT deviation bases for compact As-Is representation [Samper2007;
  Huang2002, metadata].

### 10.6 Hot-to-cold and cold-to-hot in Modes 2 and 3

- **Cold-to-hot** (off-design or running geometry for analysis): Mode 3 with the forward
  field computed on the cold CAD; Mode 2 when only the hot mesh exists. Both are geometric
  problems; the methods of 10.1 and 10.2 apply directly.
- **Hot-to-cold** (manufacturing geometry from a hot design): Mode 3 is correct only when
  the CAE side supplies the converged inverse field (hot nodes with displacements to their
  cold positions). Gaun 2014 morphs such a field once and does not iterate the physics
  [P25 §1]. A field from analysing the hot shape as if it were unloaded, simply reversed,
  is a first-order approximation whose error is second order in strain and rotation
  (millimetre-scale for degrees of untwist, [11 §0.2](11_proposed_reconstruction_methodology.md),
  [support/hot_to_cold_inversion_report.md](support/hot_to_cold_inversion_report.md)).
  Mode 3 accepts it only with a flag and an error estimate.
- Inside an iterative CAE loop (one analysis per iteration [Holder2020, abstract only]),
  Mode 3 is the geometry update of each iteration. Because every iteration re-morphs the
  same CAD, the morph must be repeatable and must not accumulate fitting error: morph from
  the original CAD each time with the accumulated field, rather than chaining morphs
  (ReShape recommendation, to test in E10).
- Geometric inversion of a *given* map, $\mathbf X=\mathbf x-\mathbf u(\mathbf X)$ solved by
  fixed point on the interpolated field, is within ReShape's scope; it removes the
  evaluation-point error of naive reversal but not the physics error of a field computed on
  the wrong geometry.

## 11. Differences from nominal reconstruction

| Aspect | Nominal geometry | Deformed geometry |
|---|---|---|
| analytic faces | the norm; accepted at rounding-level residuals | the exception under the As-Is intent; accepted only if the free fit reproduces the deformed geometry within $\tau_{\text{rec}}$ |
| constraints and relations | enforced (Design Intent) | detected and reported (As-Is) |
| topology | reconstructed from the mesh | known when nominal data exist; reconstructed otherwise |
| correspondence | not needed | central (S2, S3) |
| freeform fitting | only for sculpted faces | for most deformed faces; edges first, material parametrisation |
| validation reference | ground-truth CAD | the deformed mesh (As-Is) and the nominal CAD (Design Intent) |
| tolerance | from tessellation and quantisation | additionally bounded by the smallest deformation to preserve |

## 12. Open questions

From [L6 §6.1] and ReShape's analysis:

1. No benchmark compares the S3 method families on common FE results.
2. Edge gaps and G1 angles after reconstruction are never quantified.
3. S1 accuracy is unknown.
4. No automatic analytic-versus-freeform criterion has been validated (Section 6 is a
   proposal).
5. The error of projecting a C0 FE displacement field onto a spline space, and the knot
   refinement needed for a tolerance, are unanalysed.
6. Geometric requirements for re-analysis on deformed geometry are undefined.
7. Contact-induced topology changes and defeatured FE models are largely untreated.
8. Label-transfer accuracy after non-rigid registration is unevaluated.
9. Whether FEA exporters preserve vertex order between undeformed and deformed exports is
   undocumented.

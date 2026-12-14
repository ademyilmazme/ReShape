# 04 — Segmentation and surface recognition

Scope: partitioning the mesh into regions that each correspond to one CAD face, and
deciding which surface type explains each region (plane, sphere, cylinder, cone,
torus, surface of revolution, extrusion, freeform). Fitting itself is in
[05](05_surface_fitting.md); the formulas are in [02](02_mathematical_foundations.md).

Sources: literature notes [L1](literature_notes/L1_preprocessing_segmentation.md) and
[L2](literature_notes/L2_recognition_fitting_constraints.md); local papers P01, P03,
P05, P06, P11; ReShape experiments in [support/](support/).

## 1. The problem and the consensus

Segmentation and fitting depend on each other: known surfaces give the segmentation,
and a known segmentation gives the surfaces [Gelfand2004, via L1]. The literature
resolves this by alternating the two, in one of three patterns [L1 §2.6]:

| Pattern | Examples |
|---|---|
| Lloyd-type variational partitioning with fitted proxies | VSA [CohenSteiner2004], hybrid proxies [WuKobbelt2005], quadric proxies [Yan2012] |
| grow and fit | [Vieira2004], [Benko2001, P03], [BenkoVarady2004] |
| over-segment, then merge by fit error | [Lavoue2005], Yan's merge test [Yan2012], hierarchical fitting [Attene2006, P06], aggregation [Romanengo2023] |

The quantitative evidence that segmentation dominates end-to-end quality is Point2CAD's
ablation: with ground-truth segmentation the surface F-score is 0.947, with learned
segmentation 0.78–0.79, and edges drop from 0.816 to about 0.61 [Liu2024, P11
review, Table 5].

## 2. Segmentation families

| Family | How it works | CAD-mesh suitability | Main weakness | Source |
|---|---|---|---|---|
| dihedral-angle partition | connected components over edges below an angle threshold | fast, exact on fine tessellations | merges tangent faces; fails on coarse tessellations (Section 4) | Gmsh `classifySurfaces` [GmshDoc]; first stage of [Yan2012], [Beniere2013, P01] |
| direct segmentation | remove triangles near sharp edges and small blends; the rest falls apart into regions | designed for engineering parts | thresholds unpublished | [Benko2001, P03] |
| curvature clustering + region growing | K-means on principal curvatures, grow, merge on a region adjacency graph | designed for CAD meshes, with mesh enrichment for sparse ones | depends on per-vertex curvature (see [03 §6](03_mesh_preprocessing.md)) | [Lavoue2005] |
| region growing with normal / residual tests | grow seeds while normals and fit residuals stay within tolerance | simple, deterministic | deliberately under-segments tangent-continuous sets [Rabbani2006]; stops at high curvature [Yan2012] | [Rabbani2006], [Vieira2004] |
| hierarchical fitting | merge adjacent clusters whose union is best fitted by a primitive; binary tree | mesh-native, ~8 s per 100k faces | level must be chosen by the user; may merge blends early [Yan2012] | [Attene2006, P06] |
| variational shape approximation | Lloyd iterations: assign faces to the best proxy, refit proxies | strong with sharp-edge constraints | needs a region count or tolerance, seeds, teleportation | [CohenSteiner2004], [WuKobbelt2005], [Yan2012] |
| RANSAC | sample minimal sets, score by inliers in a band, extract the best | robust to noise and outliers | leaves freeform and blends unexplained; jagged boundaries on meshes | [Schnabel2007, P05] |
| Hough voting in canonical pose | normals fix the pose; vote in 1–2 parameters | robust on noisy segments | operates on pre-segmented data | [Raffo2022], [Romanengo2023] |
| slippage / kinematic analysis | null space of a $6\times6$ (or $7\times7$) matrix of points and normals | exact on CAD data; classifies swept types | patch size choice | [Gelfand2004], [Hofer2005] |
| learned point segmentation | network predicts per-point labels | trained on point clouds, not meshes | needs GPU training; quality is the bottleneck | ParSeNet, HPNet (used in [Liu2024, P11]) |

### 2.1 Published comparisons

- Attene et al. compared five algorithms, including the fitting-primitives method of
  P06, on a common set with CAD models. The comparison was qualitative; no algorithm
  was best for all purposes [Attene2006cmp, via L1].
- Yan et al. report, on the Tesa model, an RMS Hausdorff error of $3.3\times10^{-3}$
  with 22 quadric proxies against $2.1\times10^{-2}$ for 80 VSA planes,
  $2.8\times10^{-2}$ for 24 hybrid proxies and $5.9\times10^{-3}$ for their 2006
  method; using sharp features cut a run time from over an hour to minutes [Yan2012,
  via L1, Fig. 10].
- Romanengo et al. report a better Dice index on the Fit4CAD benchmark than a
  primitive-growing method, ParSeNet and HPNet, at 50.7 s per model against 286.0 s
  for primitive growing [Romanengo2023, via L2, Sec. 6.2].
- **No quantitative head-to-head comparison on CAD tessellations with ground-truth
  faces was found** [L1 §6, item 4]. Chen et al.'s benchmark is semantic part
  segmentation, not CAD faces [Chen2009, via L1].

## 3. Recognition of surface types

### 3.1 Gauss-map and kinematic signatures

On clean data the surface type is visible in the normals, before any fit:

| Type | Facet normals on the Gauss sphere | Kinematic null space (line-element analysis) |
|---|---|---|
| plane | one point | 4 |
| sphere | area-filling, centred | 3 |
| cylinder of revolution | great circle | 2 |
| cone of revolution | small circle | 2 (spiral centres cluster at the apex) |
| general extrusion | great circle (arc) | 1 (translation) |
| surface of revolution, torus | band | 1 (rotation) |
| helical surface | band | 1 (helical motion) |
| freeform | area | 0 |

The line-element method of Hofer et al. adds the coordinate $\lambda=\mathbf x\cdot\mathbf n$
to Plücker line coordinates and reads the type from the number $k$ of near-null
eigenvectors of a $7\times7$ matrix: 4 plane, 3 sphere, 2 cylinder or cone of revolution
or spiral cylinder, 1 general cylinder, general cone, surface of revolution, helical or
spiral surface. For $k=2$, combinations of the two eigenvectors have spiral centres at
infinity for a cylinder and clustered at the vertex for a cone: a direct test for the
cone/cylinder ambiguity [Hofer2005, via L2]. Gelfand and Guibas' $6\times6$ slippage
matrix gives the rigid-motion part of this classification (3 sphere or plane, 2
cylinder, 1 extrusion, revolution or helix), with "small" eigenvalues defined by
$\lambda_6/\lambda_k>g$, $g\in[100,300]$; rigid motions cannot separate a cone from
other surfaces of revolution [Gelfand2004, via L2]. Andrews and Séquin show that the
usual unit normalisation makes kinematic fits basis dependent, and that a Taubin-type
normalisation removes this [AndrewsSequin2013, via L2].

On CAD tessellations these signatures are computed from **facet normals and facet
centroids weighted by area**, which are exact samples of the normal field
([03 §1](03_mesh_preprocessing.md)).

### 3.2 Swept surfaces

Translational (extrusion) and rotational surfaces are recognised from the normals
alone: the extrusion direction as the smallest eigenvector of $\sum\mathbf n\mathbf n^T$,
the rotation axis by Plücker line geometry ([02 §3](02_mathematical_foundations.md);
[Benko2001, P03]; [Pottmann2004, via L2]). The profile is then reconstructed in the
sweep or meridian plane, as a tangent-constrained chain of lines and arcs or as a
2D B-spline ([05 §6](05_surface_fitting.md)). In the published test, the profile
arc radii came out up to 7.8 % off on noisy data [Benko2001, P03 review], so short arcs
are weakly determined.

### 3.3 Distinguishing similar types

| Ambiguity | Why it is hard | Remedies in the literature | ReShape note |
|---|---|---|---|
| plane vs large-radius cylinder or sphere | a small patch looks planar; a shallow cylinder is classified as planar by slippage [Gelfand2004, via L2] | curvature parametrisation with $k\to0$ regular [Lukacs1998]; radius large relative to patch size → plane [L2 §4.1] | decide by vertex residual of the plane fit against $\tau_v$ |
| cylinder vs cone with small half-angle | the most frequent failure in SHREC 2022 (11 outlier cones with half-angle near 0 and apex far away) [Romanengo2022SHREC, via L2] | faithful cone with $\langle\mathbf n,\mathbf a\rangle\to0$ regular [Lukacs1998]; spiral-centre test [Hofer2005]; demote to cylinder if the scaling parameter is below $t_{cyl}=10^{-6}$ [AndrewsSequin2014] | the three remedies were never compared on common data [L2 §6, item 6] |
| sphere vs torus patch, torus vs cylinder | torus with $k\approx s$ is a sphere; with major radius $\to\infty$ it is a cylinder, and that limit is singular [Lukacs1998] | fit simpler types first | the $s\to0$ singularity is real in floating point ([02 §2.4](02_mathematical_foundations.md)); test the cylinder before the torus |
| extrusion vs cylinder | a cylinder is an extrusion with a circular profile | fit the profile; a single arc means a cylinder [Benko2001, P03] | profile-first recognition gives the sketch for free |
| small and partial patches | few samples, strongly correlated parameters | none published for CAD tessellations | narrow fillet strips are the critical case |

## 4. CAD tessellations need tessellation-aware segmentation

Fixed dihedral thresholds fail on coarse CAD tessellations (smooth facets up to 13.9°
against a 10° sharp edge at a coarse setting;
[support/tessellation_dihedral_report.md](support/tessellation_dihedral_report.md)),
and dihedral partitions merge tangent faces into one component [Lavoue2005;
Xu2026, via L1]. Sharp-edge partitioning is therefore only the first stage. The
proposed tessellation-aware edge classifier is in [03 §7.3](03_mesh_preprocessing.md).

## 5. Model selection between nested types

Plane is contained in sphere and cylinder, cylinder in cone, sphere and cylinder in
torus (as limits). With exact least squares a more general type never fits worse, so
"lowest residual" is biased towards complex types [L2 §2.4]. Point2CAD and the Hough
methods nevertheless choose by lowest error [Liu2024, P11; Raffo2022, via L2].

Two principled options:

- **Geometric information criteria** [Kanatani2004, via L2]:
  $\text{G-AIC}=\hat J+2(Nd+p)\sigma^2$ and
  $\text{G-MDL}=\hat J-(Nd+p)\sigma^2\log(\sigma/L)^2$, with $d=2$ for surfaces, $p$
  the number of parameters, $\sigma$ the noise level and $L$ a reference length. For
  surfaces the $Nd$ term is common to all types, so comparing types reduces to
  $\hat J+2p\sigma^2$. In Kanatani's tests G-MDL almost always chose the degenerate
  (simpler) model and G-AIC detected degeneracies sharply but sometimes kept the
  general model.
- **Tolerance acceptance, simplest first**: accept a simpler type if its error is
  within a user tolerance of the general fit [AndrewsSequin2014, via L2]; test types
  in order of increasing complexity [Benko2001, P03; Hofer2005; BeslJain1988].

Neither has been evaluated on tessellated CAD or FEA meshes, where residuals are
systematic rather than Gaussian [L2 §2.4]. **ReShape decision rule (provisional):**

| Mode | Rule |
|---|---|
| CAD export (vertices exact) | accept the simplest type, in the order plane, sphere, cylinder, cone, torus, surface of revolution / extrusion, freeform, whose maximum area-weighted vertex residual is below $\tau_v$ and whose facets pass the sag check of [02 §9.3](02_mathematical_foundations.md). With exact vertices the true type fits to rounding level, so this test is sharp. |
| Design Intent on imperfect data (scans, deformed parts) | G-MDL with $\sigma$ from the tolerance model; report the deviation introduced |
| As-Is | G-AIC with $\sigma$ from the export tolerance, and the analytic face accepted only if its free fit (no parameter tied to a nominal value) reproduces the deformed geometry within $\tau_{\text{rec}}$ ([02 §9.5](02_mathematical_foundations.md), corrected in Phase 1B); otherwise freeform |

## 6. Mesh-specific issues

- **Vertices, not integrated error.** Andrews and Séquin show that measuring a general
  quadric fit only at the vertices of a sparse, non-uniform mesh can collapse it to a
  double plane, and recommend integrating over triangles [AndrewsSequin2014, via L2].
  For *type-specific* fits on CAD tessellations, integration adds the chord bias
  measured in [02 §9.2](02_mathematical_foundations.md), while the double-plane failure
  cannot occur. ReShape uses area-weighted vertex residuals for type-specific fits and
  keeps integration for general quadric or freeform fits on very sparse meshes.
- **Boundary leakage.** On clean meshes, "outliers" are mostly vertices of a
  neighbouring face or fillet that leak into a region at its boundary, vertices of
  slivers, or locally deformed zones [L2 §2.5]. A bounded-influence loss with its scale
  tied to $\tau_v$ handles them; full RANSAC is needed only when the segmentation is
  unreliable or for scans.
- **Narrow fillets.** A fillet can be one to three facets wide on a coarse export. Its
  vertices are still exact (a 16-vertex, 90° fillet strip was fitted to
  $3\times10^{-8}$ relative radius error), but recognition from facet normals has only
  a few samples.
- **Shared boundary vertices** lie exactly on both adjacent surfaces of a CAD
  tessellation, so they are valid samples for both fits.

## 7. Recommended approach

### 7.1 Initial implementation

1. **Sharp-edge partition** with the tessellation-aware classifier
   ([03 §7.3](03_mesh_preprocessing.md)); sharp edges are hard region boundaries.
2. **Smooth groups**: connected components over non-sharp edges; planar facets are
   grouped first (trimesh `facets`).
3. **Recognition per group** from facet normals: Gauss-map pattern and line-element
   (or slippage) null space, with Taubin-type normalisation, giving type hypotheses and
   initial axes, apexes and directions (Section 3.1).
4. **Fit while growing** inside each group, with type-specific fits to vertices
   ([05](05_surface_fitting.md)); split a group where the residual or normal deviation
   exceeds tolerance. Tangent-continuous chains (plane–fillet–plane, cylinder–cone)
   split here, not at stage 1.
5. **Refine and merge**: Lloyd iterations with hybrid proxies (plane, sphere, cylinder,
   cone, torus) that may not cross sharp edges; merge adjacent regions when a joint fit
   satisfies the merge test $\lvert E_{ij}-(E_i+E_j)\rvert<\varepsilon$ [Yan2012] or the
   tolerance acceptance of Section 5.
6. **Model selection** by the provisional rule of Section 5; unexplained regions become
   freeform candidates ([06](06_freeform_reconstruction.md)).
7. **Region adjacency graph** with boundary polylines and corner vertices for the
   B-Rep stage ([07](07_brep_reconstruction.md)).

This is deterministic and uses only NumPy, SciPy, trimesh and OpenCascade.

### 7.2 Alternatives

- Hierarchical fitting [Attene2006] as a first segmentation, with the user's tolerance
  as the stopping level.
- Lavoué's curvature clustering for dense FEA meshes, where vertex curvature is
  meaningful [Lavoue2005].
- Efficient RANSAC with MSAC scoring and local optimisation [Schnabel2007;
  TorrZisserman2000; Chum2003] for scans or when segmentation is unreliable.
- Hough voting in canonical pose [Raffo2022; Romanengo2023] for noisy segments (the
  reference implementation is GPL MATLAB; it would be re-implemented).
- Gmsh-style fixed-angle classification as a baseline in benchmarks.

### 7.3 Deferred

- Learned segmentation (ParSeNet, HPNet and successors): trained on point clouds, needs
  ML frameworks and GPUs, and its quality is the documented bottleneck of Point2CAD.
  To be reconsidered only if ReShape's own benchmarks show the classical pipeline
  failing on a class of inputs. See
  [10_algorithm_comparison.md](10_algorithm_comparison.md).
- Morse-based structure extraction for complex blend networks [Varady2007, acquisition
  request].

### 7.1 Phase 1B additions

- **Smooth-region splitting** without a dihedral angle: Benkő–Várady's direction, apex
  and axis filters, applied after the sharp-edge partition, evaluated on facet normals with
  tolerances from the chord model, not absolute values [BenkoVarady2004, P21].
- **Outlier-resistant refit** (optional): Mesh2Brep's loop (σ from inlier residuals,
  reject beyond 4σ, refit until stable) with a σ floor from the chord tolerance, because σ
  tends to 0 on exact CAD data and the loop can then mask a contaminated first fit
  (reviewer simulation) [Shen2025Mesh2Brep, P22].
- **Candidate generators** to test in E3: Gauss-map axis proposals and a set-cover
  selection with a weighted objective [LeDuan2017, P23]; do not adopt its tolerances
  (0.5 % of the diagonal, 20°) for exact tessellations.
- **Type order**: published orders differ (plane, sphere, cylinder, cone, torus
  [Marshall2001, P20]; plane, cylinder, cone, sphere, torus [BenkoVarady2004, P21]).
  ReShape orders the analytic types by parameter count, plane (3) < sphere (4) <
  cylinder (5) < cone (6) < torus (7), which is the order of P20, followed by extrusion and
  revolution surfaces and finally B-splines, and states the order in every report
  (provisional; E3).

## 8. Deformed meshes

For FEA-deformed input, sharp edges survive small strains, so stages 1–2 still work
[L1 §2.6]. When the undeformed mesh with the same connectivity is available, segment
the undeformed configuration and transfer labels by vertex index. Otherwise use
deformation-aware tolerances and freeform proxies in stages 4–6; the analytic
hypotheses then serve as *type hints* for Design Intent, not as accepted faces
([09](09_deformed_geometry_reconstruction.md)).

## 9. Open questions

1. No benchmark of CAD-face segmentation on tessellations with ground truth exists;
   ReShape must build one (see [12](12_benchmark_and_validation_strategy.md)).
2. Which cone/cylinder disambiguation works best on narrow patches (three remedies, never
   compared) [L2 §6, item 6].
3. Whether information criteria behave sensibly with systematic (chord, deformation)
   residuals [L2 §6, item 3].
4. All published thresholds ($g=100$–$300$, $t_{cyl}=10^{-6}$, 2–5 % of the bounding box)
   are heuristic and scale dependent [L2 §6, item 5]; ReShape derives its thresholds
   from the tolerance model instead.
5. Whether segmentation of deformed meshes should run on the reference or the deformed
   configuration when connectivity differs [L1 §6, item 8].

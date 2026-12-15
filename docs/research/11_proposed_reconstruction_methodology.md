# 11 — Proposed reconstruction methodology

This document assembles the selected methods ([10](10_algorithm_comparison.md)) into an
end-to-end methodology. It describes stages, intermediate representations, mathematical
transformations, dependencies, feedback loops, error propagation, tolerance management,
failure detection and recovery, and validation checkpoints. It deliberately does **not**
fix software architecture, class hierarchies or module structure; that is the next
phase's work.

The methodology is a hybrid. It takes the stage structure from Várady, Martin and Cox and
from Benkő, Martin and Várady [Varady1997; Benko2001], the mesh-native topology route from
Bénière et al. [Beniere2013], the fitting mathematics from Lukács et al. and the NIST
reference algorithms [Lukacs1998; Shakarji1998], recognition from line-element and
slippage analysis [Hofer2005; Gelfand2004], segmentation refinement from the variational
methods [Yan2012], constraints from Langbein et al. and Benkő et al. [Langbein2004SMI;
Benko2002], freeform fitting from the spline-fitting literature [L3], feature recovery from
zone graphs [Xu2021], and deformed-geometry handling from the CAD/CAE integration
literature [L6]. It adds ReShape's own tolerance model and experimental findings
([02 §9](02_mathematical_foundations.md)).

## 0. Three reconstruction modes (Phase 1B)

ReShape supports three modes, distinguished by their **inputs**. Phase 1 called them the
nominal pipeline plus scenario S1, scenario S2 and scenario S3; the S-labels remain in the
older text and map as follows.

| Mode | Inputs | Output | Phase 1 label | Main documents |
|---|---|---|---|---|
| **1. Mesh Reconstruction** | STL only (CAD export, scan, or deformed mesh) | B-Rep; editable parametric features where feasible | nominal pipeline; S1 for deformed input | §§1–3 below; 03–08; [09 §10.3](09_deformed_geometry_reconstruction.md) |
| **2. Reference-Assisted Reconstruction** | original CAD + deformed STL, no node correspondence | CAD with the reference topology and face identity, geometry fitted to the STL | S2 | [09 §10.2](09_deformed_geometry_reconstruction.md) |
| **3. CAD Morphing** | original CAD + FE nodal coordinates + displacement vectors | deformed CAD: analytic surfaces updated, or B-spline/NURBS faces morphed [Gaun2014, P25] | S3 | [09 §10.1](09_deformed_geometry_reconstruction.md) |

**Design Intent and As-Is are reconstruction *intents*, not modes.** Phase 1 called them
"modes"; from Phase 1B the word *mode* means Modes 1–3. Design Intent idealises
(constraints enforced, analytic types preferred, deformation removed and reported); As-Is
preserves the measured or computed geometry. Mode 1 supports both intents; Modes 2 and 3
are As-Is by nature, with an optional idealisation step that reports what it removes.

### 0.1 Shared infrastructure

All three modes use the same four layers; only the front end differs.

| Layer | Content | Used by |
|---|---|---|
| geometry kernel | OpenCascade through pythonocc: analytic and B-spline geometry, intersection, face building, sewing, healing, validity, STEP I/O ([13](13_technology_compatibility.md)) | 1, 2, 3 |
| surface fitting | analytic fits (closed-form starts, faithful and orthogonal-distance fits, [05](05_surface_fitting.md)); B-spline least squares, including the fixed-parameter control-point solve that is both the Mode 3 morph and the Mode 2 refinement ([06](06_freeform_reconstruction.md), [09 §10](09_deformed_geometry_reconstruction.md)) | 1, 2, 3 |
| tolerance management | input quantisation and vertex tolerance, chord and angle limits, reconstruction tolerance $\tau_{\text{rec}}$, kernel tolerances per entity ([02 §9](02_mathematical_foundations.md), §6 below) | 1, 2, 3 |
| validation | two-sided distances, lost deformation $\ell$ ([02 §9.5](02_mathematical_foundations.md)), edge gaps, normal-angle jumps, `BRepCheck` validity, volume/area/centroid against CAx-IF thresholds ([12](12_benchmark_and_validation_strategy.md)) | 1, 2, 3 |

Mode-specific front ends: segmentation, recognition and topology reconstruction (Mode 1);
registration and face-label transfer (Mode 2); node-to-face association and displacement
interpolation (Mode 3).

### 0.2 Hot-to-cold and cold-to-hot

*Cold* is the unloaded manufacturing geometry, *hot* the geometry under operating loads
(temperature, rotation, pressure). An FE analysis of an unloaded body with geometry $A$
gives displacements $\mathbf u^A$; a point $\mathbf X$ of $A$ moves to
$\mathbf X+\mathbf u^A(\mathbf X)$.

- **Cold-to-hot** (forward): the CAD is the cold geometry and the field was computed on it.
  Mode 3 applies $\mathbf x=\mathbf X+\mathbf u^{\text{cold}}(\mathbf X)$; this is a purely
  geometric problem. Mode 2 is used when only a hot mesh is available.
- **Hot-to-cold** (inverse): the CAD is the hot design and the cold geometry
  $\mathbf X^*$ must satisfy $\mathbf X^*+\mathbf u^{\mathbf X^*}(\mathbf X^*)=\mathbf x_{\text{hot}}$.
  The field depends on the unknown cold geometry (stiffness, centrifugal load, temperature
  field, contact, material nonlinearity), so this is an **inverse thermo-mechanical
  problem**, not a geometric one.

**Geometric reconstruction is not inverse analysis.** ReShape morphs geometry with a field
it is given; it does not solve the inverse problem. Three cases must be kept apart:

| Field supplied to Mode 3 | What ReShape does | Correct? |
|---|---|---|
| forward field computed on the cold geometry (cold-to-hot) | morph cold CAD to hot | yes |
| converged inverse field from the CAE side (iterative hot-to-cold loop [Holder2020, abstract only, via L6]; solver-based inverse solving [Ansys documentation, via L6]), i.e. hot nodes with displacements to their cold positions | morph hot CAD to cold; this is Gaun's use case [Gaun2014, P25 §1] | yes, as accurate as the CAE solution |
| field from analysing the hot shape as if it were unloaded, reversed ($\mathbf X\approx\mathbf x_{\text{hot}}-\mathbf u^{\text{hot}}$) | can morph it, but **must flag it** as a first-order approximation | not in general |

The naive reversal ignores that the field must be evaluated on the cold geometry. In closed-form
idealisations ([support/hot_to_cold_inversion_report.md](support/hot_to_cold_inversion_report.md);
titanium, 300 mm ring at 400 K and 1000 rad/s, blade-like untwist) its error is
$4.2\times10^{-3}$ mm for free thermal expansion ($\varepsilon^2R/(1+\varepsilon)$),
$1.1\times10^{-2}$ mm for the rotating ring, $3.1\times10^{-2}$ mm for both combined, and
0.03, 0.12 and 0.76 mm for an untwist of 1°, 2° and 5° at 100 mm from the axis (second
order in the angle). A fixed-point loop $\mathbf X_{k+1}=\mathbf x_{\text{hot}}-\mathbf
u^{\mathbf X_k}(\mathbf X_k)$ with one analysis per iteration reaches $10^{-9}$ mm in 4–6
analyses there; in real parts it needs a re-analysis each time, which only the CAE side can
do. ReShape can serve as the geometry-update step inside such a loop (one Mode 3 morph per
iteration), and it can invert a *given* map geometrically
($\mathbf X=\mathbf x-\mathbf u(\mathbf X)$, convergent when the displacement gradient is
small), but neither replaces the re-analysis. Each Mode 3 run therefore records the
direction and the semantics of its field (forward, converged inverse, or naive reversal).

### 0.3 Phase 2 adjustments

Phase 2 ([20 §11](20_phase2_experiments.md)) changes this methodology in six places: (1) sharp
edges by a dihedral threshold derived from the tessellation's angular resolution plus run rules
for shallow kinks, tangent boundaries by fitting; (2) surface-type selection requires facet
normals or interior evidence (vertex sets of kernel cylinders fit spheres exactly); (3) fit
data are centred and scaled before fitting; (4) a torus is accepted only when $s>16\tau/L^2$;
(5) 1-facet fillets use the tangent-contact estimator; (6) Mode 3 uses joint edge coupling with
control-net smoothing and converts analytic faces by default (superseded in Phase 3, §0.4). Assembling a valid B-Rep after
morphing succeeded in 8 of 24 cases and is a Phase 3 risk. ReShape performs no FEM, thermal,
structural or inverse analysis; Mode 3 applies externally computed nodal displacements (Node ID,
X, Y, Z, UX, UY, UZ) with the same geometric algorithm for hot-to-cold and cold-to-hot, and never
reverses displacement vectors.

### 0.4 Phase 3 adjustments (architecture)

The Phase 3 architecture ([../architecture/00_index.md](../architecture/00_index.md)) changes
three points of this methodology. The rest stands.

1. **Mode 3 analytic faces.** They are no longer converted by default. A face keeps its
   analytic type when a free refit meets half the accuracy target on dense samples and its
   edges stay consistent; otherwise it is morphed as a B-spline (ADR-008).
2. **B-Rep after morphing.** It is produced by a topology-preserving geometry update of the
   reference: one 3D curve per shared edge, pcurves kept or re-derived, measured tolerances. It
   is no longer produced by face rebuild and sewing. A Phase 3 probe gave valid closed solids
   with the reference topology in 24/24 E8 test cases (E8: 8/24). Strict success including
   self-interference was 15/24, an open risk ([../architecture/06_brep_reconstruction_strategy.md](../architecture/06_brep_reconstruction_strategy.md)).
3. **Stage 2.** It labels only sharp edges. Tangent boundaries are placed where competing fits
   meet, and tangent edges are constructed from a joint tangency fit
   ([../architecture/04_pipelines.md](../architecture/04_pipelines.md) §2.2).

## 1. Inputs

| Input | Required | Use |
|---|---|---|
| triangle mesh (STL; binary or ASCII) | yes | the geometry |
| mode (1, 2 or 3; §0) and intent (Design Intent or As-Is) | yes | selects the front end, constraint enforcement, model selection and outputs |
| units and model scale | recommended | tolerances |
| exporter tessellation settings (linear, angular deflection) | optional | edge classification bounds; otherwise estimated from the mesh |
| As-Is reconstruction accuracy $\tau_{\text{rec}}$ (or smallest deformation $A_{\min}$ to preserve and its relative accuracy $\eta$) | As-Is | acceptance $e_{\max}\le\tau_{\text{rec}}\le\eta A_{\min}$ ([02 §9.5](02_mathematical_foundations.md)) |
| original CAD (STEP) | Modes 2 and 3 | topology, face identity, nominal features |
| FE nodal coordinates and displacement vectors, with their direction and semantics (forward, converged inverse, naive reversal; §0.2) | Mode 3 | exact correspondence |
| FE face or entity IDs | optional | free segmentation |

## 2. Overview

```mermaid
flowchart TD
    IN[Mesh + mode + optional nominal data] --> PRE[1. Preprocess: weld, topology, validity, statistics]
    PRE --> EDGE[2. Edge classification: sharp / smooth / tangent / undecided]
    EDGE --> SEG[3. Segment and recognise: smooth groups, type hypotheses, fit-while-grow, refine, merge]
    SEG --> FIT[4. Fit: analytic, swept, freeform]
    FIT -->|split / merge requests| SEG
    FIT --> CON{Design Intent?}
    CON -->|yes| REG[5a. Detect and enforce accepted relations]
    CON -->|no| REP[5b. Detect and report relations only]
    REG --> TOP[6. Topology from region adjacency; edges and vertices]
    REP --> TOP
    TOP -->|inconsistent complex| SEG
    TOP --> BREP[7. Build faces, shell, solid; heal; validate]
    BREP -->|invalid| TOP
    BREP --> MODE{Design Intent?}
    MODE -->|yes| FEAT[8. Features: defeature, zone-graph search, sketches, patterns; verify by replay]
    MODE -->|no| OUT2[As-Is B-Rep + deviation report]
    FEAT --> OUT1[B-Rep STEP + neutral feature script + report]
    NOM[Original CAD + FE field or deformed STL] -.->|Mode 3: CAD morphing| BREP
    NOM -.->|Mode 2: registration, then morph and refit| BREP
```

Modes 2 and 3 (Phase 1 scenarios S2 and S3) bypass segmentation and topology
reconstruction: the original B-Rep supplies them, and only geometry is updated ([09 §10](09_deformed_geometry_reconstruction.md)).

## 3. Stages

### Stage 1 — Preprocessing ([03](03_mesh_preprocessing.md))

| | |
|---|---|
| input | triangle soup |
| transformations | exact-duplicate welding, then float32-scaled welding that never collapses short edges; edge–face incidence; orientation by breadth-first propagation; component split |
| output representation | **indexed mesh** with adjacency, facet normals and areas, per-edge dihedral angles, flags (non-manifold, boundary, degenerate, sliver) |
| statistics recorded | coordinate magnitude → quantisation level; edge-length range; dihedral histogram; triangle aspect distribution |
| nature | deterministic |
| failure detection | non-manifold edges, inconsistent orientation, open boundaries |
| recovery | split at non-manifold elements; reconstruct open meshes as shells; report |

No smoothing, remeshing or decimation.

### Stage 2 — Edge classification ([03 §7](03_mesh_preprocessing.md))

| | |
|---|---|
| transformation | per-edge signed dihedral angle and centroid separation; estimated angular resolution $\hat\theta$; run and Gauss-map-circle tests; θ/2 tangent signature |
| output | edge labels: sharp, smooth-tessellation, tangent-boundary candidate, undecided |
| nature | deterministic, with heuristic thresholds derived from the mesh |
| failure detection | bimodality of the dihedral histogram absent (very coarse or very noisy meshes) |
| recovery | fall back to conservative labels (only clearly sharp edges are hard boundaries); undecided edges resolved in Stage 3 |

### Stage 3 — Segmentation and recognition ([04](04_segmentation_and_recognition.md))

| | |
|---|---|
| transformation | components over non-sharp edges (smooth groups); recognition by Gauss-map pattern and Taubin-normalised line-element / slippage null space; fit-while-grow with type-specific vertex fits; Lloyd refinement that may not cross sharp edges; merge by joint-fit test |
| output representation | **regions** (triangle sets) with type hypotheses, initial parameters and conditioning; **region adjacency graph** with boundary chains |
| nature | deterministic, with heuristic decisions (seeds, split and merge tests) |
| failure detection | residuals above tolerance after refinement; regions below a minimum support; ambiguous types (close criteria) |
| recovery | split; merge; mark as freeform candidate; record ambiguity for the report |

With FE entity IDs or a nominal model (S2/S3), this stage is replaced by label transfer.

### Stage 4 — Fitting ([05](05_surface_fitting.md), [06](06_freeform_reconstruction.md))

| | |
|---|---|
| analytic | reduced direct fits for initial values (Pratt sphere is the global optimum of the faithful objective); faithful-parametrisation hypothesis fits; orthogonal-distance refinement; robust loss scaled by $\tau_v$ |
| swept | direction or axis from normals; profile by simultaneous line-arc fit under tangency; B-spline profile fallback |
| freeform | boundary curves first; mean-value parametrisation; regularised least squares; parameter correction; knot insertion with two-sided stopping; cubic, degree fixed |
| model selection | CAD exports: simplest type within $\tau_v$ and facet check; imperfect data: G-MDL (Design Intent) or G-AIC with the deformation bound (As-Is) |
| output representation | **fitted surface per region** with residual statistics, conditioning and type decision |
| nature | numerical optimisation; deterministic |
| failure detection | non-convergence; ill-conditioning; residual pattern indicating two surfaces; facet check violations |
| recovery | restart from alternative initial values; send split request back to Stage 3; downgrade to freeform |

**Feedback loop 4 → 3.** Fitting is the arbiter of segmentation: a region whose residual is
bimodal along a line is split there; adjacent regions whose joint fit passes are merged. The
loop runs until no split or merge is accepted (bounded number of passes).

### Stage 5 — Relations and constraints ([05 §5](05_surface_fitting.md))

| | |
|---|---|
| transformation | detection of parallel, perpendicular, coaxial, concentric, coplanar, tangent, equal-radius, symmetry and pattern relations by clustering with consistent tolerances; priority order |
| Design Intent | enforcement by sequential prioritised elimination; **each constraint accepted only if the residual increase and maximum vertex change stay within the tolerance model**; contradictions reported |
| As-Is | detection and reporting only; tangency enforced only where faces are analytic within the bound |
| output | **constrained parameter set** and a relation list with tolerance intervals |
| nature | optimisation with heuristic detection |
| failure detection | rejected constraints; contradictions |
| recovery | keep the unconstrained fit; report |

### Stage 6 — Topology ([07](07_brep_reconstruction.md))

| | |
|---|---|
| transformation | boundary chains between regions → edges; chain ends at vertices with three or more regions → vertices; loops per region; ComplexGen identities checked; sharp edges by exact intersection with the branch nearest the chain; smooth edges from constrained fits, profiles, rolling-ball construction or polyline fits; vertices by three-surface Newton |
| output representation | **topological complex** with edge and vertex geometry and measured tolerances |
| nature | deterministic combinatorics; numerical intersection |
| failure detection | identity violations; intersection branch farther than tolerance from the chain; vertex residual above tolerance; valence ≥ 4 mismatches |
| recovery | small ILP to repair labels or send back to Stage 3; short-edge insertion after ordering intersections; constructive edge instead of intersection |

**Feedback loop 6 → 3.** Topological inconsistency is treated as a segmentation error first.

### Stage 7 — B-Rep construction and validation ([07](07_brep_reconstruction.md))

| | |
|---|---|
| transformation | edges built once and shared; explicit pcurves; faces from surface and wires; seams and natural bounds; shell; solid; orientation |
| output | **B-Rep solid** (or shell for open input) |
| nature | deterministic kernel operations |
| failure detection | `BRepCheck_Analyzer`, free edges, `BOPAlgo_CheckerSI`, volume and area against the mesh, per-face deviation |
| recovery | heal (`ShapeFix_*`) within measured tolerances; sew at the maximum measured tolerance; `BOPAlgo_MakerVolume` route; last resort: faceted local face with the same boundary edges, flagged |

**Feedback loop 7 → 6.** An invalid face sends its edges back for reconstruction.

### Stage 8 — Features (Design Intent only; [08](08_parametric_feature_reconstruction.md))

| | |
|---|---|
| transformation | blend and chamfer identification and suppression; datum clustering; zone-graph sketch-extrude search; revolves; sketches by sectioning with constraint inference; holes, slots, pockets; patterns and symmetry; fillets re-applied |
| output | **neutral feature script** with datums, constrained sketches and features, and tolerance intervals |
| nature | combinatorial search with heuristic scoring |
| failure detection | replay of the script does not reproduce the B-Rep |
| recovery | keep the B-Rep; emit only the verified part of the tree; unrecognised faces as imported geometry |

### Stage 9 — Output and report

| Mode | Outputs |
|---|---|
| Design Intent | STEP AP242 B-Rep; neutral feature script; per-face deviation between the idealised model and the mesh; relation list; rejected-constraint list |
| As-Is | STEP AP242 B-Rep with analytic and freeform faces; per-face deviation statistics; detected (not enforced) relations; for deformed input with nominal data, per-face deviation from the nominal model |
| always | validity report: closed solid, free edges, self-intersections, volume/area/centroid against CAx-IF thresholds, two-sided distance to the input, edge gaps, G1 angles across tangent edges, run times |

## 4. Two intents, partially shared (Mode 1)

| Stage | Shared | Design Intent | As-Is |
|---|---|---|---|
| 1–3 | yes | — | deformation-aware tolerances when $A_{\min}$ is given |
| 4 | fitting machinery shared | model selection favours simpler types (G-MDL) | analytic only if the free fit reproduces the deformed geometry within $\tau_{\text{rec}}$, otherwise freeform |
| 5 | detection shared | enforce accepted constraints | report only |
| 6–7 | yes | — | edges between freeform faces from shared boundary curves |
| 8 | — | full | none (nominal tree carried as reference in S2/S3) |
| 9 | report shared | idealisation deviation | fidelity deviation |

## 5. Deterministic, heuristic and optimisation steps

| Kind | Steps |
|---|---|
| deterministic, closed form | welding, adjacency, orientation, dihedral angles, eigen-analyses, Pratt / SVD fits, exact intersections, pcurves on analytic surfaces, kernel construction, validity checks |
| numerical optimisation | nonlinear fits, constrained fits, B-spline least squares, parameter correction, vertex Newton solves, S3 control-point displacements, registration |
| heuristic decisions | angular-resolution estimate and edge labels, region seeds and split/merge tests, model selection thresholds, constraint priorities, feature search scoring |

Every heuristic decision is logged with the quantity that drove it, so results remain
explainable.

## 6. Error propagation and tolerance management

```mermaid
flowchart LR
    Q[Quantisation of input<br/>2^-24 |x|] --> TV[Vertex tolerance tau_v]
    E[Exporter chord / angle limits] --> TH[Angular resolution theta-hat]
    D[As-Is: tau_rec or eta x A_min] --> TA[As-Is: free-fit error e_max <= tau_rec]
    TV --> F[Fit acceptance + facet check]
    TA --> F
    TH --> S[Edge classification]
    F --> K[Kernel tolerances per entity<br/>from measured deviations]
    K --> V[Validity + deviation report]
```

Propagation rules:

1. **Upstream errors are re-measured, not accumulated.** Every stage measures its own
   output against the *input mesh* (vertex residuals, edge-to-chain distances), so an error
   introduced early is visible at every later checkpoint instead of compounding silently.
2. **Segmentation errors** propagate into fits (wrong residual pattern), topology (identity
   violations) and B-Rep validity. They are caught by the fit residual test and the complex
   identities, and corrected by the feedback loops.
3. **Fit errors** propagate into edges (intersection curves move with the surfaces). Sharp
   edges are well conditioned (transversal intersections), smooth edges are not and are
   therefore constructed rather than intersected.
4. **Constraint enforcement** changes geometry deliberately; it is bounded per constraint by
   the acceptance test and reported.
5. **Kernel tolerances** are set per entity from measured deviations, never from a global
   guess, bounded below by kernel precision and above by the tolerance model.

## 7. Recovery strategy summary

| Symptom | Likely cause | Response |
|---|---|---|
| bimodal residual in a region | two faces merged | split along the residual boundary (→ Stage 3) |
| two adjacent regions fit one surface | over-segmentation | merge |
| no type fits a region | freeform face, or segmentation error | freeform fit; if its residual pattern is structured, re-segment |
| ill-conditioned fit | small or narrow patch | simpler type within tolerance; otherwise borrow parameters from relations (e.g. tangency to neighbours) |
| complex identity violated | segmentation error | ILP repair or re-segmentation |
| intersection branch far from chain | wrong surface or near-tangent pair | constructive edge |
| vertex gap above tolerance | valence ≥ 4 or noise | ordered intersections + short edge; flag for constrained refit |
| invalid face or shell | pcurves, tolerances, seams | healing within measured tolerances; sewing; MakerVolume |
| feature replay mismatch | wrong history | keep the B-Rep; emit only the verified part of the tree |

## 8. Validation checkpoints

As listed in [12 §7](12_benchmark_and_validation_strategy.md): after preprocessing,
segmentation, fitting, topology, B-Rep construction, feature replay, and (As-Is) against the
deformed mesh.

## 9. Assumptions and their status

| Assumption | Status | Where tested |
|---|---|---|
| CAD-exported STL vertices lie on the exact surface | verified for OpenCascade tessellations; to verify for other exporters (ABC) | 02 §9.2; 12 |
| FE node positions are exact for the discretised deformed model | assumption | 09; 12 (SimJEB) |
| the tessellation-aware edge classifier separates sharp from smooth edges | proposal | 03 §7.3; 12 |
| model selection by vertex tolerance is sharp on CAD exports | follows from vertex exactness; to validate | 04 §5; 12 |
| a free analytic fit with reconstruction error $\le\tau_{\text{rec}}$ loses at most $\tau_{\text{rec}}$ of normal deformation | first-order identity, confirmed for nine cylinder deformation modes; to confirm for other surface types and for SimJEB fields | 02 §9.5; 09 §6 |
| topology of deformed parts equals the nominal topology (S2/S3) | literature assumption [Louhichi2015]; contact-induced changes untreated | 09 |

## 10. What this methodology does not decide

- Software architecture, data structures and module boundaries (next phase).
- Numeric default values for thresholds beyond those derived in 02 §9 (benchmark phase).
- Whether optional dependencies (`rtree`, `planegcs`) are adopted (architecture phase;
  [13 §6.2](13_technology_compatibility.md)).
- The GUI and the NX and CATIA adapters (later phases).

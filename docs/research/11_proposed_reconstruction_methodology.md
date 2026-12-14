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

## 1. Inputs

| Input | Required | Use |
|---|---|---|
| triangle mesh (STL; binary or ASCII) | yes | the geometry |
| reconstruction mode: Design Intent or As-Is | yes | selects constraint enforcement, model selection and outputs |
| units and model scale | recommended | tolerances |
| exporter tessellation settings (linear, angular deflection) | optional | edge classification bounds; otherwise estimated from the mesh |
| As-Is tolerance and smallest deformation amplitude to preserve, $A_{\min}$ | As-Is | acceptance bound $\tau<\rho_mA_{\min}$ |
| nominal CAD (STEP) | optional (S2, S3) | topology, face identity, nominal features |
| undeformed mesh and nodal displacement field | optional (S3) | exact correspondence |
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
    NOM[Nominal CAD + displacement field] -.->|S3: material-coordinate refit| BREP
    NOM -.->|S2: registration then S3| BREP
```

Scenarios S2 and S3 bypass segmentation and topology reconstruction: the nominal B-Rep
supplies them, and only geometry is updated ([09 §10](09_deformed_geometry_reconstruction.md)).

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

## 4. Two modes, partially shared

| Stage | Shared | Design Intent | As-Is |
|---|---|---|---|
| 1–3 | yes | — | deformation-aware tolerances when $A_{\min}$ is given |
| 4 | fitting machinery shared | model selection favours simpler types (G-MDL) | analytic only within $\tau<\rho_mA_{\min}$, otherwise freeform |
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
    D[As-Is: A_min, rho_m] --> TA[As-Is bound tau < rho_m A_min]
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
| the As-Is analytic bound $\tau<\rho_mA_{\min}$ protects deformation | derived from one cylinder experiment; to generalise | 02 §9.5; 09 §6 |
| topology of deformed parts equals the nominal topology (S2/S3) | literature assumption [Louhichi2015]; contact-induced changes untreated | 09 |

## 10. What this methodology does not decide

- Software architecture, data structures and module boundaries (next phase).
- Numeric default values for thresholds beyond those derived in 02 §9 (benchmark phase).
- Whether optional dependencies (`rtree`, `planegcs`) are adopted (architecture phase;
  [13 §6.2](13_technology_compatibility.md)).
- The GUI and the NX and CATIA adapters (later phases).

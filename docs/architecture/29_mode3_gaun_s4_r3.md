# 29. Mode 3 rebuilt on Gaun et al. (2014); S4 certification; R3 closed

Status (2026-12-19), branch Development. Mode 3 (CAD + FE displacements) and the morph inside
Mode 2 now follow Gaun, Bestle and Huppertz (2014), *Hot-to-cold CAD geometry transformation of
aero engine parts based on B-spline morphing* (GT2014-26683; our review: `docs/research/papers/
P25_gaun2014.md`). The accuracy verdict is Gaun's Eq. (21). Validation has its own time budget
and is reported apart from reconstruction. S4 has exact local motion bounds. The R3 labelling
segmentation did not reach its bar and is not merged; Mode 1 keeps the 1.3 segmentation with
R4 and R5. Rows: `data/benchmarks/experiments/phase5/` (Mode 3), `phase6/` (Mode 2),
`nx/` (NX); summaries in `benchmarks/manifests/`.

## 1. Why: the previous Mode 3 on SimJEB (32 cases, 0.05 mm)

9 successes. By what decided the other 23 (`p5_r7b_*`):

| decided by | cases | what it was |
|---|---|---|
| time budget (600 s) | 9 | 7 had finished the morph and ran out in validation or export; with 1 h, 148 and 560 succeed |
| S4 inconclusive, all else passing | 3 | 22, 55, 417: accurate to 0.014-0.022 mm; no witness was ever found |
| "accuracy" | 4 | the fixed-(u, v) nodal misfit, which counts tangential sliding and the node's offset from the CAD |
| S6 edge tolerance | 6 | every worst edge between two morphed B-spline faces (soft G0 rows of weight 10) |
| S1/S2/S3 | 4 | 630: the reference itself is open (2 free edges); 9: NurbsConvert left a 29 mm tolerance; 248: an edge curve of 2.5e7 mm; 121: self-intersecting trimming wires |

The exact distance of every displaced node to the result (old method, 15 cases measured before
the diagnostics were stopped) was within 0.05 mm on 12 of 15; the exceptions were 169 (0.063 mm),
248 (0.156) and 348 (0.071). The old acceptance metric, not the geometry, failed most of the
"accuracy" cases, and validation time and inconclusive checks failed most of the rest.

## 2. Gaun (2014) and Mode 3, step by step

| step | Gaun 2014 | Mode 3 now | deviation and why |
|---|---|---|---|
| geometry | native B-spline faces; degree, knots and net kept (Sec. 1) | converted copy of every face; native B-splines keep degree, knots and net | analytic faces are converted (planes are bilinear): Gaun treats none |
| node projection | closest point once, Eq. (4), (27) | exact projection onto the trimmed faces; every edge foot recorded | edge nodes found exactly instead of a parameter band (Eq. 33) |
| displacement transfer | at the foot point, Eq. (5), (28) | the same | none |
| vertices | end control points = end-node displacements, Eq. (10) | the node on the vertex; else the local affine field (reported) | a coarse FE mesh may have no node on a vertex |
| edge curves | the edge's own curve morphed, TSVD, Eqs. (6)-(20) | the same, ends as equations (a trimmed curve may extend past the vertex) | refinement only where Eq. (21) on the curve exceeds the fitting budget (a converted line cannot bend) |
| faces | edges first, inner poles from the data with the edge poles on the right side, Eq. (38) | each face: data fitted subject to every boundary point within half the edge share of the target (least squares with an inequality constraint, solved through its Lagrangian; the lexicographic limit is Eq. 38) | on a trimming curve the boundary fixes only the trace of the surface along it, not whole poles (measured: fixing "edge control points" moved SimJEB 9 face 279 by 0.3 mm) |
| artificial nodes | centres of empty knot patches, barycentric interpolation, Sec. 4 | Greville points of every pole no data point sees with half its basis peak; values interpolated (Delaunay in (u, v)) or the local affine field; every pole starts from that field (prior) | a patch with one node at its far edge is not empty but leaves a pole undetermined (SimJEB 248: 27.75 mm on a 0.74 mm edge) |
| truncation | TSVD, sigma_1 (s-1) FLT_EPSILON, Eq. (20) | the same rule (FLT_EPSILON = 2^-23), within which the data stage keeps the smallest rank whose RMS is within half the fitting budget | a 6-row edge system with condition 7e5 was not truncated by Gaun's rule (SimJEB 121: 1.2 m) |
| refinement | none (small deformation, rich hot net) | only where Eq. (21) or the boundary residual exceeds its budget, one direction at a time, kept only if it lowers the error | refining both directions of a cone sampled on rulings made it oscillate (0.038 mm held out) |
| domain | the face's surface | a face whose trimming curves leave its B-spline box is morphed on an exactly extended box | OCC extrapolates the surface there; the displacement of a refined boundary span exploded (248: 2.3e5 mm edge tolerance) |
| G1 | second control row corrected to the averaged normal, Eqs. (63)-(75) | the same correction on both faces, kept only if its largest pole move (a bound of the surface move) is within the fitting budget | one-sided halves the angle (P25); on trimmed faces the correction is often ill-conditioned (248 face 33: 1.3e10 mm) and is then rejected; normal jumps are reported |
| smoothing | none | none (the previous solver's second-difference rows are removed) | none |
| accuracy | distance of displaced foot points to the morphed surface, Eq. (21), fitting nodes | Eq. (21) on the B-Rep, exact maximum, training and held-out nodes; judged | held-out nodes added; FE-node distance and fixed-parameter residual reported only |
| validity | visual check in NX | S1-S6, STEP round trip, S4 relative to the reference | a B-Rep deliverable needs them; not relaxed |

Removed: the joint penalty solve (soft G0/G1 rows), smoothing, refinement to 4 nodes per pole,
the VS4 neighbour re-solve and repeated global solves (a kept analytic face reverts once from
its morphed edges; a later revert re-solves only its neighbours). Options `smoothing`,
`coupling_weight_g0/g1` and `nodes_per_pole` are gone.

## 3. Defects found and fixed on the way

- NurbsConvert copy (SimJEB 9): pcurves on periodic faces were not repaired; they are now
  (unwrapped along the edge), and the vertices of a repaired edge take their measured need.
- Exploding edges and faces (121, 248, 9): artificial samples by pole coverage, the bounded G1
  correction, exact domain extension, the data-stage discrepancy rule, the constrained face
  solve (section 2). Edges between morphed faces now meet within the boundary budget on all
  five cases checked (zero edge-tolerance excess).
- Speed: the morph of SimJEB 169 took 110 s (300 s loaded); 7-30 s now. The accuracy measure
  bounds every node (Newton foot on the morphed patch, the refit foot on kept faces, when inside
  the trimmed face) so the exact maximum projects only the nodes that can matter.

## 4. Validation: time budget, order, S4

- Accuracy is measured first; the geometry is written as `unverified_result.brep` with a
  provisional report before S1-S6. `--validation-timeout-s` (Execution) separates the validation
  budget from the reconstruction budget; a validation stopped by it is INCONCLUSIVE
  (`RESOURCE.VALIDATION_BUDGET`), keeps the measured accuracy and the unverified geometry, and
  marks the unreached checks `not_evaluated`. Reports carry `runtime.reconstruction_s` and
  `runtime.validation_s`.
- S4 (merged from `s4-certify`): motion bounds on Bezier cells instead of whole faces, exact
  3D Lipschitz bounds (poles and apexes divided out), exact stages before the sampled fallback, a
  witness search. A soundness bug of the existing code was fixed: the convex hull of nearly
  degenerate point sets dropped extreme points and halved the pair bound, so two walls pushed
  through each other were judged clear. Declined: counting a region whose injectivity is merely
  unproven in the reference as a reference contact (absence of a proof is not evidence of a
  reference defect). On six replayed cases S4 time fell up to 50 % and no verdict changed.
- STEP round trip (found in the first final run, 0.10 mm, dev split): 9 of 23 runs failed only
  on the round trip's topology comparison, most with Eq. (21) within the target. The STEP reader
  adds degenerate edges where a morphed B-spline face collapses to a pole (it closes the
  parameter gap there: SimJEB 166 gains 9, 479 gains 4, 417 one); they carry no geometry, the
  solid is the same. The order-independent comparison after an exchange format (S5 on the
  re-imported shape, the round trip's counts) now leaves degenerate edges out and records how
  many each side has; every edge with geometry, face, wire and vertex is compared as before, and
  S1-S4, the vertex, volume and area checks of the re-imported shape are unchanged. SimJEB 446
  still fails it (a face's wires differ after the import): a real difference stays a failure.

## 5. Results

(filled from the final runs, section 5 of the delivery)

## 6. R3 (fit-driven labelling) closed; Fusion 360 study

Three rounds on `r3-labelling` (curvature-continuity cue, identifiability of exact fits, R5's
section route) did not reach the bar: NASA vanes far below 1.3 (coarse 0.04-0.67), FE 148 and
the combustor meshes over 600 s, and a regression at 0.10 mm (ABC/Fusion fine 0.959 -> 0.919).
It improved ABC/Fusion/SimJEB at 0.05 mm and the synthetic coarse set (0.988). Not merged; the
branch is kept. The Fusion 360 study (`docs/research/30_fusion360_mesh_to_cad.md`) finds no
documented automatic choice between analytic tiles and one freeform surface; its actionable
items for a future round are a merge move for approximation labels, constrained identifiability
and knot removal on the blade loft.

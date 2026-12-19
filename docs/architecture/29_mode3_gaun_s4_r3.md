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
- S4 witness search (found in the final runs, Mode 2 aerofoils): a verified witness needs both
  points farther than the band from the shared boundary of two adjacent faces and clear of every
  edge. Both distances were taken to the *vertices* of the edge's sag-bounded polyline, which on
  a gently curved or straight edge lie tenths of a millimetre apart (two on a straight edge). A
  point on the trailing edge, where the two faces simply meet (exact distance to the edge
  0.0000 mm), was 0.11 mm from every vertex and was reported as a crossing beyond the 0.05 mm
  band. The distances are now to the polyline's segments, as the rule (tolerance plus sag)
  assumes (`dc3cc0d`, regression test on a box edge). The sampled fallback was not affected (its
  edge samples are a quarter of the sample spacing apart, inside its margin).

## 5. Results

Final runs, 2026-12-19, from a clean export of `72b9a37`. Mode 3: SimJEB, 27 dev and 5 val
cases, 600 s per case. Mode 2: the 53 dev and val cases. The 14 runs whose S4 verdict came from
the witness search were re-run with the fix (`dc3cc0d`): Mode 3 220 and 270 at both targets,
473 and 121 at 0.05 mm, and the four aerofoil cases of Mode 2 at both targets. Their rows replace
the first ones. Manifest: `benchmarks/manifests/p5_p6_release_1_4.json`, with per case the
status, result class, deciding criterion, Eq. (21), S4, round trip, runtimes and commit. Mode 2
also has `p6_mode2_devval_{coarse,standard}_v17.json`, plus the `_v18` files for the re-runs.

**Mode 3** (32 cases)

| target | success | with warnings | inconclusive | failed | Eq. (21) within target | median reconstruction / validation |
|---|---|---|---|---|---|---|
| 0.10 mm | 7 | 1 | 15 | 9 | 20 of 30 measured | 137 s / 153 s |
| 0.05 mm | 4 | 1 | 16 | 11 | 10 of 30 measured | 118 s / 146 s |

At 0.10 mm the val split scores 1 success, 1 with warnings and 3 inconclusive.

- With warnings: 121 at 0.10 mm (Eq. 21 0.103 mm, local deviation; every check passes) and 337
  at 0.05 mm (0.118 mm, local).
- Inconclusive at 0.10 mm (15):
  - S4 left pairs open (9: 55, 183, 248, 275, 345, 417, 459, 515, 518).
  - The STEP round trip's S4 on the re-imported shape was inconclusive while every check on the
    result passed (4: 9, 166, 290, 479). The re-imported shape has no correspondence with the
    reference, so it gets only the sampled check.
  - The validation budget ran out (2: 466, and 560, which is within target).
- Failed at 0.10 mm (9):
  - Self-intersection (220, 473; Eq. 21 0.85 and 0.16 mm). Their witnesses are non-adjacent
    faces crossing to 1e-13 mm (220, unchanged after its re-run) and a self-overlapping face
    (473, found by another stage).
  - Entity tolerance above target (268, 576), invalid solid (270).
  - STEP round trip (148, 446). 446 is a wire difference. 148 is the round trip judging S4 in
    absolute terms: the reference has a face contact of its own (F260/F381, distance 0), which
    S4 on the result excludes. That contact is the likely cause, but the round trip does not
    record its pair.
  - Time limit (394, and 630, whose reference is open).
- Eq. (21) is within the target on 13 of the 24 cases that are not successes at 0.10 mm. Most
  of those are delivered as unverified geometry, not as wrong geometry.

**Mode 3 depends on the target in a way it should not (open).** At 0.05 mm the morph refines
more faces and halves the edge budget, yet the training Eq. (21) of several cases gets worse
than at 0.10 mm:

| case | Eq. (21) at 0.10 mm | at 0.05 mm | faces refined | edges refined |
|---|---|---|---|---|
| 148 | 0.058 | 0.713 | 32 -> 51 | 18 -> 28 |
| 55 | 0.182 | 1.096 | 21 -> 30 | 8 -> 16 |
| 446 | 0.099 | 0.447 | 8 -> 21 | 2 -> 13 |
| 22 | 0.035 | 0.420 (held out; training 0.025) | 22 -> 26 | 10 -> 19 |
| 560 | 0.038 | 0.346 | 15 -> 17 | 1 -> 11 |
| 166, 479, 515 | 0.059, 0.072, 0.127 | 0.216, 0.217, 0.273 | | |

The edge curves meet their tighter budget (edge Eq. 21 0.049 -> 0.024 mm) and the boundary
residuals stay the same, so the loss is in the face interiors under the tighter boundary
constraint and the extra refinement.

**Cause and fix (`780f9f4`, after these runs).** In every case of the table, the worst face is
one whose net cannot follow its boundary within the boundary budget. The face solve (`lsqi`)
raised the boundary multiplier tenfold until the boundary held, up to 1e12. With the budget out
of reach, it ran to the cap. There, the net is spent on a boundary it misses anyway, the data are
left over, and the relative truncation also cuts data directions. At 0.05 mm the boundary
budget halves and more faces reach the cap; the same happens at 0.10 mm on 55, 446, 479 and 515.
Now, when no multiplier meets the boundary budget, the solve keeps the multiplier tried whose
worst error in units of its budget, `max(data / fit budget, boundary / boundary budget)`, is
smallest. That is the measure the face refinement already judges by. Budgets and multipliers
scale with the target, so a tighter target tries the same solutions. It is checked on a small
set, morph and Eq. (21) only, with validation capped:

| case | target | Eq. (21) before | after |
|---|---|---|---|
| 148 | 0.05 mm | 0.713 | 0.057 (0.014 % of nodes above, local) |
| 55 | 0.10 mm | 0.182 | 0.042 |
| 515 | 0.10 mm | 0.127 | 0.038 |
| 22 (control) | 0.10 mm | 0.035 | 0.035 (full run: success) |

The release tables in this section predate the fix. They will be measured again at the next
release milestone.

**Against the previous solver.** At 0.05 mm, 5 successes against 9 (`p5_r7b`, section 1):

- 166, 479 and 515 are lost to Eq. (21).
- 446 is lost to Eq. (21) and S6, and 576 to S6.
- 290 is lost to S4 left open.
- 169 and 337 are new.

At 0.10 mm, 8 against 13 (`p5_r7bc`):

- 148 is lost to the round trip (above).
- 166, 290 and 479 are lost to the round trip's S4 left open. Their Eq. (21) is within the
  target (0.024-0.072 mm).
- 459 and 515 are lost to S4 left open and to Eq. (21) (0.116 and 0.127 mm).
- 576 is lost to S6.
- 121 and 337 are new.

The previous runs were judged with the hull bound that section 4 found unsound, and with the old
accuracy metric.

**Mode 2** (53 cases)

| target | success | with warnings | inconclusive | failed | v14, before the Gaun morph |
|---|---|---|---|---|---|
| 0.10 mm | 47 | 0 | 5 | 1 | 49 / 0 / 3 / 1 |
| 0.05 mm | 46 | 1 | 5 | 1 | 46 / 0 / 4 / 3 |

- Gained at 0.05 mm: disk_000 rigid, disk_000 bending (with warnings: a local deviation of
  0.054 mm) and bracket_001 torsion.
- Moved from success to inconclusive at both targets: the two aerofoil bending cases. Their
  true-shape error is 0.029 and 0.039 mm, but S4 stops at its pair and work caps at the thin
  trailing edge. Before the witness fix these two were reported as failed self-intersections.
- The two affine aerofoil cases are inconclusive on the round trip's S4.
- The one failure at each target (bracket_000 torsion, bracket_001 combined) is a result that
  could not be tessellated, as in v14.
- The true-shape error of the successes is at most 0.100 mm at both targets. It is measured
  against the generated ground truth and includes the input mesh's own chord error. It is within
  0.05 mm on 40 of the 47 successes at 0.05 mm.
- The median case takes 25 s at 0.10 mm and 28 s at 0.05 mm.

## 6. R3 (fit-driven labelling) closed; Fusion 360 study

Three rounds on `r3-labelling` (curvature-continuity cue, identifiability of exact fits, R5's
section route) did not reach the bar: NASA vanes far below 1.3 (coarse 0.04-0.67), FE 148 and
the combustor meshes over 600 s, and a regression at 0.10 mm (ABC/Fusion fine 0.959 -> 0.919).
It improved ABC/Fusion/SimJEB at 0.05 mm and the synthetic coarse set (0.988). Not merged; the
branch is kept. The Fusion 360 study (`docs/research/30_fusion360_mesh_to_cad.md`) finds no
documented automatic choice between analytic tiles and one freeform surface; its actionable
items for a future round are a merge move for approximation labels, constrained identifiability
and knot removal on the blade loft.

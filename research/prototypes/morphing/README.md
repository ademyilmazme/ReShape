# Mode 3 morphing prototype (E8, E10)

Isolated research code, not production. It reads a nominal CAD and externally computed nodal
displacements and returns deformed face geometry (Gaun, Bestle, Huppertz 2014, extended). It
never performs FEM or thermal analysis, and no code path reverses displacement vectors (a test
scans the sources; only `run_e10.py` builds the labelled naive-reversal *test data*).

All numbers below come from the scripts in this folder (raw rows under
`data/benchmarks/experiments/morphing/results/*.jsonl`, aggregates in
`benchmarks/manifests/e8_morphing_results.json` and `e10_hot_cold_results.json`).
Machine heavily loaded by other jobs: runtimes are wall times under load, memory is process
working set. Everything is **provisional** unless stated; nothing was tuned on test parts.

## Method

1. `BRepBuilderAPI_NurbsConvert` turns every face into a rational B-spline surface (weights
   fixed, seams/periodic made non-periodic, coincident seam poles and collapsed rows tied).
2. Nodes are associated with faces by exact projection (`GeomAPI_ProjectPointOnSurf`), distance
   <= `assoc_tol` and inside the tessellation of the trimmed face; nodes on shared edges belong
   to both faces; `(u, v)` stay fixed.
3. Analytic faces (plane, cylinder, cone, sphere, torus): free refit to the displaced nodes,
   kept if max error <= `tau_rec` (02 section 9.5); otherwise (or with `analytic="convert"`)
   morphed as B-splines.
4. B-spline faces: linear least squares for the control-point displacement `sum R_ij dP_ij = u`
   with fixed weights. Solvers: truncated SVD after QR (no normal equations; Gaun Eq. 20), or
   lsmr. Knot refinement (exact degree elevation to 3 and knot insertion, target `rho` nodes per
   pole). Artificial samples for empty knot cells: linear interpolation over the Delaunay
   triangulation in length-scaled (u, v) (nearest sample outside the hull). This is a
   **simplification** of Gaun Eqs. 39-55 (3D triangle barycentrics). Optional control-net
   second-difference smoothing (`smooth`), **not in Gaun** (see Q15).
5. Edges (`edge`):
   - `none`: independent faces.
   - `S` sequential (Gaun): corner displacements from nodes sitting on the vertex (else mean
     of free fits); boundary rows of faces whose shared edge is a *full* clamped patch boundary
     fitted once to the edge nodes (weight 1) plus the mean of both free fits (weight 0.1),
     then fixed; faces re-solved (Gaun Eq. 38); G1 second-row repair (Eqs. 63-75) on both
     faces for nominally G1 edges. Only applies to iso-boundary edges of two B-spline faces:
     trimmed faces and edges against refit analytic faces are not treated.
   - `J` joint penalty (Baumgaertner-style coupling): one least-squares problem for all faces
     with G0 rows (`lam0`) at samples on every shared edge/seam and G1 rows (`lam1`, linearised:
     continuity of the displacement derivative across nominally G1 edges). Dense TSVD for
     <= 1200 unknowns, otherwise sparse regularised normal equations (`ridge` = `damp`).
6. `evaluate.py`: ground truth = exact analytic field. Held-out 20 % of nodes; independent dense
   (u, v) grid samples of the original CAD (`ground_truth_samples`); reconstruction error =
   exact deformed samples to the predicted surface mesh; Hausdorff both ways; correspondence =
   predicted position of the material point vs `phi(S(u, v))`; lost deformation `l` and P
   (`rsbench.metrics.displacement`, plus a face-local variant); edge gaps and normal-angle
   errors against the exact deformed normals (`F^-T n`). The predicted surface is a mesh refined
   to 3 mm edges (flat faces have no interior vertices in a kernel mesh and a bent face would be
   missed); its measured chord error (median 2.7e-3, max 1.6e-2 mm) enters the floor of the tier
   verdicts (`rsbench.tolerances`).
7. `assemble.py`: rebuild each face on the new surface with the nominal pcurves, 3D curves from
   pcurves, sewing, solid, BRepCheck.

Chained morphs (E10) use `morph(None, X, U, opts, base=previous_result)`: the deformed patches
are the nominal geometry of the next morph (no B-Rep in between).

## Files

`nurbs.py` basis/design matrices/refinement, `analytic.py` primitives, `assoc.py` meshes and
association, `solve.py` solvers, `morph.py` pipeline, `evaluate.py`, `assemble.py`, `cases.py`
fields and node sets, `run_e8_synth.py`, `run_e8_simjeb.py`, `run_mode2.py`, `run_e10.py`,
`summarize.py`, `build_manifests.py`, `tuned_config*.json`. Tests:
`tests/benchmarks/test_morphing_prototypes.py` (12 tests, ~6 s).

Run: `python research/prototypes/morphing/run_e8_synth.py --stage dev|test ...` (see docstrings),
then `build_manifests.py`.

## Data and protocol

- Synthetic parts: the committed catalogue plus 56 more (families bspline_solid, aerofoil,
  shaft, flange, disk, bracket, cover_plate; seed 7; `data/.../morphing/synthetic/`). The hash
  split puts only bracket (2), shaft (5) and disk (1) parts in `test`; one `val` part per other
  family is reported separately (never tuned on). Fields: rigid, uniform expansion, axial
  elongation, arc bending, torsion, non-uniform radial, local bump, combined; amplitudes 0.01,
  0.5, 2 mm (first 4 test parts; others 0.5 mm). Nodes: vertices of a 1 mm tessellation plus
  1500 exact surface samples (`medium`, about 2000 nodes), `sparse` ~800, `dense` ~5500.
- Tuning (dev only, 4 parts x 2 fields at 0.5 mm): chosen `smooth` 0.1, `rcond` 1e-8, `rho` 4,
  `lam0` 10, `lam1` 1, `tau_rec` 0.001, `analytic=convert`, `edge=J`
  (`tuned_config.json`). The combination was confirmed on the dev cases ("final" group).
- SimJEB: nodes = CSV rows with `surf > 0` (= OBJ vertices, first N rows, coordinates agree to
  5e-4). Models 576, 268, 121 for tuning (dev/val); 329 (all variants) and 552 (four load cases)
  are the test models. Hold-out 20 % of nodes.

## Results

### Dev tuning (medians over 8 dev cases, edge none unless stated, Hausdorff in mm)

| setting | Hausdorff | note |
|---|---|---|
| TSVD rcond 1e-8, no smoothing | 515 | diverges (poles > data) |
| rcond 1e-4 / 1e-2, no smoothing | 0.41 / 0.31 | truncation alone does not fix it |
| rcond 1e-8 + smooth 1e-3 / 1e-2 / 1e-1 | 0.15 / 0.078 / 0.060 | |
| refine none / rho 2 / 4 / 8 (smooth 1e-2) | 0.037 / 0.13 / 0.033 / 0.040 | |
| edge J, (lam0, lam1) = (10,1) / (100,10) / (1000,100) | 0.019 / 0.026 / 0.026 | gap 7e-5 / 1.5e-5 / 2.8e-6 mm |
| final: J / S / none | 0.011 / 0.032 / 0.042 | S: 6 of 8 ran (2 hit an empty-edge bug, fixed afterwards) |
| refit analytic tau 0.001 / 0.02 / 0.1 | 0.21 / 0.23 / 0.23 | vs 0.019 for convert |

### Synthetic test parts (128 runs, tuned config; floor of the metric about 3.5e-3 mm)

Hausdorff median 5.1e-3 mm, p90 2.5e-2, max 0.103. Held-out node correspondence max: median
6.0e-3, max 0.077. Material-point correspondence (dense GT) RMS median 8.1e-4. Edge gaps: median
5.5e-5 mm, max 1.8e-3. G1 edges (nominal) normal angle after morph: median 0.03 deg, max 0.45.
Face-local lost deformation: P median 0.61 (p99 of lost deformation median 7.9e-3 mm; the max is
dominated by points whose tangential displacement moves them next to another deformed face, so
P is a poor summary for non-normal fields; the reconstruction error is the robust measure).
Tier verdicts on the Hausdorff error (128 runs): ultra and high precision not resolvable
(floor), engineering 84 pass / 43 fail / 1 not resolvable, standard 125 pass, coarse 127 pass.
Error grows with amplitude: at 0.01 mm it equals the floor (3.6e-3); 0.5 mm: 4.3e-3 (axial) to
9.7e-3 (radial non-uniform); 2 mm: 1.2e-2 to 3.7e-2 (bending). Node density (4 parts, bending
0.5 mm): sparse 4.7e-2, medium 9.2e-3, dense 5.8e-3. Runtime median 2.9 s (max 12.9 s), peak
working set median 279 MB (max 429 MB). Val parts (other families, 28 runs): Hausdorff median
1.1e-2.

### Edge variants and analytic policy (test: 10 cases per cell; medians)

| edge / analytic | Hausdorff | gap max (median, max) | G1-edge angle (deg) |
|---|---|---|---|
| none / convert | 0.016 | 0.016, 0.23 | 0.85 |
| S / convert | 0.014 | 0.011, 0.081 | 0.43 |
| J / convert | 0.0080 | 7.6e-5, 1.2e-4 | 0.05 |
| none or S / refit | 0.138 | 0.25, 0.90 | 0.43 / 0.35 |
| J / refit | 0.138 | 0.25, 0.90 | 0.04 |

Paired (same part, field): J beats none in gap 17/27, Hausdorff 17/27, G1 error 19/27 (ties
where no B-spline faces share edges); S beats none in gap 13/20, Hausdorff 9/20. By field (J):
refit vs convert Hausdorff bending 0.28 vs 0.009, torsion 0.24 vs 0.007, combined 0.074 vs 0.011;
refit correspondence RMS 0.07-0.21 vs 0.001-0.002 mm, but the interior reconstruction error
(exact deformed samples to the surface) is similar (0.008-0.021 vs 0.007-0.010).

### B-Rep assembly (24 cases, face rebuild from pcurves + sewing 0.01 mm)

Valid 8 of 24 (J/convert 4/8, none/convert 4/8, J/refit 0/8): shaft parts 8/15 valid, all 6
bracket and 3 disk cases invalid (BRepCheck fails; edge tolerances up to several mm on
periodic/seam faces, free edges when analytic faces do not meet their neighbours). So a valid
solid is **not** achieved in general; the results above are face geometry and edge gaps only.

### SimJEB (FE nodal fields, hold-out nodes)

Validator (`rsbench.deform.validate`) passes all checks on 329 and 552; node-to-STEP distance
median 3e-5 / 1e-5 mm, exact check max 1.7e-4 / 2.6e-5 mm, association distance max 6e-3 / 8e-3 mm,
0 unassigned nodes. Units mm, no coordinate offset.

| model, case | variant | held-out corr RMS / max (mm) | recon RMS / max | gap max | G1-edge angle change max |
|---|---|---|---|---|---|
| 329 ver (u rms 0.129) | J convert | 5.0e-4 / 9.2e-3 | 2.8e-3 / 2.9e-2 | 1.8e-3 | 1.2 deg |
| 329 hor, dia, tor | J convert | 4.7e-4, 4.0e-4, 4.5e-4 / <= 9.3e-3 | 2.8e-3 / 2.9e-2 | 1.8e-3 | 0.5-1.0 |
| 329 ver | none | 3.4e-4 / 3.6e-3 | 2.8e-3 / 2.9e-2 | 5.9e-3 | 4.7 |
| 329 ver | S | 3.5e-4 / 3.6e-3 | 2.8e-3 / 2.9e-2 | 1.8e-2 | 4.7 |
| 329 ver | J refit (83 of 138 faces analytic) | 5.5e-2 / 1.57 | 2.9e-3 / 3.0e-2 | 1.67 | 4.5 |
| 329 ver x0.25 / x4 (not physical) | J convert | 3.6e-4 / 1.4e-3 | 2.8e-3 / 2.8e-3 | 1.8e-3 | 0.75 / 3.0 |
| 552 hor, ver, dia, tor (u rms 0.58, 0.68, ...) | J convert | 1.2e-3, 1.6e-3, 1.0e-3, 4.9e-4 / 6e-3 to 1.4e-2 | 3.5e-3 / 3.3e-2 | 2.3e-3 | 2.4-2.5 |

The reconstruction error floor is the
evaluation mesh (0.02 mm tessellation): every engineering-tier verdict is therefore "not
resolvable". Held-out position error is 0.1-0.3 % of the nodal displacement. Dev model 576:
J smooth 0.1 corr RMS 3.9e-3 vs none 5.8e-3, gap 3e-3 vs 0.29, G1 change 0.9 vs 11.4 deg; J with
smooth 0.01 is much worse (2.7e-2) and S is worse than none in G1 (32 deg). Runtime 88-140 s per
run under load (138-314 faces, 20-39k nodes; edges and association dominate), peak working set
380-745 MB.

### Mode 2 baseline (Q31; 24 runs, 3 test parts)

Rigid ICP + `nricp_amberg` of a 1 mm nominal tessellation onto the deformed STL, then the same
morph. Estimated-displacement RMS error is about 14 % of the amplitude for rigid motion of a shaft
(the tangential slide along a cylinder is unobservable), 1.2-3.5 x 10^-2 mm at 0.1 mm amplitude for
bending/combined. Geometry (Hausdorff, shaft, 1 mm amplitude): bending 0.58 vs 0.082 with exact
nodal data (7x worse), combined 0.32 vs 0.055, torsion 0.038 vs 0.052, rigid 0.023 vs 0.021. The
registration recovers the normal part of the displacement but not the tangential part. Caveat:
this run used an untuned morph config and tessellation-only nodes; bracket oracle errors are
large too (0.55 mm even for rigid), so bracket rows say little about registration.

### E10 hot/cold (3 test parts: bracket, shaft, disk; tuned config, variant J, convert)

The same morph algorithm is applied in both directions; the direction is a label only. Inverse
fields are externally supplied test data (`rsbench.deform.make_inverse`: exact for affine
fields, fixed-point inversion of the analytic field otherwise, residual <= 2e-14 mm). Errors are
Hausdorff (and RMS) of the round-trip result against the original CAD, in mm.

| part | field | forward H | round trip, exact inverse: H / RMS | naive reversal (test data only): H / RMS |
|---|---|---|---|---|
| bracket | uniform expansion 1 mm | 1.0e-2 | 1.9e-2 / 1.3e-3 | 3.2e-2 / 1.2e-2 |
| bracket | torsion 1 deg | 9.4e-3 | 1.9e-2 / 1.3e-3 | 2.6e-2 / 3.4e-3 |
| bracket | torsion 5 deg | 3.2e-2 | 0.16 / 2.1e-2 | 0.29 / 8.2e-2 |
| shaft | uniform expansion 1 mm | 6.3e-3 | 1.4e-2 / 1.3e-3 | 3.0e-2 / 9.3e-3 |
| shaft | torsion 1 deg | 3.2e-3 | 1.1e-2 / 1.3e-3 | 9.0e-3 / 1.6e-3 |
| shaft | torsion 5 deg | 1.6e-2 | 1.3e-2 / 1.3e-3 | 0.11 / 3.9e-2 |
| disk | uniform expansion 1 mm | 2.0e-2 | 1.7e-2 / 9.8e-4 | 1.9e-2 / 3.4e-3 |
| disk | torsion 1 deg | 3.3e-2 | 3.3e-2 / 1.9e-3 | 2.8e-2 / 2.4e-3 |
| disk | torsion 5 deg | 0.16 | 0.24 / 1.0e-2 | 0.33 / 4.8e-2 |

Repeated morphing (total 2 mm in 4 steps; Hausdorff after k steps; chained = each step morphs the
previous result, single = one morph of the original CAD with the accumulated field):

| part | field | chained k = 1, 2, 3, 4 | single k = 1, 2, 3, 4 |
|---|---|---|---|
| bracket | bending | 0.012, 0.29, 0.64, 1.0 | 0.012, 0.023, 0.033, 0.043 |
| bracket | torsion | 0.009, 0.019, 0.020, 0.057 | 0.009, 0.013, 0.019, 0.025 |
| shaft | bending | 0.004, 0.012, 0.015, 0.043 | 0.004, 0.008, 0.011, 0.015 |
| shaft | torsion | 0.006, 0.017, 0.023, 0.029 | 0.006, 0.012, 0.019, 0.025 |
| disk | bending | 0.015, 0.030, 0.044, 0.059 | 0.015, 0.029, 0.043, 0.057 |
| disk | torsion | 0.011, 0.022, 0.032, 0.042 | 0.011, 0.022, 0.032, 0.043 |

Findings: (a) with an externally supplied inverse field the same algorithm returns to the
original CAD within about the sum of two morph errors (RMS about 1e-3 mm for 1 mm / 1 deg
fields); (c) naive reversal `v(Y) = -u(Y)` (test data only) has a 1.2-30x larger RMS error (median 3.9x) than the
exact inverse, growing with amplitude (5 deg torsion: 0.11 vs 0.013 mm on the shaft), and below the
morph error only at the smallest amplitudes; (b) chaining accumulates error, strongly where the
morphed patches drift (bracket bending: 1.0 mm after 4 chained steps vs 0.043 mm for one morph from
the original), while morphing once from the original CAD with the accumulated field grows
linearly with the total amplitude. No code path negates or reverses displacement vectors; the
naive case is generated test data. Provisional: 3 parts, two field kinds per experiment, the
3.5e-3 mm evaluation floor; chained morphs reuse deformed patches without rebuilding a B-Rep.


## Answers to the open questions (provisional unless stated)

- **Q15** (smoothing for noise-free faceted/exact data): Gaun's truncation alone failed whenever
  poles outnumber well-spread data (median Hausdorff 515 mm at rcond 1e-8, 0.3-0.4 mm at larger
  rcond). Control-net second-difference smoothing weight 0.1 (data weight 1) gave 0.06 and, with
  rho 4, J: 0.011 mm. Optimum is flat between 0.01 and 0.1; rcond matters little once smoothed.
  Dev set: 4 parts, noise-free; SimJEB J needs 0.1 (0.01 degrades 7x).
- **Q17** (cost of tight G1): stronger coupling (lam 1000/100 vs 10/1) lowered gaps 25x
  (7e-5 to 2.8e-6) at +10 % median reconstruction error and +37 % Hausdorff on dev; the G1 angle did
  not improve. Exact G1 was not demonstrated; "G1 within tolerance" cost about 10 %.
- **Q27/Q40** (analytic or converted): free refit preserves the normal deformation (interior
  error 0.008-0.02 mm) but loses tangential motion and boundary position, producing gaps (0.25 mm
  median, 0.9 max) and Hausdorff 10-40x worse than conversion for bending, torsion and combined
  fields, at any `tau_rec` tried (0.001-0.1). Exactness for rigid/size fields is shown only
  by unit tests (box, cylinder), not by the sweep. Within these data the safe policy for an
  edge-consistent result is conversion; refit needs edge re-intersection (not built).
  SimJEB agrees (refit: 83 faces analytic, gap 1.67 mm).
- **Q29** (projection error, refinement): held-out position error 0.1-0.3 % of displacement on
  SimJEB; synthetic error grows about linearly with amplitude (floor at 0.01 mm). Refinement to
  about 4 nodes per pole was best (2 and fixed 12 spans were 4-6x worse); too few nodes per pole
  or too many fixed spans destabilises. No analytic bound derived.
- **Q30** (gaps and G1): table above. Independent faces: gap 0.016 (max 0.23) mm, SimJEB
  0.006 mm, G1 change 4.7-11 deg; S with Gaun's treatment only reaches iso-boundary edges
  (gap 0.011, G1 0.43 deg; no gain or worse on SimJEB); J: gap <= 1.8e-3 mm (synthetic <= 1.2e-4),
  G1 about 1 deg on SimJEB (0.05 deg synthetic). Faces left analytic are not coupled.
- **Q31**: see Mode 2.
- **Q38**: the geometric algorithm is direction-agnostic: forward and supplied inverse fields
  round-trip within two morph errors; a field reversed naively (test data) errs 1.2-30x more in RMS
  (median 3.9x; close to the morph error only at 1 deg),
  so the semantics of the supplied field must be recorded and validated, not inferred.
- **Q39**: chaining morphs accumulates error (up to 23x on the bracket after 4 steps); morph
  once from the original CAD with the accumulated field.

## Failures and limitations

- Valid solids were not obtained reliably (8/24); no NURBS rebuild of edges; analytic faces are
  not re-trimmed.
- Variant S as implemented underperforms (partial edges are skipped, G1 repair can raise angles on
  real data); a first version fixed whole boundary rows from partial edges and was wrong (fixed
  before the reported runs; dev S rows were re-run).
- Test coverage of families is limited by the hash split (see Data); val parts add 7 families
  with fewer runs. Single seed, one node-set seed, no noise on nodal data, no FE noise model.
- Lost-deformation P is unreliable for tangential fields (first-order signed distance).
- Floor-limited: precision tiers above engineering cannot be judged with a 3.5e-3 mm
  evaluation floor.
- Hausdorff includes the overhang of face boundaries (pred-to-GT direction).

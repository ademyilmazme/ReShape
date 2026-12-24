# 09 — Validation, measurement and benchmark integration

Deliverable 8 and requirement 5.6. There are two validation systems with different purposes:

| | Runtime self-validation (`reshape.validation`) | Benchmark evaluation (`rsbench`) |
|---|---|---|
| question | is this result a valid solid within the target of **its input**? | how close is the result to the **ground truth**? |
| reference | the run's input: mesh vertices and facets (Mode 1), STL (Mode 2), nodal field and transferred samples (Mode 3) | exact construction, exact analytic fields, FE fields with held-out nodes |
| runs | in every job | in benchmark runs |
| independence | part of the product | never imports reconstruction algorithms (ADR-020) |

Both use the same measurement principles (§2–§4); each has its own implementation, and the
two are cross-tested on known-answer cases.

## 1. Strict solid predicate

The predicate and its OCC calls are in [06 §1](06_brep_reconstruction_strategy.md). Validation
reports every component (validity, closure, orientation, self-intersection, topology, entity
tolerances, accuracy) separately, so a failed run says *which* part failed.

## 2. Exact queries vs sampled estimates

Every number carries its **method class**:

| Class | Meaning | Examples |
|---|---|---|
| `exact` | a kernel or closed-form query that returns the quantity to numerical precision at the given point(s) | point-to-face distance by projection with trim check; material-point error at equal $(u,v)$; volume and area with `BRepGProp` at a stated relative precision |
| `bounded` | a sampled estimate with a rigorous bound on what sampling can miss | max deviation over a face: sampled max + bound (§3) |
| `estimated` | a sampled estimate with a heuristic uncertainty | max after local refinement without a certified bound; mesh-based metrics |

Every reported value is a `Measurement` with a [LB, UB] bracket and its basis
([03 §2](03_data_models_and_contracts.md)). Verdicts follow the interval rule of §7 and
[07 §2](07_tolerance_strategy.md):
- a `PASS` is labelled with its basis;
- a `PASS` resting only on a heuristic upper bound is never presented as certified.

### 2.1 Evidence classes of the self-intersection check (S4)

S4 answers one of `clear`, `intersecting`, `inconclusive`, and states what each decision rests on
([37](37_certified_s4.md), [39 §9](39_surface_network.md)):

| Basis in the report | Rests on |
|---|---|
| `exact` | boxes of the faces that are farther apart than the clear margin |
| `exact_faces`, `exact_cones` | a face that is embedded by its type, or by the directions of its control net |
| `exact_hull`, `hull_band` | control points; `hull_band` pairs up to the tolerance of what they share |
| `needles` | as `hull_band`, and beside a corner at which a third face comes to a point also up to the tolerances of the two edges of that face |
| `excluded_reference_contacts` | faces that are as close at the same cells of the reference, on the same side of each other |
| witness, `proved` | exactly one common point in a box (Krawczyk); the surfaces cross |
| witness, `numerical` | two computed points within 1e-5 mm |

Samples, distances computed by OpenCascade and bounds of the motion clear nothing any more: they only look
for a contact in what the exact steps leave open.

- An undecided pair stays `inconclusive`, with the place and the reason; no width around a shared edge
  passes a pair beyond the edge's own tolerance.
- Contact and clearance are two questions. Faces apart by less than the margin of 0.001 mm are reported
  as such.

### 2.2 Evidence classes of a shared boundary

The distance of an edge from each of its faces is bounded along the whole edge, not only at samples
(`kernel.certify`, [39 §6](39_surface_network.md)). The verdict `shared_boundary` rests on one answer per
edge and face:

| Answer | Means |
|---|---|
| within | proven to be within the tolerance that the edge states |
| exceeds | proven to be beyond the stated tolerance; the proven distance is reported |
| unresolved | the bound lies between the two, or the work limit was reached |
| estimated | no proof: the geometry has no exact form here, only samples exist |

An edge that is not proven to be within the target gives a warning, not a pass without a word
(`VALIDATION.SHARED_BOUNDARY_GAP`, `VALIDATION.SHARED_BOUNDARY_UNPROVEN`).

## 3. Measuring deviation without tessellation

The Phase 2 E8 evaluation compared exact ground-truth samples with a tessellation of the
prediction. Its chord error (median 2.7e-3, max 1.6e-2 mm) set a floor of about 3.5e-3 mm,
which made the Ultra and High Precision tiers unresolvable. The replacement measures exact
samples against exact geometry on both sides:

1. **Prediction → reference.**
   - Sample the predicted B-Rep at exact $(u,v)$ points of its faces: quadrature points for
     RMS, a grid plus edge points for the maximum.
   - Measure the distance to the reference by exact projection onto candidate faces. A
     bounding-box/rtree prefilter selects the candidates. Each projection is checked against
     the face's trim (face classifier), with a fallback to boundary edges when the foot lies
     outside.
   - In benchmarks with a non-affine analytic field, the reference is the exact deformed
     surface $\varphi(S_0(u,v))$, and the distance is found by Gauss–Newton on $(u,v)$ with
     stationarity checks.
2. **Reference → prediction**: the same, with roles swapped.
3. **Material correspondence (Mode 3, B-spline-morphed faces):**
   $\lVert P_{\text{pred}}(u,v)-\varphi(S_0(u,v))\rVert$ at equal $(u,v)$. Needs no projection;
   exact.
4. **RMS:** area-weighted quadrature per face (Gauss–Legendre in $(u,v)$ with the surface
   area element), reported as `exact` up to the quadrature error estimate.
5. **Maximum:** sampled maximum, then local refinement (ascent) from the largest samples, then
   a bound (below). Reported as `bounded` or `estimated` according to the bound used.
6. **Volume and area:** `BRepGProp` with an explicit relative precision; the relative error
   enters as uncertainty.

**Bounds on the sampled maximum.**

- The plain Lipschitz bound (distance is 1-Lipschitz: true max ≤ sampled max + covering
  radius) is rigorous but too loose for 0.001 mm: it needs a covering radius below the tier.
- A second-order bound uses the sample spacing $h$ and a bound of the second derivative of the
  error function along the face ($e_{\max}\le\hat e_{\max}+\tfrac18 h^2\max|e''|$). It is
  rigorous when $\max|e''|$ is bounded rigorously, for example from curvature bounds of both
  surfaces, and heuristic when $\max|e''|$ is estimated from samples.

The probe's comparison of the bounds, their cost and the resulting sample densities per tier
is in §7.

## 4. Metrics

| Metric | Modes | Method class | Implementation |
|---|---|---|---|
| bidirectional distance (Hausdorff), RMS, max | all | exact samples, `bounded` max | §3 |
| displacement preservation (lost deformation $\ell$, [02 §9.5](../research/02_mathematical_foundations.md)) | 1 (As-Is), 2, 3 | exact at samples | Mode 2: normal component only ([04 §3](04_pipelines.md)) |
| correspondence (material-point error) | 3 | exact | B-spline-morphed faces; not defined for kept analytic faces (ADR-008) |
| transfer accuracy at held-out nodes | 3 | exact | 10–20 % of nodes withheld |
| volume and surface-area error | all | exact (stated precision) | `BRepGProp` |
| B-Rep validity, closure, orientation, self-intersection | all | exact (Boolean predicates) | [06 §1](06_brep_reconstruction_strategy.md) |
| topological correctness | 2, 3: counts, ids, adjacency equal to the reference; 1: against ground-truth topology after face matching (benchmarks) | exact | `TopologyIndex` comparison |
| G0/G1/G2 across edges | all | exact at edge samples | gap, normal angle and curvature difference at exact edge parameters; judged only where the reference continuity (`BRep_Tool.Continuity`) is G1/G2 |
| surface-recognition accuracy | 1 | exact counts | per-face type match and triangle-level labels against synthetic ground truth (PD-2) |
| segmentation accuracy | 1 | exact counts | triangle-level labels (synthetic; ABC labels derived from STEP) |
| feature recovery | 1 (R3) | exact counts | precision/recall of replay-verified features with parameter tolerances |
| runtime, peak memory | all | measured | stage timings and working set ([10](10_execution_performance_memory.md)) |

## 5. Cost of exact evaluation

A raw OCC point projection through the wrapper costs 0.1–0.2 ms ([13 §3](../research/13_technology_compatibility.md)); the full B-Rep distance with trim test and edge fallback measured 0.35 ms per point (§7).
The validation budget is controlled by:

- closed-form NumPy distances for analytic faces (planes, quadrics, tori);
- OCC projection only for B-spline faces and trim checks;
- the prefilter;
- sample densities per tier (§7).

Runtime self-validation uses the density required by the job's target. Benchmarks may use more.

## 6. Benchmark integration

- `rsbench` drives `reshape.api` per case, in worker processes, with frozen configuration. It
  stores predictions in the experiment directory under `data/benchmarks/` (Git-ignored).
- Ground truth and metrics stay in `rsbench` (ADR-020); the benchmark record schema
  (`rsbench/metrics/benchmark_record.schema.json`) gains the method class and uncertainty
  fields of §2.
- The splits and the protocol of [19](../research/19_benchmark_specification.md) are
  unchanged: develop on dev/val, evaluate test once per phase.
- A small "benchmark smoke" set (a few synthetic parts per family, tiny meshes) runs in the
  fast test suite to catch regressions; full runs are marked slow.

## 7. Phase 3 probe results and protocol per tier

From the exact-evaluation probe ([exact_eval](../../research/prototypes/exact_eval/README.md),
manifest `benchmarks/manifests/p3_exact_eval_results.json`).

**Engines.**
- *B-Rep distance:* `GeomAPI_ProjectPointOnSurf` with all extrema, trim test with
  `BRepTopAdaptor_FClass2d`, edge and vertex fallback with `Extrema_ExtPC`, and a bounding-box
  prefilter.
- *Parametric distance* to surfaces that exist only as callables (the predicted patch;
  $\varphi(S_0)$ for non-affine fields): Gauss–Newton plus Newton polish, trim classification,
  boundary-curve minimiser. Every projection carries a stationarity certificate
  $\rho$. Observed $\rho\le5.2\times10^{-12}$ mm, with 0 uncertified results in 49,400 points.
- *Pitfall:* `BRepExtrema_DistShapeShape` returns 0 for points inside a solid; distances to a
  solid's surface use a compound of its faces.

**Known answers** (max abs error):

| Case | Error (mm) |
|---|---|
| cylinder R vs R + 0.001, sphere offset 0.001, B-spline with exact 0.001 normal offset, plane tilted 1e-4 rad, trimmed plate / hole / quarter cylinder with boundary-nearest points | 4e-19 – 1.4e-14 |
| callable $\varphi(S_0)$, non-affine radial field | 2.7e-15 |
| trimmed disc with a spline pcurve, boundary case | 4e-12 |
| callable engine vs exact transformed B-Rep (affine field) | 4e-14 |
| independent re-check (main session): cylinder offset 0.001 and rim case, at the origin and 1e4 mm away | 2.2e-15 / 1.6e-12 |

**Floor.**
- *Exact queries:* the kernel's own error is about $\varepsilon_{64}\max|x|$:
  1.9e-15 mm at the origin, 9.5e-13 mm at 1e4 mm.
- *float32 inputs* are the practical limit: 4.8e-7 mm at the origin, 5.1e-4 mm at 1e4 mm,
  4.5e-3 mm at 1e5 mm.
- *Floor model.* For exact queries, set $r_{\text{meas}}=\operatorname{hypot}(8\varepsilon_{64}\max|x|,\ t_{\text{shape}})$
  in the floor of [07 §2](07_tolerance_strategy.md), with $t_{\text{shape}}$ = the shape's
  tolerance (1e-7 mm for exact models), and $\delta_{\text{tess}}=0$.
- Sampling uncertainty is **not** a floor. It enters each measurement as an interval (below).

**Bounds on the maximum** (known-truth Gaussian bump of 1e-3 mm):

| Bound | Status | Observed |
|---|---|---|
| sampled maximum | rigorous **lower** bound | underestimates: 0.19–0.91 of the truth at σ = 0.6; 1e-3 of the truth at σ = 0.3 with 8 nodes |
| local ascent from the largest samples | lower bound, heuristic | found the exact peak in every case |
| unit-Lipschitz (max + covering radius) | rigorous upper bound | 0.6–1.8 mm: useless, because the covering radius is set by the geometry, not by the error |
| second-order bound with $M$ from signed second differences | heuristic upper bound | 1.4–2.1e-3 mm at 16 nodes |
| adaptive refinement of that bound | heuristic bracket | [9.98e-4, 1.016e-3] mm at 16 nodes, 0.3–5 s per face |
| local control-net hull | rigorous upper bound, affine fields in Mode 3 | tight enough for verdicts |

The heuristic bounds fail for error features narrower than about two node spacings (σ = 0.6 mm
failed at 2.5 and 1.7 mm spacing, held at 1.25 mm). Hence the density table below and the
dense check at the finest tier.

**Verdict rule.** Each measured maximum is an interval [LB, UB]:
- LB is the largest exact sample or ascent value, a rigorous lower bound;
- UB is the best available upper bound.

| Condition | Verdict | Basis reported |
|---|---|---|
| target below the floor | `NOT_RESOLVABLE` | floor |
| LB > target | `FAIL` | rigorous (a sample exceeds the target) |
| UB ≤ target, UB rigorous | `PASS` | `bounded` or `exact` |
| UB ≤ target, UB heuristic | `PASS` | `estimated`, with the bracket |
| LB ≤ target < UB | `INCONCLUSIVE` | bracket; refine or report |

Mode 1 measures against the mesh, not against the original part. There the verdict also takes the
mesh's own chord error into account ([38 §4](38_accuracy_certification.md)):
- a `PASS` becomes `NOT_RESOLVABLE` where the result follows facets that may be off by more than
  the target;
- a `FAIL` of complete CAD becomes `NOT_RESOLVABLE` where the vertices hold the target and only
  the facets, by their own chord error, do not.

A run's status uses these verdicts ([03 §9](03_data_models_and_contracts.md)):
- `SUCCESS` needs `PASS`; its basis is always shown;
- a job option `require_certified_accuracy` accepts only rigorous bases;
- `INCONCLUSIVE` after the maximum refinement gives `NOT_RESOLVABLE` for the run.

**E8 re-evaluation** (10 val cases with stored rows + 2 affine val cases; no test parts):

| Tier | Old verdicts (tessellation floor of these cases 5.0e-3 mm; E8 overall 3.5e-3 mm) | Exact evaluation (floor 1e-7 mm) |
|---|---|---|
| 0.001 | 10 not resolvable | 10 fail (smallest exact error 2.0e-3 mm) |
| 0.005 | 10 not resolvable | 3 pass (estimated), 7 fail |
| 0.010 | 6 pass, 4 fail | 4 pass (estimated), 1 inconclusive, 5 fail; one old pass was wrong (exact Hausdorff 1.14e-2 vs old 7.7e-3) |
| 0.050, 0.100 | 10 pass | 10 pass (estimated) |
| affine cases (2) | — | rigorous pass at 0.010, 0.050, 0.100 (control-net hull) |

The old tessellated measure was wrong in both directions:
- it missed maxima: the exact value was larger in 7 of 10 cases, by up to +49 %;
- where chord error dominated, it inflated them (a local-bump case: 4.1e-3 → 2.1e-3 mm).

The largest errors sit at face boundaries of the face-wise predictions; the
reference-to-prediction direction exposes them. Exact RMS was 1.8e-4 to 1.4e-3 mm, with
quadrature uncertainty 2e-6 to 2.6e-4 mm. Mode 3 correspondence maxima were 6.5e-3 to
4.1e-2 mm.

**Cost.**

| Item | Measured (loaded machine) |
|---|---|
| B-Rep distance engine | 0.35 ms per point |
| callable engine | 1.9–2.6 ms per point (about 10 s for 4000 points on an 18-face part) |
| exact vs tessellated evaluation | 1.7–6.4× slower per part |
| `BRepGProp` with `Eps`, accuracy | relative accuracy 1e-16 on analytic solids; on a B-spline solid 5e-6 / 1e-7 / 6e-9 at Eps 1e-3 / 1e-6 / 1e-9 |
| `BRepGProp` with `Eps`, cost | 2.5–19 ms per volume; the `Eps` estimate is an upper limit only |

**Protocol per tier** (Gauss–Legendre nodes per direction per face; median / p90 of the
densities the probe needed):

| Tier (mm) | Nodes per direction | Additional steps |
|---|---|---|
| 0.100 | 4 / 8 | both directions, bracket reported |
| 0.050 | 4 / 11 | same |
| 0.010 | 9 / 25 | + adaptive refinement with target = tier, ascent on the worst faces |
| 0.005 | 13 / 36 | same |
| 0.001 | 29 / 80 (max 167) | same + a 4× dense check on the worst face; meaningful only for float64 inputs within about 1e3 mm of the origin, otherwise `NOT_RESOLVABLE` |

Affine fields use the exact transformed B-Rep as the reference.

**Validated:**
- the known answers;
- agreement of the two engines;
- the certificates;
- the floor;
- the `Eps` results.

**Provisional:**
- the heuristic upper bounds (one synthetic bump, three dense references);
- global minimality of projection feet (seeded, no proof);
- quadrature on trimmed cells (first order);
- the densities (12 val cases, B-spline faces only).

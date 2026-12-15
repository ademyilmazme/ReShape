# Exact (tessellation-free) evaluation of morph accuracy - Phase 3 feasibility probe

Question: ReShape has five accuracy targets (0.001, 0.005, 0.010, 0.050, 0.100 mm). The Phase 2
E8 evaluation compared exact ground-truth samples with a *tessellation* of the prediction
(chord error up to 1.6e-2 mm, floor about 3.5e-3 - 5e-3 mm), so the two finest tiers were
"not resolvable". This probe shows how to evaluate all five tiers, separates exact queries from
sampled estimates, and gives conservative brackets where only samples exist.
Prototype only; nothing in `benchmarks/rsbench/` or the other prototypes was changed (their
modules are imported; no logic was copied).

Raw results: `data/benchmarks/experiments/exact_eval/` (Git-ignored). Aggregates:
`benchmarks/manifests/p3_exact_eval_results.json`. Run: `python run_probe.py known|floor|props|synth|e8|e8rev|cost|aggregate`.

## Method

Three kinds of exact queries, no mesh anywhere:

1. **`occ_distance.BRepDistance`** - point to a real OpenCascade B-Rep. Per face: all extrema of
   `GeomAPI_ProjectPointOnSurf` (not only the lowest), each foot tested with the precomputed
   `BRepTopAdaptor_FClass2d` (trim); boundary: `Extrema_ExtPC` on every edge curve plus end points.
   A box lower bound (`brepbndlib.AddOptimal`, numpy) prunes faces and edges. Exact when the
   deformed B-Rep exists (affine fields: `AffineField.transform_shape`).
2. **`param_surface.ParamFace / ParamSurfaceSet`** - the same for surfaces that exist only as
   callables: the predicted patch `S1(u,v)` (poles moved by the morph) and the ground truth
   `phi(S0(u,v))` for non-affine `phi`. Interior critical points by damped Gauss-Newton from the
   3 nearest nodes of a (u,v) seed grid, polished by full Newton with a finite-difference
   curvature term (plain Gauss-Newton converges only linearly on the concave side). Trim via the
   nominal face's `FClass2d`; boundary = image of the trim pcurves (cubic spline in the pcurve
   parameter, golden-section refinement). Distance = min(in-trim critical points, boundary).
   **Certificate**: stationarity residual `rho = max(|r.S_u|/|S_u|, |r.S_v|/|S_v|)` in mm
   (zero at a critical point, ~1e-13 observed). The reported distance is always the distance to
   an actual in-trim surface point, so it can never *under*-estimate the true distance; it can
   over-estimate if the global minimum is missed (seed coverage, not certified).
3. **Correspondence** `|S1(u,v) - phi(S0(u,v))|` at the same (u,v): no projection, exact, the
   Mode 3 (material point) metric. Projection distances are the Modes 1 and 2 metric.

Two-sided evaluation (`evaluator.exact_evaluate`): Gauss-Legendre nodes in (u,v) per face with
the surface-area element as weight (trim: nodes inside only; cells cut by the trim are first-order
accurate, so RMS carries a quadrature uncertainty estimated from two densities), both one-sided
distance sets pred->gt and gt->pred, RMS (area weighted) and max. Face-wise: the predicted faces
are the nominal trimmed faces mapped by the predicted patches (no B-Rep assembly; gaps between
faces are therefore visible in the metrics).

### Bounds on the sampled maximum (`bounds.py`, `evaluator.bound_report`)

The maximum of the one-sided error over a face is never available exactly, only from samples.

| bound | kind | what it needs | cost | verdict |
|---|---|---|---|---|
| sample max of exact projections | lower bound, exact evaluations (rigorous up to global-minimum seeds) | nodes | N projections | underestimates: node max was 0.19-0.91 of the truth (sigma 0.6, 8-16 nodes) and 1e-3 of it (sigma 0.3, 8 nodes) |
| local ascent (Nelder-Mead from top-k nodes) | lower bound | nodes | 400-650 evals per face | found the exact peak in all synthetic cases (also from nodes that saw 1e-3 of it), heuristic search |
| plain 1-Lipschitz (sample max + covering radius) | rigorous given a bound of `|S_u|,|S_v|` | nodes | free | 0.6-1.8 mm for a 1e-3 mm error: useless; the covering radius is geometry (mm), independent of the error size. Reaching 2e-4 would need 0.2 micron spacing |
| Lipschitz with the slope of the *error field* | heuristic (slope estimated, x2) | nodes | free | 2.4-3.5e-3 vs truth 1e-3 at 16 nodes |
| second order: bilinear error `max corner + s*M*(hu^2+hv^2)/8`, `M` from second differences of the *signed* projection error, `s=3` | heuristic | nodes | free | 1.4-2.1e-3 vs 1e-3 at 16 nodes (non-adaptive), loose because `M` is a face-wide maximum |
| **adaptive** cell refinement with the second-order cell bound (refine only cells whose bound exceeds LB+gap, or the tier target) | heuristic, two-sided bracket | nodes, about 100-3000 evals per face | 0.3-5 s per face | [9.98e-4, 1.016e-3] vs 1e-3 (synthetic); on E8 faces within 3-8% of a dense reference (dense 4x grid plus ascent) |
| local control-net (convex hull) bound `max|P1_i - phi(P0_i)|` over the poles of the spans touching the trim | **rigorous**, affine `phi` only, correspondence metric only | the poles | free | tight enough for verdicts (rigid / uniform expansion cases) |

Which is rigorous: lower bounds are exact evaluations (rigorous apart from the unproven global
minimality of a foot; cross-checked, see Validation). Only the control-net bound (affine, Mode 3) and the
unit-Lipschitz bound (given a certified speed bound) are proofs. The second-order and adaptive
upper bounds are *heuristic*: `M` is estimated from the sampled field, so a feature narrower than
about two node spacings can be invisible (synthetic bump, sigma 0.6 mm: failed at spacing 2.5 and
1.7 mm, held at 1.25 mm; sigma 0.3 mm failed at 1.7 mm). Reports therefore label the upper side
`pass_heuristic` and never `pass`, except for the rigorous affine case.

Why a distance-based upper bound needs a signed field: the unsigned distance has a kink at every
zero crossing which inflates second differences; the sign comes from `(foot - P).n1`.

Mode 3: `e(u,v) <= |S1 - G|`, so the correspondence maximum bounds both Hausdorff directions from
above, but it is dominated by tangential slip (E8: 5e-3 .. 4e-2 versus 2e-3 .. 2e-2 for the
projection), so it is useful only as the Mode 3 metric itself, not as a Hausdorff bound.

## Results

### Known answers (`known_answer.py`, all exact to far below 1e-9 mm)

| case | engine | max abs error (mm) |
|---|---|---|
| cylinder R vs R+0.001 (points on R) | OCC | 2.6e-15 |
| cylinder general points incl. edge-nearest (caps, rim circles) | OCC | 3.6e-15 |
| sphere offset 0.001 (seam, poles; on-surface and general points) | OCC | 1.4e-14 |
| plane tilted 1e-4 rad (distance `|x| sin(tilt)`) | OCC / callable | 4e-19 / 4e-19 |
| B-spline surface + exact normal offset 0.001 (`Geom_OffsetSurface`) | OCC / callable | 1.3e-15 / 1.3e-15 |
| trimmed: rectangle, plate with a hole, quarter cylinder (nearest on boundary, 100% / 86% / 100% of points) | OCC | 3.6e-15 |
| non-affine field phi (constant radial growth 0.001) o cylinder, 4 offsets of the query points | callable | 2.7e-15 (rho <= 1.4e-15) |
| trimmed disc, nearest on the (spline) trim circle | callable | 4.0e-12 (spline interpolation of the pcurve) |
| affine field: callable `phi(S0)` vs exact `transform_shape` B-Rep, E8 val parts (232 points each) | both | 4.1e-14, 4.3e-14 |

### Numerical floor (`numerics.floor_vs_offset`), 0.001 mm offset pair, 300 points

| part offset (mm) | input | total error vs 0.001 | kernel evaluation error alone |
|---|---|---|---|
| 0 | float64 | 2.5e-15 | 1.9e-15 |
| 0 | float32 | 4.8e-7 | 1.8e-15 |
| 1e4 | float64 | 1.6e-12 | 9.5e-13 |
| 1e4 | float32 | 5.1e-4 | 9.2e-13 |
| 1e5 | float64 | 1.7e-11 | 9.1e-12 |
| 1e5 | float32 | 4.5e-3 | 9.1e-12 |

The exact query itself costs about `1 * eps64 * max|x|`; the float32 *input quantisation*
(`2^-24 * max|x|`) is what limits resolution: at 1e4 mm a float32 input is already at half of the
1e-3 target. The callable engine gives the same numbers (1.5e-12 at 1e4).

**Recommendation for `rsbench.tolerances.floor`** (no change to the formula, only to what feeds
`measurement_resolution_mm`; see `floor_model.py`): with exact queries use
`measurement = hypot(k * eps64 * max|x|, shape_tolerance)` with `k` = 8 (measured ~1) and the B-Rep
tolerance (`BRep_Tool.Tolerance`, 1e-7 mm by default), and keep `tessellation = 0`. The tessellation
deflection must be supplied only when a mesh is actually used. The `quantisation` term then correctly
dominates for float32 inputs. The *sampling* uncertainty (gap between lower and upper bound, RMS
quadrature difference) is **not** a floor: it is carried per measurement and enters the verdict
(`floor_model.verdict`: `fail` if LB > target, `pass_heuristic`/`pass` if UB <= target,
`inconclusive` otherwise, `not_resolvable` only below the floor).

### Volume and area with `Eps` (`numerics.volume_area_accuracy`)

Cylinder, sphere, box: relative error 1e-16 .. 1e-15 for every `Eps` from 1e-3 to 1e-12 (analytic
faces integrate exactly), 0.1 - 2 ms. B-spline solid (val part, `bspline_solid_002`): difference to the
`Eps=1e-12` value 4.8e-6 (Eps 1e-3), 1.3e-7 (1e-6), 6.4e-9 (1e-9); 2.5 / 6 / 11 / 19 ms per volume for
Eps 1e-3 / 1e-6 / 1e-9 / 1e-12. The returned "relative error estimate" is only an upper limit
(`VolumeProperties` returns 1e-3 at Eps=1e-3 although the actual error is 1e-16 on analytic faces and
5e-6 on the B-spline solid; Eps > 1e-3 switches to non-adaptive integration). The `GTransform` check `V'/V = det A` agrees
to 1e-16 for every Eps but is not an independent accuracy measure (the quadrature errors cancel).
A 0.001 mm normal offset changes V by about 1e-4 of itself for a 30 mm part, so `Eps=1e-6`
(1e-7 rel.) resolves it with a 1000x margin; use `Eps=1e-9` for margin on the finest tier.

### Bound comparison on a known truth (`bounds_synth.py`, flat face vs Gaussian bump A=1e-3 mm)

Centre between nodes; truth 1.000e-3. Nodes per direction (spacing) / node max / unit-Lipschitz /
second order non-adaptive / adaptive bracket, sigma 0.6 mm: 8 (2.5): 1.9e-4 / 1.8 / 4.9e-4 /
[9.09e-4, 9.27e-4] (UB misses); 12 (1.67): 3.4e-4 / 1.2 / 7.7e-4 / [9.09e-4, 9.36e-4] (misses);
16 (1.25): 9.1e-4 / 0.89 / 2.1e-3 / [9.98e-4, 1.016e-3]; 24 (0.83): 8.8e-4 / 0.59 / 1.7e-3 /
[9.98e-4, 1.046e-3]. Local ascent: 1.000e-3 at every node count. sigma 0.3 mm: node max 1.4e-6 at 8
and 1.4e-5 at 12 nodes (the bump is invisible), bracket right from 16 nodes ([9.9e-4, 1.007e-3]).
sigma 1.5 mm: bracket right at every count (8: [9.93e-4, 1.006e-3]). Required spacing rule: the
spacing must resolve the feature (about <= 2 sigma, i.e. two nodes per half-width).

### E8 re-evaluation on val parts (10 stored val cases plus 2 affine val cases, `val` split only)

Old: tessellation (3 mm edges), floor 5.0e-3 mm. New: exact, floor 1e-7 mm (shape tolerance; float64).
`H` = Hausdorff (max of both directions). New = bracket [LB, UB] (heuristic UB).

| part / field | old H | new H [LB, UB] | tiers 0.001 / 0.005 / 0.010 / 0.050 / 0.100, old -> new |
|---|---|---|---|
| shaft_001 torsion | 4.4e-3 | [4.45e-3, 4.67e-3] | NR->fail / NR->pass* / pass / pass / pass |
| shaft_001 local_bump | 4.1e-3 | [2.11e-3, 2.12e-3] | NR->fail / NR->pass* / pass / pass / pass |
| shaft_001 bending | 5.4e-3 | [5.54e-3, 5.76e-3] | NR->fail / NR->fail / pass / pass / pass |
| aerofoil_002 local_bump | 4.8e-3 | [2.04e-3, 2.08e-3] | NR->fail / NR->pass* / pass / pass / pass |
| flange_000 bending | 1.5e-2 | [1.82e-2, 1.84e-2] | NR->fail / NR->fail / fail / pass / pass |
| flange_000 local_bump | 1.0e-2 | [1.01e-2, 1.05e-2] | NR->fail / NR->fail / fail / pass / pass |
| bspline_solid_002 bending | 7.7e-3 | [1.14e-2, 1.19e-2] | NR->fail / NR->fail / **pass->fail** / pass / pass |
| disk_002 torsion | 1.1e-2 | [1.18e-2, 1.20e-2] | NR->fail / NR->fail / fail / pass / pass |
| cover_plate_000 torsion | 9.6e-3 | [9.59e-3, 1.00e-2] | NR->fail / NR->fail / **pass->inconclusive** / pass / pass |
| bracket_001 bending | 1.3e-2 | [1.97e-2, 2.06e-2] | NR->fail / NR->fail / fail / pass / pass |
| shaft_001 uniform_expansion (affine) | n/a | [2.39e-3, 2.46e-3] | exact B-Rep cross-check 4e-14 |
| shaft_001 rigid (affine) | n/a | [3.55e-3, 3.72e-3] | exact B-Rep cross-check 4e-14 |

NR = not_resolvable, `pass*` = pass_heuristic; a plain `pass` in the tier columns means
old `pass` -> new `pass*`. Summary over the 10 compared cases: tier 0.001:
10 NR -> fail; tier 0.005: 10 NR -> 3 pass*, 7 fail; tier 0.010: 4 pass -> pass*, 1 pass -> fail,
1 pass -> inconclusive, 4 fail -> fail; tiers 0.05 and 0.1: pass -> pass* (10 each).
Findings: (1) the old maxima were not floor-limited only; the 3 mm tessellation also *misses*
maxima: the exact Hausdorff is larger than the old one for 7 of 10 cases (largest: bspline_solid
7.7e-3 -> 1.14e-2, +47%; bracket 1.3e-2 -> 2.0e-2, +49%) and smaller where chord error inflated it
(shaft local_bump 4.1e-3 -> 2.1e-3; aerofoil local_bump 4.8e-3 -> 2.0e-3). (2) The large values sit at face edges: the face-wise predicted
faces do not meet (G0 gap) and the reverse direction (gt -> pred) finds them (e.g. bspline_solid:
forward 8.0e-3, reverse 1.14e-2, checked against an independent dense point cloud). (3) no tier
verdict at 0.001 mm is a pass for any morph (smallest error 2.0e-3); this is a result about the
morph, not about the method.
Mode 3 (correspondence, exact, no projection): max errors 6.5e-3 .. 4.1e-2 mm; tier verdicts
fail at 0.001 / 0.005 for all 12 cases; for the two affine cases the UB is rigorous
(control net) and gives `pass` at 0.010 / 0.050 / 0.100 for rigid / uniform expansion.
RMS (symmetric, area weighted, exact): 1.8e-4 .. 1.4e-3 mm; the Gauss-Legendre quadrature
uncertainty of the correspondence RMS (4x4 cells vs 6x6) was 2e-6 / 2e-5 / 2.6e-4 mm (flange
local_bump / shaft bending / aerofoil local_bump: 7% for a part with 4 large trimmed faces).

### Cost

Exact projection (callable engine): 1.9-2.6 ms per point (0.45-0.7 s per face with 144 nodes),
about 10 s for a 4000-point two-sided evaluation of an 18-face part; `BRepDistance` (OCC faces):
0.35 ms per point. Tessellated baseline for the same point count: mesh build 0.8-1.0 s plus
0.19-0.33 ms per point (part 1.1-2.0 s; the old `evaluate_synthetic` 6 s in total). Exact is 1.7-6.4
times slower per part but removes the 4e-3..1.6e-2 mm floor. Adaptive bracket (12 nodes per direction
start): 100-3000 projection evaluations per face (0.3-5 s), target-driven mode (`target=tier`)
stops as soon as `LB > target` or `UB <= target`. Timings were taken while another probe was
running 4 workers on the same machine (upper bounds).

## Recommended evaluation protocol per tier

Always: exact projections both directions (face-wise), correspondence for Mode 3, report the
bracket `[LB, UB]`, the certificate (max rho, count of uncertified points), the floor
(`floor_model.characteristics`), and the verdict from `floor_model.verdict`.

| tier | nodes per direction per face (median / p90 over E8 faces, to keep the second-order correction under 1/5 of the target) | method |
|---|---|---|
| 0.100 | 4 / 8 | GL 4x4x(3x3), exact projection; tessellation (chord 5e-3) would still be admissible |
| 0.050 | 4 / 11 | same; adaptive UB at 12 nodes is enough |
| 0.010 | 9 / 25 | 12 nodes + adaptive refinement with `target=0.010` |
| 0.005 | 13 / 36 | 16-24 nodes + adaptive refinement + ascent on the worst faces |
| 0.001 | 29 / 80 (max 167) | 32+ nodes, adaptive refinement, ascent from the top-k, dense (4x) check on the worst face; features narrower than two spacings invisible: require a smoothness check (M from the finest level) |

At 0.001 mm only float64 inputs placed within about 1e3 mm of the origin are meaningful
(float32 STL at 1e4 mm quantises to 5e-4); `not_resolvable` must be reported otherwise.
Affine fields: use the exact transformed B-Rep (`BRepDistance`) and the control-net bound; do not
need the callable engine (cross-checked to 4e-14).

## pythonocc APIs

Worked: `GeomAPI_ProjectPointOnSurf.Init(P, surf)` + `NbPoints/Distance(i)/Parameters(i)` (all
extrema), also on `Geom_OffsetSurface`; `BRepTopAdaptor_FClass2d(face, tol).Perform(gp_Pnt2d)`
(the `BRepClass_FaceClassifier` used by rsbench was not needed and not re-tested);
`Extrema_ExtPC` with `BRepAdaptor_Curve` (`Initialize(ad, a, b, tol)`, `Perform`, `NbExt`,
`SquareDistance`, `Point(i).Value()`); `brepbndlib.AddOptimal(shape, box, True, False)`;
`BRep_Tool.CurveOnSurface(edge, face)` (pcurve), `BRep_Tool.IsClosed(edge, face)` (seam test),
`breptools.UVBounds`; `brepgprop.VolumeProperties(S, props, Eps, OnlyClosed, SkipShared)` and
`SurfaceProperties(S, props, Eps, SkipShared)` (return an error estimate), `VolumePropertiesGK`;
`BRepBuilderAPI_GTransform`, `BRepBuilderAPI_Transform`.
Caveats: `BRepExtrema_DistShapeShape(vertex, solid)` returns 0 for points *inside* the solid
(pass a compound of faces for a surface distance); `BRep_Tool.Curve(edge)` returns a list
`[curve, first, last]`; `BRepPrimAPI_MakeCylinder` takes `gp_Ax2` (not `gp_Ax3`); the `Eps`
error estimate equals Eps when Eps > 1e-3; the forward evaluation of an `axial_elongation` case on the 13-face
flange (non-similarity affine field; the `GTransform` cross-check or the bounds, not isolated) did not
finish in 12 minutes and was replaced by a shaft `rigid` case (cylinder `GTransform` is covered by a test).

## Validation status

Validated: exact distances on 11 known-answer families (<= 4e-12, mostly 1e-15); the callable
engine against the OCC engine on exact transformed B-Reps (4e-14); stationarity certificate
(rho <= 5.2e-12 on every `exact_evaluate` projection, 0 uncertified in its 49,400 points); the engine never exceeded a
dense point-cloud distance (40x40 nodes, two E8 cases, both directions: 0 violations);
far-from-origin floor; Eps volume/area on closed forms.
Provisional: the heuristic upper bounds (second-order and adaptive) - validated on a synthetic
bump with a known truth and against dense references on 3 E8 cases, but a feature narrower than two
node spacings defeats them; global minimality of the projection feet (seed grid of 24x24, 3 starts;
no proof); the trim test for the control-net bound (probe points); RMS quadrature on trimmed cells
(first order, uncertainty reported); results for 12 val cases only (no dev sweep, no test parts);
timings under CPU contention; B-spline faces only (`convert` policy, no analytic faces tested
in the E8 demonstration, though the adapter supports them with finite-difference derivatives).

## Files

`occ_distance.py`, `param_surface.py`, `morph_adapters.py`, `evaluator.py`, `bounds.py`,
`bounds_synth.py`, `known_answer.py`, `numerics.py`, `floor_model.py`, `cost.py`, `e8_case.py`,
`run_probe.py`; tests: `tests/benchmarks/test_exact_eval_probe.py`.

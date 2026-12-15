# 15 — Early Mode 3 vertical slice: implementation plan

Deliverable 14. The plan for the first production code after Phase 3 approval (Phase 4 in
[14](14_implementation_roadmap.md)). **Not implemented in Phase 3.**

```text
original STEP + displacement CSV
  → geometric morphing
  → valid B-Rep solid
  → STEP export
  → independent validation
```

## 1. Purpose

The slice exercises every shared layer on the smallest useful path:
- kernel I/O and the topology index;
- tolerance context and floor;
- nodal input and validation;
- the face plan with analytic preservation;
- the joint morph solve;
- the topology-preserving update;
- strict validation;
- STEP export;
- the run report;
- the worker runner with progress and cancellation.

It resolves the main open risk, valid solids after morphing (R-01, R-02, R-21), before the
large Mode 1 pipeline is built on the same layers.

## 2. Scope

| In | Out |
|---|---|
| STEP input with one or more solids; CSV/TXT nodal files (Node ID, X, Y, Z, UX, UY, UZ) | Mode 1 and Mode 2 front ends |
| validation of units, coordinate system, correspondence, consistency | GUI |
| affine-exact path; keep-analytic path; B-spline morph with joint coupling and smoothing | feature recovery, IR feature graph |
| topology-preserving update; audited healing; strict predicate | NX/CATIA adapters |
| STEP AP242 export; JSON/Markdown report; BinTools/BREP artefacts | field composition utility (Phase 5) |
| exact self-validation at the job's target; `rsbench` evaluation against ground truth | performance tuning beyond the budgets |
| in-process and worker execution, cooperative and hard cancellation | |

## 3. Increments

Each increment ends with passing tests, a short measured report on dev/val, and a local
commit. The held-out test split is evaluated once, after VS5.

| Inc. | Content | Test data | Exit criterion |
|---|---|---|---|
| **VS0 — skeleton** | `core` (tolerance, issues, run context, cancel token), `kernel.io` (STEP read/write in mm, BinTools), `kernel.topology` (`TopologyIndex`), `morph.nodal_io` + `morph.validate` (promoted), `pipeline` in-process runner, `api.morph_cad` returning `FAILED` with a clear issue for everything not yet implemented, architecture dependency test | Phase 2 nodal examples incl. metre-scaled and offset files | all validator checks reproduced; dependency test passes |
| **VS1 — affine exact** | global affine test; `BRepBuilderAPI_Transform`/`GTransform` path; strict predicate; STEP export and round trip; exact self-validation | synthetic primitives and shaft/flange/disk under rigid motion and uniform expansion (dev/val) | criteria 4.4, 4.6, 4.7 (affine part), 4.10 |
| **VS2 — B-spline morph, single-patch topology** | association by exact projection; transfer with hold-out; fixed-$(u,v)$ solve with smoothing and refinement; topology-preserving update of B-spline faces including seams and degenerate edges | `bspline_solid`, `aerofoil` families under bending, torsion, local fields (dev/val) | valid closed solids on all dev/val cases of these families; accuracy at least E8 level |
| **VS3 — mixed analytic and B-spline** | face plan (keep analytic vs morph); joint coupling across analytic neighbours; pcurve re-projection on kept analytic faces; edge re-intersection for analytic pairs | `shaft`, `flange`, `disk`, `cover_plate` (dev/val) under all field types | criteria 4.5, 4.7, 4.9 on dev/val |
| **VS4 — complex topology and industrial parts** | inner wires, many-edge vertices, small faces; performance budgets; worker runner with progress, cancellation, crash reporting | `bracket` family; SimJEB val models with valid STEP and real FE fields | criterion 5.1 level on val; 4.11 |
| **VS5 — hardening and test run** | determinism check, golden reports, issue-code coverage, documentation; one evaluation on the held-out test split | test split, frozen configuration | the Phase 4 report: all criteria of [14 §2](14_implementation_roadmap.md) measured |

## 4. Design details fixed for the slice

From the B-Rep update probe ([06 §3, §8](06_brep_reconstruction_strategy.md)), which already ran
the path end to end on synthetic parts:

| Decision | Detail |
|---|---|
| update route | copy of the reference, or of its `NurbsConvert` result, with entities mapped by `MapShapes` index; `BRep_Builder.UpdateFace/UpdateEdge/UpdateVertex`; `RemoveUnusedPCurves` |
| edge curves | mean of the adjacent faces' material points along the fixed pcurves, interpolated over the original parameter range; snap to the intersection when all adjacent faces are kept analytic |
| pcurves on kept analytic faces | closed-form inverse evaluation, with the periodic branch anchored on the reference pcurve; seam partner translated by the period; degenerate pcurves at poles; fit checked and densified |
| tolerances | `ShapeAnalysis_Edge.CheckSameParameter` + vertex distances, 2 % margin |
| keep-analytic feedback | revert the face to B-spline when an adjacent edge or vertex exceeds its share; repeat |
| orientation pitfall | compensate `CurveOnSurface` on `REVERSED` faces |
| self-interference check | `BOPAlgo_ArgumentAnalyzer` with the self-interference setter (not `BOPAlgo_CheckerSI.HasErrors()`, which missed the cases) |
| first experiment of VS2 | resolve risk R-22 (flags on closed spline faces) by comparing periodic re-imposition, an independent embedding check and id-preserving seam splits on dev/val, before VS3 |
| baseline to beat | the probe: 24/24 valid closed solids with equal topology on the E8 test cases, 15/24 strict; median update time 0.26 s |

The probe's code is a reference for `kernel.update`, not a source to import ([12](12_prototype_reuse.md)).

## 5. What the slice must prove

1. A valid closed solid after morphing is the normal outcome on the synthetic families and on
   SimJEB parts with valid input STEP, not the exception.
2. Analytic faces survive where the target allows, and the reasons for each conversion are
   visible in the report.
3. The accuracy verdicts at all five tiers are resolvable on float64 inputs, and are
   resolvable or explicitly not resolvable on SimJEB fields with their stated precision.
4. The layers (`core`, `kernel`, `validation`, `pipeline`) need no Mode-3-specific changes to
   serve Modes 2 and 1 later. This is checked by review against [02](02_package_structure.md)
   at the end of VS5.

## 6. Risks specific to the slice

| Risk | Early signal | Response |
|---|---|---|
| valid-solid rate below target on mixed parts | VS3 dev/val rate | widen the B-spline fallback for faces adjacent to failing edges; tighten coupling weights; revisit the edge-curve construction |
| exact validation too slow | VS1–VS2 timings | closed-form analytic distances; lower densities for coarse tiers |
| SimJEB STEP files invalid in OCC (6 of 40) | VS4 import | excluded and listed, as in Phase 2; never "healed into" the test set |
| nodal data with coordinate offsets | VS0 validator | fatal `UNITS` issue; explicit transform option only by user configuration |

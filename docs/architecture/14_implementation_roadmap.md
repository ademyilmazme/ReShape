# 14 — Implementation roadmap and acceptance criteria

Deliverable 13. The order follows the risk: the valid-solid problem and the measurement floor
are resolved first, through the Mode 3 vertical slice ([15](15_mode3_vertical_slice.md)).
That slice builds the shared kernel, tolerance and validation layers that Modes 2 and 1 then
reuse. Each phase is gated by the user's approval, as before. **Nothing in this roadmap starts
before Phase 3 is approved.**

## 1. Phases

```mermaid
flowchart LR
    P4[Phase 4<br/>foundation + Mode 3 vertical slice] --> P5[Phase 5<br/>Mode 3 complete + Mode 2]
    P5 --> P6[Phase 6<br/>Mode 1 As-Is: R1/R2]
    P6 --> P7[Phase 7<br/>Mode 1 Design Intent: constraints, R3 features]
    P4 --> P8[Phase 8<br/>GUI on the public API]
    P7 --> P9[Phase 9<br/>NX and CATIA adapters]
```

| Phase | Scope | Builds | Depends on |
|---|---|---|---|
| **4** | foundation and the Mode 3 vertical slice | `core`, `kernel` (io, topology index, convert, exact queries, validity, topology-preserving update), `geometry.bspline`, `fitting` (free analytic refit), `morph`, `validation`, `pipeline` (in-process and worker runners), `api`, `cli`, architecture tests | Phase 3 approval |
| **5** | Mode 3 completion (industrial parts, SimJEB) | relative S4, per-node floor, robustness of the update on real parts, console summary | Phase 4 |
| **6** | Mode 2 (moved from Phase 5 by decision D3) | `reference` (registration, observability, correspondence, regularised field), Mode 2 pipeline on the Mode 3 tail | Phase 5 |
| **7** | Mode 1 As-Is: valid B-Rep (R1) and analytic recovery (R2) | `mesh`, `recon` (edges, segmentation, tangent boundaries, recognition, topology, edge geometry), `kernel.build` (shared-topology builder), E7 | Phases 4–6 (kernel, validation) |
| **8** | Mode 1 Design Intent: constraints and features (R3) | `fitting.constraints`, `features`, `ir.FeatureGraph`, replay verification | Phase 7 |
| **9** | GUI | `reshape_gui` (PySide6 + OCC V3d/AIS) on `api` and the worker runner | Phase 4 (API); grows with each mode |
| **10** | NX and CATIA adapters | `reshape_adapters.nx`, `.catia`, replay verification against STEP | Phase 8; vendor environments; Q25 |
| **11** | release hardening | packaging, user documentation of the CLI/API/GUI, end-to-end tests on all modes, version 1.0 | Phases 5–10 |

Renumbering (2026-12-15): Mode 2 moved to Phase 6 (decision D3), so Mode 1 As-Is, Design
Intent, GUI and adapters moved by one; Phase 11 (release hardening) was added. Phases 6–11
were approved in advance on 2026-12-15. The criteria below keep their original numbers (5.3–5.4
are measured in Phase 6, 6.x in Phase 7, 7.x in Phase 8, "Phases 8–9" in Phases 9–10).

## 2. Acceptance criteria

General rules for every phase:

- criteria are measured on **dev/val** while developing;
- the held-out **test** split is evaluated **once** at the end of the phase, with frozen
  configuration, and reported as is;
- numbers marked *provisional* are fixed on dev/val before the test run and recorded in the
  phase report. A test result is never used to move a threshold.

### Phase 4 — foundation and Mode 3 slice

| # | Criterion | Target | Basis |
|---|---|---|---|
| 4.1 | dependency rules | architecture test passes; only `kernel` (and, later, `reshape_gui` for display) imports `OCC` | [02 §3](02_package_structure.md) |
| 4.2 | test suite and lint | all tests pass (existing 159 + probe tests + new); ruff check and format clean | project rule |
| 4.3 | nodal input | every check of the Phase 2 validator reproduced; the metre-scaled and offset files rejected with `UNITS` issues | Phase 2 E8 inputs |
| 4.4 | affine fields (rigid, uniform expansion) on synthetic primitives and parts | 100 % valid closed solids; face types identical to the reference; max deviation from the exact transformed CAD ≤ 1e-6 mm | exact transform path |
| 4.5 | non-affine fields, synthetic families | strict success (S1–S7 of [06 §1](06_brep_reconstruction_strategy.md)) in ≥ 95 % of dev/val cases (provisional), and 100 % valid closed solids with equal topology (probe level: 24/24 test, 21/21 val, 42/42 dev; strict 15/24, limited by risk R-22); every non-successful case classified with an issue code | [06 §8](06_brep_reconstruction_strategy.md) |
| 4.6 | topology preservation | face/edge/vertex counts and ids equal to the reference in 100 % of successful cases | [05 §2](05_geometry_ownership.md) |
| 4.7 | analytic preservation | planes, cylinders, cones, spheres, tori kept under rigid motion and uniform expansion in 100 % of faces; kept analytic faces meet $0.5\tau$ on dense samples | requirement 5.2 |
| 4.8 | accuracy | per tier, verdicts with exact evaluation and [LB, UB] brackets; no `NOT_RESOLVABLE` caused by the measurement method for targets ≥ 0.001 mm on float64 inputs within 1e3 mm of the origin; `INCONCLUSIVE` verdicts below 5 % of cases at the job's tier after refinement (provisional) | [09 §7](09_validation_and_measurement.md) |
| 4.9 | accuracy against E8 | median Hausdorff to the exact field no worse than E8 (J + convert: 5.1e-3 mm on the same cases) while keeping analytic faces where accepted | E8 |
| 4.10 | STEP round trip | exported STEP re-imported: valid, same topology counts, deviation ≤ 1e-6 mm from the in-memory result | exchange |
| 4.11 | cancellation and progress | cancellation honoured within the latency budget of [10 §2](10_execution_performance_memory.md); progress monotone; a worker that exits abnormally reported as `KERNEL.CRASH` | runtime probe |
| 4.12 | determinism | two runs give identical decisions, ids and issue lists | [01 §5](01_context_and_principles.md) |

### Phase 5 — Mode 3 completion and Mode 2

| # | Criterion | Target |
|---|---|---|
| 5.1 | SimJEB real FE fields (val split, models with valid STEP) | valid closed solids in ≥ 90 % (provisional); held-out node error ≤ 0.3 % of the displacement (E8 level) |
| 5.2 | industrial-scale parts | runtime and memory within the budgets of [10 §4](10_execution_performance_memory.md) |
| 5.3 | Mode 2 shape accuracy | two-sided distance between result and STL within the target on dev/val |
| 5.4 | Mode 2 observability | every face's slippable motions reported; tangential displacement never counted in displacement verdicts; registration ambiguity flagged on turned parts (known-answer cases) |
| 5.5 | hot/cold labels | direction and semantics recorded in every report; a `REVERSED_APPROXIMATION` field always produces its warning |

### Phase 6 — Mode 1 As-Is (R1, R2)

| # | Criterion | Target |
|---|---|---|
| 6.1 | sharp edges | F1 ≥ 0.99 on synthetic test parts (E2 level: 0.996) |
| 6.2 | segmentation accuracy (triangle level) | above the E3 baseline (0.934, tessellation-aware partition) by a margin fixed on dev/val (provisional ≥ 0.96) |
| 6.3 | surface-type accuracy | above the E3 oracle baseline (0.725) by a margin fixed on dev/val (provisional ≥ 0.90); vertex-only decisions never used |
| 6.4 | tangent boundaries | boundary placement within the contested band; per-boundary recall reported (no baseline exists: the local classifier scored F1 0.09) |
| 6.5 | valid solids (E7) | ≥ 90 % of synthetic test parts (provisional) as valid closed solids within the Standard tier; ABC subset rate reported, with labels from STEP (PD-2) |
| 6.6 | accuracy | two-sided distance to the input mesh within the target where resolvable |

### Phase 7 — Mode 1 Design Intent (R3)

| # | Criterion | Target |
|---|---|---|
| 7.1 | constraint acceptance | false acceptance below the fixed-threshold baseline (E6: 0.020 vs 0.094) on dev/val; test once |
| 7.2 | feature recovery | per-feature precision/recall on synthetic parts with feature ground truth; only replay-verified features counted |
| 7.3 | replay | every delivered FeatureGraph replays to a valid solid within the target of the R1 solid |

### Phases 8–9

GUI and adapters are planned when their phase is approved. Their acceptance criteria:

- the GUI calls only the public API;
- the GUI stays responsive during jobs;
- an adapter's native replay matches the STEP within the target, part by part.

## 3. Engineering practices per phase

- **Tests first for promoted code** ([12 §4](12_prototype_reuse.md)). Every issue code has at
  least one test ([08 §6](08_errors_and_diagnostics.md)).
- **Fast and slow tests.** The fast suite stays under about one minute. Slow benchmark runs
  are marked and run before each phase report.
- **Logically separated local commits** on `Development`; push only after approval.
- **Phase report** with the measured criteria, failures, limitations and the next decisions.

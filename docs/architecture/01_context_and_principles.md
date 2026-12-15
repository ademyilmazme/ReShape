# 01 — Context, requirements and principles

Phase 3 designs the production architecture of ReShape. This document fixes what the
architecture must achieve and the rules every later document follows. It builds on the
research record ([research index](../research/00_research_index.md)), in particular the
methodology ([11](../research/11_proposed_reconstruction_methodology.md)), the benchmark
specification ([19](../research/19_benchmark_specification.md)) and the Phase 2 evidence
([20](../research/20_phase2_experiments.md), [21](../research/21_phase2_completion_report.md)).

## 1. Established project decisions

These were decided by the user (2026-12-15). They are fixed inputs to the architecture and are
not reopened.

| # | Decision |
|---|---|
| PD-1 | No further dataset downloads (in particular no ABC `obj`, CC3D or SHREC 2022). Benchmarks use the existing ABC, Fusion 360 Gallery, SimJEB, Fit4CAD, Thingi10K subsets and the synthetic generator. |
| PD-2 | Where triangle-level ground truth is missing (ABC `stl2`), independently generated synthetic ground truth is used and the limitation is documented. |
| PD-3 | Five configurable accuracy targets: 0.001, 0.005, 0.010, 0.050 and 0.100 mm (absolute, relative to the model size, or both). They are targets, not guaranteed tolerances. |
| PD-4 | ReShape performs no FEM, thermal, structural or inverse thermo-mechanical analysis. |
| PD-5 | Hot-to-cold and cold-to-hot workflows use the same geometric displacement-transfer algorithm. |
| PD-6 | Externally supplied displacement vectors are applied as given; ReShape never reverses them automatically. The direction (hot-to-cold, cold-to-hot) and the field semantics are recorded labels. |
| PD-7 | Mode 3 input: CSV/TXT with Node ID, X, Y, Z, UX, UY, UZ. Units, coordinate system, correspondence and consistency are validated before use. |
| PD-8 | Three modes (§2), two intents (Design Intent, As-Is). Intents are not modes. |
| PD-9 | The kernel is OpenCascade through pythonocc-core; direct dependencies stay as agreed (pythonocc-core, NumPy, SciPy, trimesh, rtree, PySide6, pytest, pytest-cov, ruff). New dependencies need demonstrated necessity and approval. |

## 2. Modes and intents

| Mode | Input | Output | Success means |
|---|---|---|---|
| **1 — Mesh Reconstruction** | STL (CAD export, scan, deformed mesh) | B-Rep solid; editable parametric features where feasible | valid closed solid within the accuracy target; features only when verified by replay |
| **2 — Reference-Assisted Reconstruction** | original CAD + deformed STL | deformed CAD with the reference topology and face identities | valid closed solid within the target against the STL; observability limits reported |
| **3 — CAD Morphing** | original CAD + nodal coordinates + displacement vectors | deformed CAD with the reference topology | valid closed solid within the target against the transferred field |

**Intents.** *Design Intent* idealises: constraints enforced, analytic types preferred,
deviations from the input reported. *As-Is* preserves the input geometry: analytic types only
where a free fit meets the target, never constrained to nominal parameters. Mode 1 supports
both intents. Modes 2 and 3 are As-Is by nature; an optional idealisation step may follow,
and it reports what it removes.

For solid workflows the only success is a **geometrically accurate, valid, closed B-Rep
solid** ([06 §1](06_brep_reconstruction_strategy.md)). An invalid solid, an open shell, a
collection of faces or a triangulated approximation is never reported as a successful CAD
reconstruction, whatever else is delivered with it.

## 3. Four levels of recovery (Mode 1)

Requirement 5.7 distinguishes four results that are often conflated. The architecture keeps
them apart in data, reports and acceptance criteria.

| Level | Result | Claim made | Verified by |
|---|---|---|---|
| R1 | valid B-Rep | the solid is valid and within the target of the input | strict validity predicate + two-sided distance |
| R2 | analytic surface recovery | each face has the simplest surface type that meets the target, with the type decision's evidence | per-face fit report, facet-consistency test |
| R3 | editable parametric features | a feature graph whose replay reproduces the R1/R2 solid within the target | replay through the kernel and comparison |
| R4 | design history | **not claimed.** A mesh does not determine the original feature order or modelling choices. ReShape delivers one plausible history (R3) and says so. | — |

R3 is optional for every run; a run that stops at R1 or R2 is complete if it says so.

## 4. Quality attributes

| Attribute | Meaning for ReShape | Where addressed |
|---|---|---|
| correctness | never report a success that is not a valid solid within the target; never report a precision the measurement cannot resolve | [06](06_brep_reconstruction_strategy.md), [09](09_validation_and_measurement.md) |
| robustness | every failure is explicit, classified and localised to entities; fallbacks are recorded | [08](08_errors_and_diagnostics.md) |
| determinism | same inputs, configuration and environment give bitwise-identical decisions and reports, apart from timings | §5, [10](10_execution_performance_memory.md) |
| maintainability | small modules with one owner, one dependency direction, no framework | [02](02_package_structure.md) |
| CAD independence | the core knows nothing about NX, CATIA or PySide6 | [02](02_package_structure.md), [03](03_data_models_and_contracts.md) |
| scalability | linear-time mesh stages, bounded memory per million triangles, process-level parallelism | [10](10_execution_performance_memory.md) |
| testability | each stage callable alone with in-memory inputs; benchmark harness outside the core | [09](09_validation_and_measurement.md) |
| explainability | every heuristic decision logged with the quantity that drove it | [08](08_errors_and_diagnostics.md) |

## 5. Architectural principles

1. **One geometry kernel, one numerical core.** OpenCascade does exact geometry, topology,
   healing, validity and exchange. NumPy/SciPy do fitting, segmentation and morphing
   numerics; per-point OpenCascade calls through the wrapper are about 10⁴× slower than
   vectorised NumPy ([13 §3](../research/13_technology_compatibility.md)) and never sit inside
   optimisation loops.
2. **Only one package imports OpenCascade** (`reshape.kernel`). Everything else works on
   plain data (NumPy arrays and frozen dataclasses), which keeps the numerical code testable
   without the kernel and confines OCC lifetime and threading rules to one place.
3. **Dependencies point one way:** foundation → data → numerics → kernel → mode front ends →
   pipeline → interfaces ([02 §3](02_package_structure.md)). No cycles, no upward imports.
4. **Functions over frameworks.** Stages are plain functions with explicit inputs, outputs and
   a run context. Classes hold data or wrap a kernel resource. No plugin registry, dependency
   injection container, event bus or abstract factory unless a concrete second
   implementation exists.
5. **Immutable data between stages.** Stage outputs are frozen dataclasses and read-only
   arrays. OCC shapes are never mutated after they leave the stage that built them
   ([05](05_geometry_ownership.md)).
6. **Measure, do not assume.** Tolerances come from measured deviations bounded by the
   tolerance model ([07](07_tolerance_strategy.md)); acceptance compares measured errors with
   targets and with the measurement floor.
7. **Fail loudly, recover visibly.** A fallback (sewing, healing, B-spline instead of
   analytic, faceted patch) is recorded as an issue with the measured quantity; healing may
   not hide geometric error or change topology silently.
8. **Topology is preserved when it is known.** Modes 2 and 3 update the geometry of the
   reference B-Rep in place of rebuilding faces and sewing them
   ([06](06_brep_reconstruction_strategy.md)).
9. **Evaluation is independent.** The benchmark framework (`rsbench`) never imports the
   reconstruction algorithms; ground truth is never produced by the algorithm being
   evaluated ([09 §6](09_validation_and_measurement.md)).
10. **Research stays separate.** `research/prototypes/` remains isolated; production code is
    re-implemented from the prototypes' findings, with tests, not imported from them
    ([12](12_prototype_reuse.md)).
11. **Determinism.** No unseeded randomness, no dependence on dictionary or set iteration of
    unordered kernel objects, stable entity ordering (`TopExp.MapShapes` order), and
    thread-count-independent numerics where results are compared.

## 6. Scope of Phase 3

Phase 3 delivers documentation and three feasibility probes
([research/prototypes/brep_update](../../research/prototypes/brep_update/README.md),
[exact_eval](../../research/prototypes/exact_eval/README.md),
[runtime_probe](../../research/prototypes/runtime_probe/README.md)). It does not implement the
production package or the Mode 3 vertical slice ([15](15_mode3_vertical_slice.md)), which
start after approval.

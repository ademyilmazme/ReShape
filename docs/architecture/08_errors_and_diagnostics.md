# 08 — Error handling, failure classification, logging and recovery

Deliverable 7. Failures must be explicit, diagnosable and testable (requirement 6). An
error that is caught, healed or worked around still leaves an `Issue` record with the
measured quantity that triggered it.

## 1. Failure classes

| Prefix | Class | Examples | Typical severity | Recoverable inside the run? |
|---|---|---|---|---|
| `INPUT` | input files | unreadable STL/STEP, empty mesh, wrong columns, non-finite values | fatal | no |
| `UNITS` | units and frames | declared units contradict the CAD scale; coordinate system offset or rotated | fatal (Mode 3), unless the job states an override | no (needs user decision) |
| `NODAL` | displacement data | duplicate IDs, nodes off the CAD, uncovered faces, inconsistent edge nodes, outliers | error/warning per check | partially (outliers excluded if configured, always reported) |
| `TOLERANCE` | target vs floor | target below floor | warning; final status `NOT_RESOLVABLE` | n/a |
| `MESH` | mesh validity | non-manifold edges, open boundaries, inconsistent orientation, degenerate triangles | warning/error | yes: split, orient, shell output |
| `RECOGNITION` | segmentation and types | ambiguous type, no type within tolerance, freeform fallback | info/warning | yes (fallback recorded) |
| `FIT` | numerics | non-convergence, ill-conditioning, residual above the share | warning/error | yes (restart, simpler type, split) |
| `TOPOLOGY` | topology graph | identity violation, valence ≥ 4 mismatch, open loop | error | yes (re-segment, ILP repair) |
| `BREP` | construction and update | missing pcurve, wire not closed, entity tolerance above budget, free edges, wrong orientation | error | yes (rebuild entity; sewing fallback) |
| `HEAL` | healing audit | topology changed by `ShapeFix`, tolerance growth above $\tau_{\text{heal}}$ | error | no: the result fails |
| `KERNEL` | OpenCascade | `Standard_Failure` raised, builder `IsDone()` false, native crash of the worker | error/fatal | per call; a crash ends the job |
| `VALIDATION` | strict predicate and accuracy | invalid solid, self-intersection, error above target | fatal for the success status | no |
| `REFERENCE` | Mode 2 | ill-conditioned registration, topology mismatch, unobservable motion | warning/fatal | partially |
| `MORPH` | Mode 3 | chained reference, reversed-approximation field, analytic face rejected | info/warning | yes |
| `RESOURCE` | budgets | memory or time budget exceeded | fatal | no |
| `CANCELLED` | user | cancellation requested | — | no |
| `INTERNAL` | bugs | broken invariant, unexpected exception | fatal | no |

Codes are `PREFIX.NAME` strings (e.g. `BREP.ENTITY_TOL_EXCEEDED`), listed in one module
(`reshape.core.issues`) with a description and a hint. Each code has at least one test that
produces it ([14 §3](14_implementation_roadmap.md)).

## 2. Exceptions and issues

```text
ReShapeError(code, issue)            base; carries the Issue that describes it
├── InputError                       INPUT, UNITS, NODAL (fatal checks)
├── NotResolvableError               raised only where a stage cannot proceed below the floor
├── NumericalError                   FIT
├── GeometryError / TopologyError    RECOGNITION, TOPOLOGY, BREP
├── KernelError                      KERNEL: wraps the OCC exception text, operation and entities
├── ValidationError                  VALIDATION, HEAL
├── ResourceExceeded                 RESOURCE
├── Cancelled                        CANCELLED
└── InternalError                    INTERNAL
```

- **Issues vs exceptions.** A recoverable event is an `Issue` appended to
  `ctx.diagnostics`. An unrecoverable event raises. The pipeline converts exceptions into
  the final `RunResult` (status `FAILED` or `CANCELLED`) with every issue collected so far.
  The public API never raises for a failed reconstruction; it raises only for misuse, such as
  invalid arguments.
- **Kernel calls.** All OCC calls happen in `kernel`, inside a small wrapper that
  1. checks `IsDone()`/status flags;
  2. converts any exception into `KernelError` with the operation name and the entity ids.
     OCC errors arrive as `RuntimeError`/`TypeError` whose text starts with
     `OpenCASCADE Error [Name]`, and pythonocc's `ClassNotWrappedError` derives from
     `BaseException`, so it is caught explicitly
     ([10 §1](10_execution_performance_memory.md));
  3. validates the produced sub-shape where cheap.

  A builder that "succeeds" with an invalid result is treated as a failure.

## 3. Recovery ladders

Recovery is a fixed, ordered ladder per situation. Each rung is recorded. When the ladder is
exhausted the stage raises.

| Situation | Ladder |
|---|---|
| fit fails or is ill-conditioned | refit from alternative initial values → simpler type within tolerance → parameters fixed from relations → split request → freeform region |
| topology identity violated | ILP label repair → re-segment the region pair → fail |
| entity invalid after build (Mode 1) | rebuild the entity (pcurve recomputation, SameParameter) → constructive edge instead of intersection → freeform face with frozen boundary → faceted local patch sharing the boundary edges, flagged as `BREP.FACETED_PATCH` (the result can never be `SUCCESS` for an analytic/freeform requirement) → fail |
| entity invalid after update (Modes 2/3) | re-solve the face with higher refinement → B-spline instead of kept analytic for that face → edge refit with tighter coupling → fail. No sewing fallback by default ([06 §2](06_brep_reconstruction_strategy.md)) |
| shell open after build | sewing at $\tau_{\text{sew}}$ (audited) → `BOPAlgo_MakerVolume` route → fail |
| healing needed | audited `ShapeFix` within $\tau_{\text{heal}}$; topology or tolerance change → fail |
| kernel exception on one face | retry that face with the next rung; never skip the face |

Forbidden recoveries: dropping a face, sewing with a tolerance above $\tau_{\text{sew}}$,
reporting a shell or compound as a solid, raising a target to make a part pass, and catching
`Exception` without recording an issue.

## 4. Logging

- Standard library `logging`; loggers named `reshape.<package>.<stage>`. The library only adds
  a `NullHandler`. Handlers are attached by the CLI, the GUI or the worker runner.
- Context (job id, stage, entity id) travels with each record through `extra`/`LoggerAdapter`.
  The worker runner writes JSON Lines (`job.log.jsonl`) and forwards records to the parent
  process for display.
- Levels: `DEBUG` for numerical traces (off by default); `INFO` for stage boundaries and
  decisions; `WARNING` and `ERROR` mirror issue severities. Decisions are logged once, as
  issues, not repeated in free text.
- No personal data or absolute user paths in reports meant for sharing. Reports store input
  file names and checksums; full paths go only to the local log.

## 5. Crash isolation and recovery

- A native crash inside OpenCascade (access violation, stack overflow) cannot be caught in
  Python. The worker-process runner ([10 §2](10_execution_performance_memory.md)) contains
  it:
  - the parent detects the abnormal exit code;
  - it reads the last progress or heartbeat record (stage, entity);
  - it reports `KERNEL.CRASH` with that location.

  The GUI and batch drivers survive.
- **Resume.** With checkpoints on, a failed or cancelled job can restart from the last
  completed stage if the input checksums and the configuration hash match. The resumed run
  records that it resumed.
- **Reproduction bundle.** On failure the runner can write the inputs' checksums, the
  configuration, the environment record and the last checkpoint. Together they reproduce the
  failure in a test.

## 6. Testability

- **Failure injection.** `kernel` wrappers accept a test-only fault hook, so tests can force a
  builder failure or an exception at a named operation and check the ladder and the final
  status.
- **Golden reports.** Representative runs on synthetic parts store their decision sequence and
  issue codes, not timings. Determinism is checked by comparing these across runs.

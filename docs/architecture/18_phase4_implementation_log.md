# 18 — Phase 4 implementation log

Implementation log and architecture deviations, Phase 4

Each entry records what the implementation evidence forced and why. Entries that change a
rule or a contract of documents 01-15 are marked **deviation**; the others record decisions
that fill a gap the documents left open.

## VS0

Production skeleton: `core`, `kernel` (I/O, topology index, exact queries, tessellation),
`mesh` (nearest-triangle index), `morph` (nodal input and validation), `validation` (stub),
`pipeline` (in-process Mode 3 runner), `api`, `cli`, architecture test. Morphing is not
implemented: a run ends `FAILED` with `PIPELINE.STAGE_NOT_AVAILABLE` after validation.

### Deviations

| # | Document | Deviation | Reason |
|---|---|---|---|
| 1 | 08 section 1 | New issue prefix `PIPELINE` | the VS0 requirement names `PIPELINE.STAGE_NOT_AVAILABLE`; none of the 17 prefixes of 08 describes stage orchestration |
| 2 | 03 section 8, 02 | `FieldSemantics` is defined in `core.config` and re-exported by `morph` | `Mode3Options` (core) holds the semantics label and core must not import `morph` |
| 3 | 02 section 3 | the dependency table allows `cli -> api` (besides `cli -> pipeline`) | the CLI then cannot diverge from the public functions; the alternative was duplicating the option handling of `api` |
| 4 | 02 section 3 rule 4 | `api.check_nodal_file` is a thin call to the new `pipeline.check.check_nodes` | `api` and `cli` only call `pipeline`; the read-and-validate logic had to live there |
| 5 | 03 section 7 | `ShapeHandle.copy_for_update()` returns a `ShapeHandle` (deep copy, `BRepBuilderAPI_Copy` with geometry copied, no triangulation), not a `ShapeEditor` | VS0 has no writer; the `ShapeEditor` is introduced in VS1 with the first builder. The copy shares no `Geom_*` object with the reference (tested by editing a plane of the copy) |
| 6 | 03 section 9 | `RunResult` has an extra optional field `nodal` (the `NodalValidationReport`); `RunContext.tolerances` is optional until the characterise stage has run; `ValidationSummary` is a minimal container in `validation.summary` | the nodal report must reach API users; the context exists before the tolerances can be computed; the strict predicate arrives in VS1 |
| 7 | 03 section 1 | `ShapeHandle` and `TopologyIndex` use identity equality (`eq=False`) | they hold OCC objects whose Python `==` is orientation-sensitive and whose hash is address-based (05 section 6) |
| 8 | 05 section 2 rule 7 | location flattening bakes each located compound child with `Located(identity)` + `BRepBuilderAPI_Transform(child, location, copy=True)` | measured in this increment: `BRepBuilderAPI_Transform` with an *identity* transformation and copy leaves the face locations in place, so the documented one-liner does not flatten |
| 9 | 10 section 1 | no sampler thread for peak memory; memory is read at stage boundaries (working set, lifetime peak working set) | a Python thread cannot run while an OpenCascade call holds the GIL, so the rsbench sampler would measure nothing during kernel calls. The peak is a lifetime peak of the process; the worker runner (VS4) makes it per job |

### Decisions that fill gaps

- **STEP schema.** `write.step.schema = AP242DIS` is the writer's AP242 value; it is accepted only after
  a `STEPControl_Writer` has been constructed (before that every `SetCVal` returns false). If it is
  rejected the writer falls back to `AP214IS`; `StepWriteInfo.schema` reports the schema used.
- **OCCT version.** pythonocc 8.0.1.2 exposes no OCCT version call. The environment record takes
  `occt` from the `Open CASCADE STEP processor` string of a STEP header written at run time.
- **Console noise.** `quiet_occ` lowers OpenCascade's message printer to the highest gravity around
  STEP/BREP/BinTools calls (STEP transfer statistics). Some BinTools failures still print once from C++.
- **Severity mapping of the nodal checks.** Fatal: unit or coordinate-system mismatch (`UNITS.*`),
  far nodes above the fail fraction and face coverage below the fail level (`NODAL.*`), duplicate
  ids, non-finite values. `NODAL.DISPLACEMENT_TOO_LARGE` and a median offset above the fail level
  are errors (08: "error/warning per check"). The pipeline stops only on fatal issues; errors stay in the
  report for later increments to act on.
- **Declared units.** The file comment `# units: ...` is compared with the factor that was applied.
  A user-declared `unit_factor` is applied and recorded (`UNITS.FACTOR_APPLIED`, info); a mismatch is
  fatal (`UNITS.DECLARED_MISMATCH`); a unit-ratio hint only suggests the factor to declare.
- **Default `max_check_nodes`** is 100 000 (Phase 2: 200 000), because the exact nearest-triangle
  queries run in a Python loop; larger node sets are checked on a seeded random subset and an info
  issue says so.
- **`Mode3Options`** accepts strings for `semantics` and `direction` and validates them.
- **Tests** use unique file names across `tests/` (no `__init__.py`: a `tests/reshape` package would
  shadow `src/reshape`), and the test files carry `# ruff: noqa: PT018, PT011` as `test_deform.py` does.

### Findings in promoted code (details in the module docstrings)

- `exact_eval/occ_distance.py`: prefilter boxes were computed with `AddOptimal(..., True, False)`;
  the second positional argument is *useTriangulation*, so tessellated shapes got inscribed boxes that
  can skip the nearest face. Fixed; regression test in `test_kernel_queries.py`.
- `rsbench.deform.validate._exact_distance` calls `BRepExtrema_DistShapeShape` on the solid, which
  returns 0 for a node inside the material. The production sample uses the face-based engine. `rsbench`
  is untouched (benchmark independence); the cross-test shows identical statuses on all Phase 2 scenarios.
- `rsbench.deform.nodal_io`: a `;` file with decimal commas was taken for a comma file. The delimiter
  is now chosen by the highest column count on the first data line.
- `trimesh`-free point-triangle distance: the vectorised region test is 0/0 for zero-area triangles;
  they are treated as segments (cross-tested against `trimesh.triangles.closest_point`).
- `tessellate` must not run on the reference: `BRepMesh_IncrementalMesh` attaches the triangulation to the
  shape in place (rsbench's `tessellate` does, which also leaked into a shared test fixture). Production
  tessellates a copy.

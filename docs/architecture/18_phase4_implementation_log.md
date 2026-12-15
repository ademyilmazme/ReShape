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

## VS1 (reduced scope)

Affine exact path of Mode 3: `morph.affine` (rigid and similarity fits), `kernel.transform`
(`BRepBuilderAPI_Transform` on a deep copy), `kernel.checks` / `kernel.selfint` (measurements
behind S1-S6; S4 behind `check_self_interference`), `validation.strict` (S1-S6),
`validation.deviation` (S7 against the nodal field), `validation.roundtrip` (criterion 4.10),
`pipeline.affine_path`, and the independent evaluator `rsbench.mode3_bench` +
`rsbench.metrics.exact` driven by `benchmarks/scripts/run_mode3_bench.py`.

### Deviations

| # | Document | Deviation | Reason |
|---|---|---|---|
| 1 | 06 section 3 step 2, VS1 row of 15 | no `GTransform` / general-affine path; only rigid and similarity fits are tried. A field that neither reproduces within `0.5 tau` is "non-affine" and ends `PIPELINE.STAGE_NOT_AVAILABLE` ("non-affine morphing is not available in this build") with the affine residuals | measured in this increment: `BRepBuilderAPI_GTransform` converts **every** face, planes included, to B-spline (box, cylinder, sphere: all `bspline`), which contradicts analytic preservation (06 section 4). General affine fields go to the B-spline path (VS2/VS3), where a plane can be kept analytic by the face plan |
| 2 | 08 section 1 | new prefix `IO` (for `IO.STEP_ROUNDTRIP_MISMATCH`, named by the VS1 requirement) | none of the 17 + `PIPELINE` prefixes covers export |
| 3 | 06 section 1 S5 | for the re-imported STEP shape S5 compares order-independent invariants (counts, face type and wire count multiset, edge incidence multiset, vertex valence), not ids by `MapShapes` index | measured: STEP re-import renumbers entities for some shapes (box, sphere). Vertex positions are matched by `MapShapes` order and verified, else by nearest neighbour (reported). In-memory S5 (result against reference) compares ids and adjacency by index |
| 4 | 14 criterion 4.10 | the round-trip deviation is the maximum **vertex** position difference (<= 1e-6 mm) plus volume and area relative difference, not a two-sided Gauss-Legendre surface sampling | reduced scope; vertex agreement says nothing between vertices. Dropped sampling is a gap for VS2 |
| 5 | 09 section 2 | accuracy verdict (S7) uses `Measurement`s with basis `exact` at the nodes (nodal misfit and node-to-result distance). It is a statement about the nodes; between nodes no claim is made and the report says so. If more than `max_check_nodes` nodes exist the distance is evaluated on a seeded subset and the maximum is then a lower bound (UB = inf) | the nodal field is the only definition of the target |
| 6 | 03 section 9 | `RunResult.status` is `SUCCESS` only if S1-S6 pass, the accuracy verdict at the target is `PASS` **and** the STEP round trip passes. Verdict `INCONCLUSIVE`/`NOT_RESOLVABLE` gives `NOT_RESOLVABLE` (result files kept); strict, accuracy `FAIL` or round-trip failure gives `FAILED` with outputs renamed `partial_*` | a result that cannot be exchanged is not a deliverable |
| 7 | 07 section 3 | a target below the kernel entity tolerance (e.g. 1e-9 mm) fails S6 (`0.25 tau` < 1e-7 mm) and the run is `FAILED`, not `NOT_RESOLVABLE`; tolerances are never relaxed | strict validation is never weakened. `NOT_RESOLVABLE` with a valid solid arises when the floor is raised by the input (e.g. `input_uncertainty_mm`) |
| 8 | VS0 `nodal_report` | new check status `skipped`; when `UNITS.SCALE_MISMATCH` fires the `coordinate_system` check reports "not evaluated: scale mismatch" (skipped, no `UNITS.COORDINATE_SYSTEM` issue) | the bbox-centre shift of a wrong-scale node set is meaningless (VS0 review finding). The Phase 2 cross-test expects `skipped` for the metre and inch scenarios |
| 9 | VS0 tests | the VS0 pipeline/API/CLI tests that expected `STAGE_NOT_AVAILABLE` now use a bending field (`part_bent`), because the uniform-expansion fixture is affine and now succeeds | behaviour change of this increment |

### Decisions that fill gaps

- **Affine test.** Fit on the training nodes (seeded hold-out, `holdout_fraction`, at least 8
  training nodes), centred and scaled by one common length; rigid by Kabsch, similarity by
  Umeyama. The selected model is the simplest whose maximum residual over *all* nodes is within
  `0.5 tau`. Collinear nodes are "not identifiable" (non-affine, noted in the report).
- **Transform.** The rotation goes through a `gp_Quaternion` so the `gp_Trsf` is exactly
  orthogonal; the matrix read back from the `gp_Trsf` (scale included) is what the data misfit
  is measured against. Reference integrity: SHA-256 of the BinTools bytes before and after
  (`REFERENCE.MUTATED` if different).
- **Artefacts** stay under `outputs/` (`result.step`, `result.brep`; `partial_` prefix when the
  run is `FAILED` after a shape exists).
- **S4.** A flag fails S4 (`VALIDATION.SELF_INTERFERENCE_FLAGGED`); an analysis error is
  `error` and also fails (never reported as clear). Closed B-spline faces can be false positives
  (R-22); none occurred on the analytic primitives of VS1. The parallel study refines this in VS2.
- **Benchmark.** Each case runs in its own worker process (hard timeout, default 300 s, a
  `timeout` row is never retried), rows are appended to JSONL as they finish, finished case ids
  are skipped, the job budget is 30 min, at most 2 workers. The "named" solids are fixed
  known-answer constructions with no dataset split (`fixed`); synthetic parts are the first dev
  and the first val part per primitive family (test parts are rejected).
- **Evaluator independence.** `rsbench.mode3_bench` never imports `reshape`; it runs the product
  through `python -m reshape morph`. The sampled two-sided distance is a lower bound only
  (`basis="estimated"`, upper bound `None`).

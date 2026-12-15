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

## VS2

Non-affine Mode 3 morph for B-spline faces: `geometry.bspline` (NumPy rational B-splines, exact
knot insertion, clamping + degree elevation by collocation), `kernel.convert` (NurbsConvert of a
reference copy, order verified, patches, pcurve samples, G1 flags), `kernel.projection` (exact
node-to-face projection, result-face evaluations, edge-curve deviation, normal jumps),
`kernel.update` (topology-preserving update), `kernel.selfint` + `validation.selfint` (S4 =
independent three-valued check), `morph.associate`, `morph.solve`, `morph.transfer`,
`pipeline.conclude` (shared validation tail), `pipeline.morph_path`, `rsbench.mode3_vs2`.

### Deviations

| # | Document | Deviation | Reason |
|---|---|---|---|
| 1 | 03 section 9 | new run status `INCONCLUSIVE` (CLI exit 3, as `NOT_RESOLVABLE`): S1-S3, S5, S6, round trip and accuracy do not fail, but S4 (in memory or after the STEP round trip) is inconclusive. The result files are kept (no `partial_` prefix) | the independent S4 check is three-valued; `inconclusive` must never be upgraded to a pass nor reported as a failure of the geometry |
| 2 | 06 section 1 S4 | S4 is the independent check of the S4 study (frozen rule v3, parameters unchanged): `clear` passes, `intersecting` fails with the witness (`VALIDATION.SELF_INTERFERENCE_FLAGGED`), `inconclusive` gives S4 status `inconclusive` (`VALIDATION.SELF_INTERFERENCE_INCONCLUSIVE`, warning). The kernel `BOPAlgo_ArgumentAnalyzer` result is reported next to it; a kernel flag with an independent `clear` is `VALIDATION.KERNEL_SI_FALSE_POSITIVE` (info). Applied to the affine path as well | study: kernel 41/168 false positives on valid shapes, `CheckerSI` 23/23 false negatives; the independent check 0 false `intersecting`, 0 `clear` on intersecting shapes |
| 3 | 03 section 8 (`Mode3Options` defaults) | `holdout_fraction` 0.1 -> 0.2, `smoothing` 1e-4 -> 0.1, `coupling_weight_g0` 1 -> 10, `coupling_weight_g1` 0.1 -> 1 (E8 tuned values); `refinement_max_rounds` is not used (the E8 density rule with a 40-span cap is) | the VS1 placeholders were not the validated research values; E8: smoothing 0.1 required, about 4 nodes per pole, `lam0` 10, `lam1` 1 |
| 4 | 14 criterion 4.10 (VS1 #4) | round-trip volume/area agreement is tolerance-aware: within `max(1e-6 rel, A t)` and `max(1e-6 rel, L t)` (`t` = largest entity tolerance of the in-memory result, `A` area, `L` total edge length); vertex deviation stays <= 1e-6 mm | measured: the STEP reader re-derives edge geometry within the entity tolerances (aerofoil, bending 0.1 mm: edge tolerance 1.8e-3 -> 6.4e-4 mm after re-import, volume 6e-6 relative = mean shift 1e-5 mm, vertices 7e-12 mm) |
| 5 | 02 section 3 | new package `geometry` (allowed edges unchanged: `kernel -> geometry -> core`); the per-node misfit lives in `morph.associate` because `pipeline` may not import NumPy | the table already lists `geometry`; it had no module |
| 6 | 08 section 1 | new codes `MORPH.NODES_UNASSOCIATED`, `MORPH.FACES_WITHOUT_NODES`, `MORPH.ARTIFICIAL_SAMPLES`, `MORPH.TYPES_CONVERTED`, `VALIDATION.SELF_INTERFERENCE_INCONCLUSIVE`, `VALIDATION.KERNEL_SI_FALSE_POSITIVE`. `PIPELINE.STAGE_NOT_AVAILABLE` stays registered but is no longer issued for non-affine fields | VS2 requirements |
| 7 | 06 section 4 | every face of a non-affine morph is a B-spline (`MORPH.TYPES_CONVERTED`, info); analytic preservation is not claimed. `morph.transfer.FacePlan` is the per-face hook for VS3 | VS2 scope |
| 8 | VS0/VS1 tests | tests that expected `STAGE_NOT_AVAILABLE` for the bending fixture now expect `SUCCESS` (one full run each in API, CLI and pipeline tests) or cancel at the `convert` stage through a progress sink when they only test input plumbing | behaviour change of this increment; keeps the suite fast |

### Decisions that fill gaps

- **Association.** A node belongs to every face whose exact distance (interior foot inside the
  `FClass2d` trim, or a boundary foot on an edge curve) is within `d_min + max(1e-6 mm, d_min)`;
  boundary feet take the (u, v) of each incident face from the pcurves at the foot parameter.
  Nodes farther than the nodal far distance stay unassociated (warning). Held-out split by node.
- **G1 edges** are those with stored regularity >= G1 after `BRepLib.EncodeRegularity` (0.5 deg,
  the prototype's `g1_deg`) on a separate copy of the reference; STEP imports carry none.
- **G1 rows** use one across-edge direction `w = n_0 x t` and `-w` projected into face 1, so no
  inward test is needed; samples with a degenerate metric are dropped.
- **Faces without training nodes** take part in the joint solve (smoothing and coupling rows);
  the prototype left them untouched, which opens gaps (reported as a warning).
- **Edge-curve fit tolerance** of the update: `1e-3` of the target (probe: `1e-3 tau`).
- **Self-validation (non-affine).** Nodal misfit `|S_f(u_i, v_i) - (X_i + U_i)|` on the result
  faces at the fixed (u, v) (largest over the node's faces; training and held-out separately),
  exact node-to-result distance, per-edge curve-to-face distance (`CheckSameParameter` at
  23/47/101/257 points), normal jump across nominally G1 edges at 25 samples, volume and area
  change. Combined verdict = max of misfit and distance at the nodes; no claim between nodes.
- **Markdown report** has a deviation section (VS1 gap).

### Findings in promoted code

- `sicheck._pair_adjacent`: the side-change witness compared `SupportTypeShape2` (vertex/edge/face
  = 0/1/2) with `TopAbs_FACE` (4) and never fired; the validated rates were measured without it, so
  it is not ported (gap). The reported margin of clear adjacent pairs mixed in the negative cloud
  bound (e.g. `clear` with margin -1.29 mm); the margin is now the one that decided the pair.
- `morph.solve.pole_ties` also tied the shift `nu - p` of the unrolled periodic form; patches are
  clamped now, only `nu - 1` (and collapsed rows) remain.
- `morph.solve.solve_ls` had an unreachable branch; `morph._build_edges` projected edge samples
  instead of using the pcurves; the E8 density rule ignores a direction that already has more
  spans than its share (aerofoil skin: 43 x 19 poles for 568 nodes; held-out misfit 0.013 vs
  training 0.005 mm). Giving the other direction only the remaining budget starved planar caps
  (edge tolerance 0.053 mm), so the validated rule is kept and this is a VS3 gap.
- `brep_update.settle_si` (raise face tolerances for the kernel SI check) is not ported.
- OCC `SetUNotPeriodic` returns an *unclamped* knot vector (end multiplicity 1); the NumPy patch
  is clamped by collocation on the same domain (exact to < 1e-12 in the tests).
- The smoothing rows penalise second differences of the pole displacements in index space, so
  even an affine field is not reproduced exactly with smoothing > 0 on non-uniform knots (it is
  without smoothing; test). Affine fields take the exact path anyway.

### Benchmark (stages 6-7, dev/val only; `benchmarks/manifests/p4_vs2_results.json`)

35 cases (bspline_solid, aerofoil: 5 fields at 0.1 mm + bending 0.5 mm; primitives: 7; 4 S4
diagnostic shaft/disk cases), 2 workers, 300 s timeout, no timeout, no error; tests ran
concurrently for part of the run (runtimes under load). All 35 results are valid closed solids
with the reference topology (BRepCheck, one solid, one shell, counts equal). Failures are
measured, not hidden: ovalisation (5 cases) fails accuracy because the test field is
discontinuous on its axis, which pierces the end faces; bending 0.5 mm on aerofoils fails S6
(edge tolerance 9.0e-3 / 1.2e-2 mm > 2.5e-3); two aerofoil and one bspline_solid case fail the
held-out accuracy (0.011-0.016 mm > 0.01). Diagnostic: the kernel analyzer flags all four Phase 3
shaft/disk cases again (3-10 reports); the independent check is `clear` on all four (margins
0.0067-0.25 mm), logged as kernel false positives; the three disks fail S6 (edge tolerance
3.9e-3 to 4.3e-3 mm) and the shaft fails the STEP round trip (the re-import has 30 edges instead
of 28: the STEP exchange splits an edge; gap).

Reproducibility: two runs in one process make identical decisions (issues, verdicts, statuses);
measured numbers agree to about 1e-14 relative only (threaded BLAS in the SVD), so the test
compares them with a relative tolerance of 1e-9, and the report's worst-edge list is sorted by
the value rounded to 1e-12 mm, then by id.

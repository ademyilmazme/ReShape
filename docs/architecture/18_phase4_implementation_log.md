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

## VS3

Analytic surface preservation in the non-affine Mode 3 morph: `geometry.primitives` (closed-form
plane, cylinder, cone, sphere, torus: distance, projection, (u, v) inversion, snapping, the free
refit with an identifiability test), `kernel.analytic` (frame of a reference face, `Geom_*`
surface, pcurve re-derivation), `morph.plan` (per-face `FacePlan`), the keep-analytic support of
`kernel.update`, the anchored G0 rows of `morph.solve`, the revert loop in
`pipeline.morph_path`, and `rsbench.mode3_vs2` extended with stages 4-5.

### Rule and loop (resolves open question A12)

A reference face that is analytic is planned `keep_analytic` iff, on its **training** nodes: (1)
there are at least 2 x (number of parameters) nodes; (2) the free refit (centred, scaled solve)
converged and is identifiable: the condition number of the Jacobian of the nodal residuals with
respect to the gauge-free degrees of freedom of the primitive (tilts scaled to the node cloud
size) is at most 1e4; (3) the maximum residual to the refit is at most `0.5 tau`; (4) the
converted patch lies on the nominal primitive and the material map is well defined. Held-out
nodes are reported (residual, slip) and never decide. After the update, a kept face with an
adjacent edge or vertex above `0.25 tau` reverts to a B-spline and solve and update repeat; the
loop is bounded (4 revert rounds, then every remaining kept face reverts) and each revert is
recorded in the plan (`history`) and in `analytic_revert_rounds`. `preserve_parametrisation`
forces B-spline everywhere, `keep_analytic=False` disables the plan.

### Deviations

| # | Document | Deviation | Reason |
|---|---|---|---|
| 1 | 03 section 8 (`Mode3Options`) | `preserve_parametrisation` default `True` -> `False` | the VS0 placeholder default would have disabled the increment's feature for every default run; 06 section 4 and 11 describe the option as the user's way to *force* B-spline morphing |
| 2 | 14 (nodal misfit) | on a kept analytic face the per-node misfit is the distance of the target `X + U` to the refitted surface, not the distance at the fixed (u, v). The fixed-(u, v) distance (slip) is reported per face (`analytic_slip` in the report, `fixed_uv_slip_*` in the plan evidence, `correspondence_analytic` in the benchmark) | a refit carries only the normal part of the displacement: torsion about a cylinder axis moves material tangentially by up to 0.1 mm and the surface does not change. The exact node-to-result distance is unchanged and stays in the combined verdict |
| 3 | 18 VS2 table #7 | `FacePlan` moved to `morph.plan` (kinds `keep_analytic`, `morph_bspline`, was `bspline`); new stage `plan`; report keys `analytic_faces`, `analytic_revert_rounds`, `analytic_slip`; `MORPH.TYPES_CONVERTED` states how many faces were kept | VS3 scope |
| 4 | prototype `edge_keep` | snapping accepts a move of at most `0.5 tau` next to a morphed face and `0.5 tau` + the face's measured slip where only kept faces meet; the revert threshold is `0.25 tau` as specified | the material points of two refits carry no tangential displacement, so the start point of the Gauss-Newton snap can be as far from the intersection as the slip |
| 5 | task text | a second revert trigger: a kept face is also reverted if the data-driven boundary of an adjacent morphed face lies more than `0.25 tau` from its refit (`anchor_shift_max_mm`) before the update | the nodes next to the edge contradict the refit, tying the neighbour to it would fight the data (measured: misfit 0.056 mm on a flange) |
| 6 | VS2 solve | G0 rows between a morphed and a kept face tie the morphed boundary to the **closest point of the refitted surface**, in a second solve whose first pass leaves the boundary to the data (faces with fewer training rows than half their unknowns get weak, 2 %, ties to the material points so they stay determined). A tie to the material points was measured to pin the boundary to a position without the tangential displacement (misfit 0.03-0.08 mm) | see the table row of 5 |

### Decisions that fill gaps

- **Material points of a kept face.** The (u, v) of a converted rational patch are not the analytic
  ones, so the refit is evaluated through the nominal 3D point: invert the local coordinates on the
  nominal primitive, evaluate on the refit (`AnalyticFace.map_points`). The refit frame is the
  nominal one rotated minimally with the origin tracked.
- **Pcurves.** Closed-form (u, v) of the final 3D edge samples; the periodic branch is anchored on
  the old in-box pcurve (drift above 3 rad is an error), the seam partner is shifted by the old
  offset, degenerate edges are segments between the corner values of the neighbouring new pcurves
  with the pole coordinate exact, the pcurve is interpolated through every 4th, 2nd, then every
  sample until it agrees with the 3D samples within `1e-3 tau`. A failure raises
  `AnalyticFaceError(face)` and the loop reverts that face.
- **Vertices and edges.** The start point is the mean over the *morphed* faces (they carry the
  tangential displacement), the kept faces only if there are none; kept faces then snap it (damped
  Gauss-Newton, alternating projection as fallback). Poles and apexes are the exact points of the
  refit.
- **Tolerances** are measured exactly as in VS2 (`CheckSameParameter` at 23/47/101/257 points
  x 1.02, vertex distances); nothing is raised, faces keep `1e-7` mm.

### Gaps of VS2 (investigated)

(a) **S6, disk edge tolerances 3.9-4.3e-3 mm (limit 2.5e-3): root cause found and fixed, independent of
analytic preservation.** Two causes, both in sampling: the joint solve tied the faces at 25 G0 samples
per edge while the refined faces have up to 43 poles along a circular edge, so the faces drifted
apart between the samples (tolerance 2.77e-3 -> 2.55e-3 on a flange edge when the G0 samples follow
the pole count, 3 per pole, cap 400), and the edge curve was interpolated through 129 samples
although the converted rational patches have C0 knots (cubic with a triple knot after degree
elevation) at which the edge-to-face distance peaks between samples (257 samples). Measured with
the B-spline-only plan (`keep_analytic=False`) on the VS2 diagnostic parts: disks 0, 1, 2 edge
tolerance 1.0e-4, 1.3e-4, 1.1e-4 mm (S6 pass), all with `0.25 tau` unchanged. The coupling weight
`lam0` has no influence on it (10 to 300 gave the same tolerance).

(b) **Shaft STEP round trip (30 edges instead of 28): located, not fixed for B-spline faces.**
Reproduced with the B-spline-only plan on the diagnostic shaft. The two extra edges are zero-length
(range 0) edges that the STEP re-import adds on the torus face `ref:F2` at the end vertex of its
seam edge `ref:E4` (a quarter-turn fillet seam); every other edge matches. The cause inside the
reader (ShapeFix on a closed B-spline face with a collapsing boundary) was not isolated and no
writer setting was found in the time available. With analytic preservation `ref:F2` stays a torus
and the round trip passes (diagnostic shaft: B-spline only `fail`, kept analytic `pass`; shaft
benchmark cases: 0 round-trip failures, 2 `inconclusive` from S4 after the re-import).

### Benchmark (stages 4-5 and regression, dev/val only; `benchmarks/manifests/p4_vs3_results.json`)

42 cases (shaft, flange, disk, cover_plate: first dev part with rigid, uniform expansion, bending,
torsion, local bump, combined at 0.1 mm and axial elongation; first val part with bending and
combined; 6 regression cases of VS2), 2 workers, 300 s timeout: no timeout, no error, longest case
51 s. All 42 results are valid closed solids with the reference topology. Verdicts: S1-S3, S5,
S6 pass in all 42 (S6: worst edge tolerance 1.8e-3 mm); S4 inconclusive in 2 (shaft torsion and
axial elongation, together with the round trip after re-import); accuracy fails in 4: regression
`aerofoil_000` bending (held-out 0.0129 mm, identical to VS2), `cover_plate_000` local bump
(training 0.0123 mm; the B-spline-only plan gives 0.0139), and two cases where analytic
preservation is worse than B-spline only: `disk_002` bending (held-out 0.0104 vs 0.0058 mm)
and the diagnostic `disk_001` combined (held-out 0.0108 mm, B-spline only passes). Affine cases
(rigid, expansion, 8 of 8 on the exact path) keep every analytic face. Axial elongation (general
affine) runs on the morph path: shaft keeps 18/18 (planes and coaxial cylinders, cones and
tori), flange 3/12, disk 18/26, cover_plate 7/32 on the dev part (bending) to 24/32. Analytic faces kept / total (dev
+ val): shaft 162/162, flange 78/108, disk 173/228, cover_plate 175/306; regression 9/19 (VS2:
0 kept). The regression cases make the same decisions as VS2 (same statuses, same misfits); the
edge tolerances fall (aerofoil bending 0.1 mm: 1.76e-3 -> 3.1e-4).

Independent measures: GT -> result distance (sampled lower bound, basis `estimated`): at most
0.0092 mm (cover_plate). Correspondence at the Gauss-Legendre samples: B-spline faces at most
0.0115 mm; analytic faces up to 0.19 mm, which is the tangential displacement a refit does not
carry (deviation 2), not a distance error.

### Findings in promoted code

- `morphing.analytic.fit_primitive` returned `AnalyticFit` with a mutable `notes` list and no
  identifiability; a plane through collinear nodes or a cone from a narrow band converged to a
  residual-free but arbitrary solution. The condition number of the gauge-free Jacobian is added.
- The prototype `_bad_face` parsed the face index out of an exception message; replaced by
  `AnalyticFaceError.face`.
- The prototype `_analytic_pcurves` compared the end of a pcurve with the reference end by `3.0`
  in all coordinates, which for a plane (u, v in mm) is a threshold on length, not on a branch;
  only periodic coordinates are compared now.

### Gaps for VS4

- Accuracy: analytic preservation costs held-out accuracy in 2 of 42 cases (a held-out node on a
  B-spline face next to kept faces); a revert rule on held-out evidence is not allowed (held-out
  nodes never decide), a data-density criterion for the neighbours is open.
- STEP round trip of closed B-spline faces whose boundary collapses (gap b) is not fixed.
- S4 is inconclusive on two all-analytic shaft cases after the round trip (independent check, not
  geometry).
- The independent evaluation has no result-to-ground-truth distance (only GT to result and the
  material correspondence); the field is known only at points.
- `ruff` is not installed in the environment: lint and format were not run (line lengths and
  unused imports were checked by script).
- Peak memory is a lifetime peak per CLI process (up to 570 MB), the worker runner of VS4 may make
  it per stage.

## VS4

Worker-process runner (`pipeline.worker`), neighbour-revert rule, gap (b) fix, complex topology
(stage 8) and real SimJEB fields (stage 9). Harness: `run_mode3_bench.py --stage vs4`
(`rsbench.mode3_vs2.build_vs4_cases`, `rsbench.mode3_simjeb`), rows in `mode3_vs4.jsonl`, summary
`benchmarks/manifests/p4_vs4_results.json`.

### Worker runner (as measured)

One job per spawned process (no pool). `JobSupervisor` starts `worker_main`, receives `Started`,
`StageStarted`, `Progress` (monotone: clamped in the worker), `IssueRaised`, `Log`, `Heartbeat`
(stage + entity) and `Finished` through a `multiprocessing.Pipe`; the supervisor appends every
event to `job.log.jsonl`. Results are files of the job directory (`report.json`, `report.md`,
`outputs/`, `worker_result.json`); the supervisor rebuilds the `RunResult` from them
(`Issue.from_dict`, `RunReport.from_dict`). Heartbeats come from the progress reports and from the
worker's cancel checks (rate limited to 4 per second); no thread runs in the worker because it
cannot while OpenCascade holds the GIL. BLAS threads (`OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS`, default cores/2) are set in the environment the child is spawned with.

Measured on this machine (spawn plus imports about 1 s; fault hooks in a stage of a small part):

| scenario | outcome | time |
|---|---|---|
| cooperative cancel (worker in a cancel-aware wait) | `CANCELLED.REQUESTED`, exit code 0, partial `report.json` with the stages done | 0.28 s from the request to the result |
| hung worker (wait that ignores the token), grace 5 s | `CANCELLED.TERMINATED`, status CANCELLED, partial report written by the supervisor | 5.14 s after the request; the termination call took 0.016 s |
| `os._exit(3)` in stage `morph` | `KERNEL.CRASH` (FAILED), stage and entity of the last heartbeat in the issue, exit code 3 | 2.2 s from the start |
| wall-time budget 8 s | `RESOURCE.TIME_BUDGET`, terminated | result at 8.06 s |
| memory budget 500 MiB, 700 MiB allocated | `RESOURCE.MEMORY_BUDGET`, terminated at 677 MiB (50 ms sampling) | 1.2 s |

Per-job peak memory is now a per-process figure (SimJEB cases: 167 to 1511 MiB).

### Deviations

| # | Document | Deviation | Reason |
|---|---|---|---|
| 1 | 08 section 1 | new codes `KERNEL.CRASH`, `RESOURCE.TIME_BUDGET`, `RESOURCE.MEMORY_BUDGET`, `CANCELLED.TERMINATED` | the VS4 task names the first three; a terminated worker needs a code distinct from a cooperative `CANCELLED.REQUESTED` |
| 2 | architecture test | the worker module may call `addHandler` (the log forwarding handler of the spawned process) | 02 section 5 allows the worker to attach handlers; the test listed only `cli` |
| 3 | 10 section 1 | the time budget terminates the worker directly (no cooperative stop first) | the task text: `RESOURCE.TIME_BUDGET`, then terminate |
| 4 | `RunResult` | a worker `RunResult` has `nodal=None`; the nodal validation is in `report.sections["nodal_validation"]` | the report, not an object, crosses the process boundary |
| 5 | task text | the worker job needs a job directory; `api.morph_cad(execution=worker)` without `output_dir` creates (and keeps) a temporary one | results are files |
| 6 | VS3 writer | `write_step` sets `write.precision.mode = 1` (greatest entity tolerance) | gap (b), see below |
| 7 | 15 stage list | new recorded stage `neighbour_check` (between `morph` and `update`, only when faces are kept analytic); `test_morph_path` lists it | the rule's evidence and its B-spline-only solve are timed apart |

### Neighbour-revert rule (training data only)

`morph.plan.neighbour_violators` and `pipeline.morph_path._neighbour_round`: after the two-pass
solve, the training misfit at the fixed (u, v) of every B-spline face next to a kept face is
computed from the solved patches. A face above `0.5 tau` is *hurt* if the B-spline-only solve (the
same solve with every face morphed, run once and only if a neighbour is above the limit) keeps that
face and its kept neighbours within `0.5 tau`; then every kept neighbour of a hurt face reverts
(recorded in the plan history and in `analytic_revert_rounds` with source "neighbour training
misfit"). Bounded: 3 neighbour rounds, counted apart from the 4 rounds of the edge/vertex rule.
Held-out nodes are not an argument of any decision function (tested).

**Result: the rule does not change any of the 8 cases.** It fires in none (0 neighbour rounds in
the two affected cases and in the 6-case regression subset). The held-out errors are unchanged:

| case | VS3 train / held-out mm, kept | VS4 train / held-out mm, kept | verdict |
|---|---|---|---|
| `disk_002` bending (val) | 0.0021 / 0.0104, 16 | 0.0021 / 0.0104, 16 | accuracy fail (as VS3) |
| `disk_001` combined (dev) | 0.0042 / 0.0108, 15 | 0.0042 / 0.0108, 15 | accuracy fail (as VS3) |
| `aerofoil_000` bending | 0.0051 / 0.0129, 1 | 0.0051 / 0.0129, 1 | accuracy fail (as VS3) |
| `aerofoil_000` combined, `aerofoil_002` bending, local bump, `bspline_solid_000` bending, `bspline_solid_002` combined | unchanged | unchanged | success |

The reason is in the rule's evidence: the largest training misfit of a B-spline face next to a kept
face in `disk_002` is 0.0010 mm, a factor 5 below `0.5 tau` = 0.005 mm. The solve interpolates the
training nodes; the damage (pinned boundaries between the nodes) shows only between and beside
them, i.e. at held-out nodes, which must not decide. The VS3 observation (B-spline only gives
0.0058 mm held-out on `disk_002`) stands. A training-data-only criterion that can see it has to
estimate the generalisation error from training data (cross-validation: fit with a second hold-out
taken *from the training nodes*, with and without the kept faces, compare per neighbouring face);
that costs two more solves per round and is not part of VS4 (VS5 gap).

### Gap (b): STEP round trip of closed B-spline faces (found and fixed)

Reproduced on the B-spline-only diagnostic shaft (28 edges in memory, 32 after re-import; four
zero-length or 1e-6 mm edges). Test matrix on `result.brep` written with `STEPControl_Writer` and
read back: with the writer's default `write.precision.mode = 0` (average entity tolerance) the
re-import has 32 edges; with `write.precision.mode` -1, 1, or 2 (session value 1e-7 .. 1e-3) and
with `write.surfacecurve.mode = 0` it has 28. The declared file precision (the STEP
uncertainty) was the average of the entity tolerances. The reader works with the declared precision
when it rebuilds degenerate edges at the collapsing boundary of the closed B-spline face; the
exact mechanism inside ShapeFix was not isolated (inferred from the matrix, not from the reader's
code). `write_step` now sets `write.precision.mode = 1` (greatest tolerance of the shape, so the
declared precision covers every entity). The topology comparison is unchanged. Measured: the
B-spline-only diagnostic shaft: round trip `fail` -> `pass`, counts 28/28 edges. In the VS4 run the
round trip passes in all 18 synthetic cases and is `inconclusive` (S4 after the re-import) in the 2
SimJEB cases that reach it (280 and 290 at `coarse`); no failing round trip. The synthetic cases of
the run and all `coarse` rows used the new writer; the SimJEB `engineering` rows of 121, 183, 280
started before the change and none of them reached the round trip.

### Benchmark (stages 8-9, dev/val only)

18 synthetic cases (2 affected + 6 regression + 10 stage 8) and 14 SimJEB rows (7 cases at
`engineering`, 7 at `coarse`), 2 workers, 300 s (synthetic) and 600 s (SimJEB, worker budget)
timeouts, memory budget 8000 MB; no timeout, no memory budget hit, no error.

**Stage 8 (bracket dev/val 000/001 x bending, torsion, local bump, combined; `block_fillets_000`
combined; `block_features_000` bending; 0.1 mm).** All 10 `success`: S1-S6, round trip and accuracy
pass, valid closed solid with the reference topology; analytic faces kept 5-12 of 18 on the
brackets (planes and cylinders; the B-spline cap and fillets are morphed), 6 of 10 and 6 of 9 on
the blocks. Held-out misfit 0.0014-0.0066 mm. Two cases are trivial: the **local bump on both
brackets is zero on the part** (the bump centre, the bounding-box centre of an L-shape, lies in
empty space) so the field is a null displacement and the run takes the exact affine path; they are
not evidence for the morph.

**Stage 9 (SimJEB val: models 121, 183, 280, 290, 518; all five STEP files are valid in OpenCascade;
the 6 invalid files of the 40-file subset are in the dev and test splits and are not used).**
Units: mm for coordinates and displacements, no factor applied. Evidence: the production validator
(`check-nodes`, no unit factor) passes the units, node-to-CAD distance and displacement checks for
183, 280, 290 and 518 (model 121 fails the check at the tessellation of its CAD, before the nodal checks), and the FE decks are mm-N-tonne-MPa (MAT1 E = 113800 MPa, loads in
N). Nodal files: the CSV rows with `surf > 0` (vertex i = row i), the CSV `id` as node id.

The STEP files carry large entity tolerances (the floor of the target is the maximum entity
tolerance of the reference: 121 0.192, 183 0.101, 280 0.015, 290 0.012, 518 0.012 mm; corrected after Phase 4,
the entry first read 518 0.184 mm, which is the *result's* edge tolerance, see below). Every tier finer than
the floor is `not_resolvable` by definition, and S6 (entity tolerance below `0.25 tau`) fails at
`engineering` for every model because the *reference* entities already exceed it. Therefore every
case ran twice: `engineering` (the benchmark default) and `coarse` (0.1 mm, the only tier that
lets S6 pass on the models with a floor below 0.1 mm).

| case | n nodes, max U mm | engineering | coarse | analytic kept (coarse) | held-out error mm (abs / rel to max U) | tier verdicts at coarse | wall s, peak MiB |
|---|---|---|---|---|---|---|---|
| 121 ver, hor | 16193, 3.74 / 3.47 | FAILED `KERNEL.TESSELLATION_FAILED` (face 68 has no triangulation) at `validate_nodes` | same | - | - | - | 3 s, 168 |
| 183 ver | 31257, 0.785 | FAILED `KERNEL.OCC_ERROR` (edge curve interpolation of `ref:E982`, `GeomAPI_Interpolate`) in `update` | same | - | - | - | 130-144 s, 1511 |
| 280 hor | 22637, 0.655 | FAILED, S6 0.015 mm > 0.0025, S4 inconclusive | INCONCLUSIVE: S1-S3, S5, S6 pass, S4 and round trip inconclusive, accuracy pass at 0.1 | 72 / 112 | 0.0413 / 6.3 % (train 0.048) | ultra-engineering not_resolvable, standard pass, coarse pass | 265 s, 552 |
| 290 ver | 28879, 0.281 | FAILED, S6 0.015 mm, S4 inconclusive | INCONCLUSIVE (same pattern) | 112 / 158 | 0.0639 / 22.7 % (train 0.021) | standard **fail**, coarse pass | 486 s, 814 |
| 518 ver, dia | 31486, 4.24 / 3.04 | FAILED, S6 | FAILED, S6: max entity tolerance 0.184 mm > 0.025 (result edge `ref:E75`; the reference maximum is 0.0122 mm, so the morph added about 0.17 mm: an S6 failure under the VS5 definition too) | (40, 57 of 100 planned) | not computed (the strict predicate failed first) | - | 196 s, 406 |

Independent measure (exact distance of an even 3000-node sample of the target to the result, basis
`estimated`, lower bound of the maximum, over training and held-out nodes): 280 0.017 mm, 290 0.016
mm, 518 0.047 / 0.034 mm (on the partial result).

Reading: on real FE fields the morph is far from the 0.01 mm of the synthetic parts. The held-out
error of 0.04-0.06 mm is of the order of the nodes' own spacing and of the kept analytic faces'
refit limit (`0.5 tau` = 0.05 mm at `coarse`); relative to the largest displacement it is 6 % and
23 %, against 0.1-0.3 % in the E8 prototype (which had no analytic preservation and no tier
target). Whether the analytic-face budget (limit `0.5 tau` at the training nodes) or the density
of the nodes causes it is not separated here (VS5: run SimJEB with `keep_analytic=False`).

S4 stays inconclusive on all three completed models (near-edge bands, normals changing 60 degrees
between samples): not upgraded. The round trip is inconclusive because S4 is after the re-import.
Runtime is dominated by `validate_nodes` (22-42 s) and `strict_validation` (94-118 s, the S4
independent check).

### Findings in promoted code

- `kernel.update` cannot build the edge curve of a very short edge (`GeomAPI_Interpolate` raises
  `Standard_ConstructionError` on coincident points): model 183 ends `FAILED` with
  `KERNEL.OCC_ERROR` instead of keeping the reference edge curve or merging points.
- `Heartbeat.entity` is the last progress message of the same stage; the pipeline has no finer
  entity (face id) at present, so a crash reports the stage and the stage's message only.
- The CLI passes `progress` and `execution` to `morph_cad` only with `--worker`: the VS3 CLI tests
  wrap `morph_cad` with their own `progress`.

### Gaps for VS5

- Training-data-only accuracy criterion for kept faces (cross-validation inside the training
  nodes); the rule of VS4 is in place but never triggers on the measured cases.
- SimJEB: S6 fails on the reference's own entity tolerances; decide whether S6 compares against
  the *increase* over the reference tolerance for inputs whose entities are already coarse. Tessellation
  failure of model 121 (`ref:F68`) and the short-edge interpolation of model 183 are bugs/limits to
  fix before the test run. S4 inconclusive on all real parts.
- Real-data accuracy (6-23 % of the displacement held out) and the `keep_analytic=False` comparison.
- `Heartbeat` entity granularity (face/edge ids) from `kernel.update` and the solver.
- The summary of memory per stage in the worker (the supervisor samples at 50 ms; stage peaks need
  a stage-boundary report, already in the report).

## VS5

Hardening, freeze, the one-time held-out evaluation and the documentation of the Mode 3 slice.
Fixes before the freeze (dev/val only): S6 against the reference, two robustness fixes, a small
SimJEB diagnostic. Then the source tree was frozen and the Phase 2/3 held-out inputs and the
test split were run once. Harness: `benchmarks/rsbench/mode3_vs5.py` (case builders),
`benchmarks/scripts/run_mode3_vs5.py` (`--part verify|diag|heldout|test`, `--freeze`),
`compare_heldout24.py`, `build_p4_summary.py`; manifests `p4_vs5_freeze.json`,
`p4_vs5_test_results.json`, `p4_vs5_heldout24.json`, `p4_summary.json`; rows in
`data/benchmarks/experiments/phase4/mode3_vs5_*.jsonl`.

### Deviations

| # | Document | Deviation | Reason |
|---|---|---|---|
| 1 | 06 section 1 S6, 07 section 3, VS1 table #7 | **S6 judges what the morph adds.** S6 passes iff, for every entity id, `max(result tolerance - reference tolerance of the same entity, 0) <= 0.25 tau`. The absolute maxima and the reference maximum are reported next to it (`details`: `excess_max_mm`, `edge_max_mm`, `reference_max_mm`, `excess_worst_entity`). The floor already took the reference's maximum entity tolerance as its shape-tolerance term (`InputCharacteristics.shape_tolerance_mm`, 07 section 2), so a target below the reference tolerance is `NOT_RESOLVABLE` (VS1 deviation #7 is withdrawn: a target of 1e-9 mm is now `NOT_RESOLVABLE`, no longer an S6 failure). Nothing else is relaxed: the vertex round-trip limit, the edge-curve consistency measurement, S1-S5, the accuracy verdict and every limit stay as they were | the SimJEB STEP files carry their own entity tolerances (0.012-0.19 mm); a morph inherits them and cannot remove them, so an absolute S6 failed every real part for a reason that is not the morph's. Decided by the coordinator. For the synthetic parts (reference tolerance 1e-7 mm) both definitions coincide |
| 2 | VS2 deviation #2 (S4 parameters) | S4's tessellation (`SIGeometry.tessellate`) retries with angular deflection 0.5 then 1.0 rad when the mesher leaves a face without triangulation; the angle used is in the S4 result (`tessellation_angle_rad`). Linear deflection and every S4 parameter are unchanged | see robustness (a) |
| 3 | 08 section 1 | new codes `KERNEL.TESSELLATION_FALLBACK` (warning), `KERNEL.EDGE_FIT_FALLBACK` (warning) | fallbacks are always issues |
| 4 | CLI | new flag `--preserve-parametrisation` (the option existed in `Mode3Options`; the benchmark harness runs the CLI) | needed for the diagnostic and the held-out comparison |
| 5 | test tolerances | the determinism test compares residual-type numbers (misfits, slips, transfer statistics) to 1e-9 relative **or** 1e-9 mm absolute, every other number to 1e-9 relative and 1e-12 absolute | a misfit of 9e-5 mm differed by 4e-11 mm between two runs under machine load (threaded BLAS in a solve with condition number about 1e6); 1e-9 mm is 6 orders below the finest tier |
| 6 | README | the Phase 3 status row says `done` (it said `in review`) and the layout table lists `docs/api` and `src/reshape` | the status line had to change; these two were wrong after it |

### Robustness

**(a) SimJEB 121, `KERNEL.TESSELLATION_FAILED` on face 68.** Root cause: face 68 is a B-spline
surface (u in [0.18, 0.92], v in [0.12, 0.92], two wires) that `BRepMesh_IncrementalMesh` leaves
**without triangulation** at angular deflection 0.2 rad (the setting of the nodal check) and at
0.1-0.5 mm linear deflection; at 0.5 rad it meshes (59 nodes at 1 mm). Whole-shape meshing at 0.2
rad drops exactly this face. Fix: `kernel.tessellate.tessellate` retries the whole shape with
0.35, 0.5, 1.0 rad (never relaxing the linear deflection) and records the used angle
(`FaceMesh.requested_angular_rad`, `fallback_faces`); the nodal validation reports
`KERNEL.TESSELLATION_FALLBACK` (warning) with the faces. S4 has the same retry (deviation #2),
and the S4 result stays three-valued. Result on 121 (engineering): the run now completes in 143
s (before: `FAILED` at 3 s); S1-S3, S5 pass, S4 inconclusive (normals change by 102 degrees
between samples), **S6 fails: increase 0.037 mm over the reference (limit 0.0025 mm)**, status
`FAILED`. The model reaches the end and fails for a real reason, not by a crash.

**(b) SimJEB 183, `GeomAPI_Interpolate` on short edge `ref:E982`.** Root cause, measured by
instrumenting `_interp`: the edge is 0.028 mm long; after the ends are tapered onto the new
vertices two consecutive interpolation points are 4.8e-11 mm apart (below the interpolator's
1e-9 tolerance). `GeomAPI_Interpolate`'s *constructor* raises `Standard_ConstructionError`,
which `_interp` did not convert (only `Perform` was checked), so the exception escaped the
`except KernelError` of `fit_edge_curve` and aborted the update. Fix: the constructor error is a
`KernelError`; `fit_edge_curve` tries every 4th/2nd/1st sample as before and, only if all fail,
every 8th ... 256th sample down to the two end points. It returns a note and the deviation at
the samples; the measured edge tolerance (`CheckSameParameter` against the faces) already
contains that deviation, so S6 judges it; the pipeline raises `KERNEL.EDGE_FIT_FALLBACK`
(warning, entity ids, deviation). On 183 the full-resolution subsets 2 or 1 succeed after step 4
fails, so no fallback fires; the update now passes (125 s to the start of the strict
validation). **183 does not finish within the 600 s budget**: the strict validation (S4, the
independent check) did not complete in the remaining 475 s (`RESOURCE.TIME_BUDGET`, status
`FAILED`, no verdicts). This is a runtime limit of the frozen S4 on a model with 31 000 nodes
and 3e-6 mm edges, not diagnosed further (open gap).

### SimJEB diagnostic (val models 280 and 290, `engineering`, 5 runs)

| run | kept analytic (planned) | S6 increase (limit 0.0025) | held-out / train mm, rel. to max U | status |
|---|---|---|---|---|
| 280 hor, default | 11 of 112 (40) | 0.0015 pass | 0.0111 / 0.0094 (1.7 %) | `INCONCLUSIVE` (S4, round trip), accuracy `not_resolvable` at 0.01 (floor 0.0150), pass at standard and coarse |
| 280 hor, preserve (1500 s budget) | 0 | 0.0007 pass | 0.0111 / 0.0094 (1.7 %) | `INCONCLUSIVE`, same verdicts |
| 290 ver, default | 0 of 158 (96 planned, all reverted) | **0.0071 fail** | not computed (strict predicate failed first) | `FAILED` |
| 290 ver, preserve | 0 | **0.0071 fail** | not computed | `FAILED` |
| (VS4, `coarse`, default) 280 / 290 | 72 / 112, 112 / 158 | pass | 0.0413 (6.3 %) / 0.0639 (22.7 %) | (VS4) |

The first 280/preserve run hit the 600 s budget in the strict validation and the round trip (all
B-spline: 312 s + more than 245 s) and was repeated with 1500 s; its numbers are in the table.

Reading. (1) **At the same tier, analytic preservation does not change the held-out error**: 280
gives 0.01110 mm with 11 kept faces and 0.01107 mm with none; training 0.00938 mm in both. The
error is a property of the node set (held-out nodes between training nodes), not of the kept
faces. (2) **What changed against VS4 is the tier**: at `coarse` the plan limit `0.5 tau` is
0.05 mm and 72 faces were kept (their refit residual may reach 0.05 mm); at `engineering` the
limit is 0.005 mm and 11 faces are kept. The coarse held-out error (0.041 mm) is the analytic
budget of the *coarse* target (the run stops at the target), the engineering error (0.011 mm)
is the node-density floor. So the 6-23 % of VS4 are the budget of `coarse`, not a defect of
analytic preservation; for 290 this is not shown, because S6 fails at the update before the
deviation (the same 0.0071 mm increase with and without analytic faces, hence it comes from the
B-spline edge update, not from the kept faces). Diagnosis only; nothing was tuned.

The cross-validation criterion for keeping analytic faces was **not implemented** (it stays an
open gap; the related accuracy failures stay explicit).

### Hardening

- **Test speed.** `slow` marker registered in `pyproject.toml`; 29 tests marked (all tests of
  `test_vs3_path.py` and `test_morph_path.py`, whose module fixtures run a full morph, and the
  single tests above about 4-5 s). No test deleted.
- **Determinism (criterion 4.12).** `test_pipeline_mode3.py`: two runs of one affine case and
  two runs of one non-affine case with kept analytic faces compare status, issue codes and
  messages, verdicts, configuration hash, entity ids of the face plans and the reference counts,
  the face plans (kind, reason, history, evidence) and the revert rounds exactly, and every
  number to 1e-9 relative (residual-type numbers also 1e-9 mm absolute, deviation #5). It extends
  the VS2 test; there is no second copy.
- **Issue-code coverage.** Of 73 registered codes, 18 had no test naming them at the start of
  VS5. Added: `VALIDATION.INVALID_SHAPE`, `VALIDATION.ACCURACY_ABOVE_TARGET` / `_INCONCLUSIVE` /
  `_NOT_RESOLVABLE`, `INPUT.WRITE_FAILED`, `REFERENCE.MUTATED`, `KERNEL.TESSELLATION_FAILED`
  (when no angle works), `KERNEL.TESSELLATION_FALLBACK`, `KERNEL.EDGE_FIT_FALLBACK` (unit and
  pipeline level). The units, nodal, `KERNEL.CRASH`, `RESOURCE.*`, `IO.*` families were already
  covered. **Remaining without a test that names them** (they are produced by end-to-end runs
  but not asserted): `MORPH.AFFINE_DEGENERATE`, `MORPH.AFFINE_MODEL_SELECTED`,
  `MORPH.ARTIFICIAL_SAMPLES`, `MORPH.FACES_WITHOUT_NODES`, `MORPH.NODES_UNASSOCIATED`,
  `MORPH.SURFACE_TYPE_CHANGED`, `MORPH.TYPES_CONVERTED`, `NODAL.NEIGHBOUR_JUMP`,
  `NODAL.OFFSET_ABOVE_TOLERANCE`, `VALIDATION.SELF_INTERFERENCE_ERROR`.

### Freeze

`benchmarks/manifests/p4_vs5_freeze.json` (written by `run_mode3_vs5.py --freeze` after the full
suite and before any held-out or test run; the held-out and test parts refuse to start without
it): git HEAD `2b020dd28f42a0be8861d22db35ebb571f336a33` (branch `Development`, the VS4 commit;
read from `.git`, no git process; the VS5 changes are uncommitted, so the tree hash identifies the
code), SHA-256 of the canonical JSON of the default `Mode3Options`
`e2c2bb48d1d670d5b5261306756d44364723aff45448e64510cc38c36106509e`, SHA-256 over the relative
names and file hashes of all `src/reshape/**/*.py` in the freeze record. The test manifest
repeats the record and the tree hash after the runs (`src_unchanged_during_runs`). Nothing in
`src/` was changed after the freeze; a bug found by the runs is reported below, not fixed.

### The 24 Phase 2/3 held-out cases (8 inputs x production {default plan, `preserve_parametrisation`})

Inputs: the 8 test-split (part, field) inputs of `p3_test.jsonl` (combined field, 0.1 mm;
bracket 002, 006; shaft 000 (two seeds), 002 (two seeds), 003; disk 006), rebuilt by
`generate_part` (volume equal to the stored STEP where it exists on disk) and run at
`engineering` through the CLI. Production has **one algorithm** (the joint solve with edge
coupling) and **one switch** (`preserve_parametrisation`), so the 3 Phase 2 variants map onto 2
runs per input. **The uncoupled "none" variant does not exist in production**: the coupling is
part of the solve and cannot be switched off. The nodal files differ from the E8 "medium"
density files (tessellation + 1200 surface samples); the field and amplitude are those of E8.
Table: `benchmarks/manifests/p4_vs5_heldout24.json`.

| | n | E8 assembly valid | Phase 3 probe strict result | Phase 4 production status | production S1-S6 / round trip / accuracy at 0.01 mm |
|---|---|---|---|---|---|
| J / convert (Phase 2) | 8 | 4 | 5 | - | - |
| J / refit (Phase 2) | 8 | 0 | 7 | - | - |
| none / convert (Phase 2) | 8 | 4 | 3 | does not exist | - |
| production, default plan | 8 | - | - | 8 `success` | all pass (S4 `pass` on all 8), round trip pass 8, accuracy pass 8 |
| production, `preserve_parametrisation` | 8 | - | - | 8 `success` | all pass, round trip pass 8, accuracy pass 8 |

Per input (kept analytic faces / reference analytic faces, held-out misfit in mm, default;
preserve in brackets): bracket 002 8/18, 0.0020 (0.0014); shaft 000 s807 14/15, 0.0024 (0.0027);
shaft 002 s662 13/13, 0.0028 (0.0033); bracket 006 10/18, 0.0017 (0.0009); shaft 000 s464
15/15, 0.0016 (0.0018); disk 006 18/26, 0.0035 (0.0038); shaft 002 s214 16/17, 0.0018 (0.0020);
shaft 003 15/15, 0.0039 (0.0012). Every result is also a valid closed solid with the reference
topology by the independent evaluator. Runtime 8-33 s per run.

Reading. The Phase 2 E8 assembly was valid on 4 (J/convert, none/convert) and 0 (J/refit) of 8
inputs, the Phase 3 probe passed its strict result on 3-7 of 8 (its failures were not
re-analysed here; VS2 found that the kernel self-interference check, which the probe used,
flags valid shaft and disk parts). The production runs pass the strict predicate S1-S6 (S4 =
the independent three-valued check, S6 against the reference), the STEP round trip and the
accuracy verdict at the target in 16 of 16 runs, on parts with entity tolerances of 1e-7 mm
(so the S6 definition does not matter here). The comparison is not like for like: different
strict predicate (independent S4, S6 over the increase), different nodal files, one algorithm
instead of three. Preserving the parametrisation (no analytic face) changes the held-out misfit by at most
0.0027 mm at this target and passes everything the default plan passes; it is better on bracket 006 (0.0009 against 0.0017 mm)
and shaft 003 (0.0012 against 0.0039 mm), the cases where the kept analytic faces next to
B-spline faces cost held-out accuracy (the VS3/VS4 observation), and slightly worse (by 0.0002-0.0005 mm) on 5
inputs (four shafts and the disk).

### Test split, evaluated once (`benchmarks/manifests/p4_vs5_test_results.json`)

Same harness, tier `engineering`, 2 workers, timeouts 300 s (synthetic) / 600 s (SimJEB worker
budget), job budget 60 min; 39 runs, none skipped by the budget, no timeout in the synthetic
cases, the source-tree hash is unchanged after the runs (`src_unchanged_during_runs: true`). The
first test part of each family (deterministic split); 35 synthetic cases and the SimJEB test
models with a valid STEP (**329 and 552**; **123 is excluded: its STEP is invalid in
OpenCascade**) at `engineering` and `coarse`, load case `ver`.

| stage (user list) | cases | `success` | other | strict S1-S6 / round trip | accuracy at 0.01 mm | analytic kept / reference analytic | median / max s | peak MiB |
|---|---|---|---|---|---|---|---|---|
| 1 rigid (3 primitive families) | 3 | 3 | - | all pass | pass | affine exact path | 4 / 4 | 164 |
| 2 expansion / contraction | 5 | 5 | - | all pass | pass | affine exact path | 4 / 4 | 164 |
| 3 primitives, non-affine (bending, torsion, ovalisation, local bump, combined) | 7 | 7 | - | all pass | pass | 16 / 23 | 9 / 12 | 331 |
| 4 shafts and flanges (rigid, torsion, axial elongation, combined) | 4 | 4 | - | all pass | pass | 38 / 45 | 14 / 19 | 278 |
| 5 disks and cover plates (expansion, bending, combined) | 4 | 3 | 1 `failed`: `cover_plate` combined, accuracy (held-out 0.0295 mm > 0.01) | strict pass in all 4 | 3 pass, 1 fail | 46 / 90 | 26 / 35 | 348 |
| 6 bending / torsion / ovalisation on shaft, disk | 3 | 2 | 1 `failed`: shaft ovalisation, accuracy (held-out 0.0102 mm) | strict pass in all 3 | 2 pass, 1 fail | 34 / 56 | 14 / 41 | 294 |
| 7 B-spline families (aerofoil, bspline_solid: bending, combined) | 4 | 4 | - | all pass | pass | 8 / 16 | 12 / 27 | 240 |
| 8 brackets and blocks (bending, torsion, combined) | 5 | 4 | 1 `inconclusive`: `block_fillets` combined, S4 | S4 inconclusive in 1, rest pass | pass | 38 / 102 | 16 / 51 | 516 |
| 9 SimJEB test split, valid STEP (329, 552 x engineering, coarse) | 4 | 0 | 3 `failed`, 1 `inconclusive` | see below | see below | 223 / 746 | 193 / 529 | 718 |

The shaft ovalisation failure is the known one (the test field is discontinuous on its axis,
VS2). The independent evaluator (BRepCheck of BREP and STEP, one solid, one shell, topology
counts equal) accepts every synthetic result, including the 2 accuracy failures. The sampled
GT-to-result distance (lower bound, basis `estimated`) is at most 0.0149 mm (shaft ovalisation) and
below 0.01 mm in every other case, `cover_plate` combined included: its failure is the held-out
nodal misfit (0.0295 mm at a held-out node), not a sampled distance to the ground truth.

**SimJEB test split.** Nodal check passes for 329 and 552 (units mm, no factor). Floors: 329
0.0097 mm, 552 0.0197 mm.

| case | status | what decided it |
|---|---|---|
| 329 engineering | `FAILED` | S6: increase over the reference tolerance 0.0154 mm (limit 0.0025 mm); S4 `pass` (the first real part with an independent `clear`) |
| 329 coarse | `FAILED` | **S1 fails: `BRepCheck` reports self-intersecting wires on `ref:W93`, `ref:W104` and unorientable faces `ref:F80`, `ref:F88`** in the morphed shape (84 of 116 analytic faces kept, 1 revert round); S4 inconclusive; S6 passes (increase 0.0235 mm, limit 0.025 mm) |
| 552 engineering | `FAILED` | S6: increase 0.0212 mm (limit 0.0025 mm); S4 inconclusive |
| 552 coarse | `INCONCLUSIVE` | S1-S3, S5, S6 pass (increase 0.0219 mm of 0.025 mm), S4 and the round trip inconclusive; accuracy at 0.1 mm `pass` (held-out 0.0195 mm = 1.2 % of the largest displacement 1.60 mm; ultra/high/engineering `not_resolvable`) |

**Findings, not fixed (the tree is frozen).** (1) 329 at `coarse`: the morph produced a shape
that `BRepCheck` rejects (self-intersecting wires), with 84 analytic faces kept; the same model
at `engineering` has S1 pass, so the cause is in the coarse-tier plan (many kept faces, loose
tolerances 0.025 mm), not in the model; it needs an investigation of the wire/pcurve update in
VS6. The strict predicate caught it and the run is `FAILED`, never `SUCCESS`. (2) The S6
increase of the real parts (0.015-0.024 mm) is far above the synthetic one (at most 0.0017 mm):
the edge-curve update leaves edges 0.01-0.02 mm away from the converted faces on real
B-spline-heavy parts; at `engineering` S6 is therefore the gate for every real part, at `coarse`
it passes. (3) S4 is `clear` for the first time on a real part (329 engineering) and
inconclusive on the other three.

### Summary manifest (`benchmarks/manifests/p4_summary.json`)

Built by `build_p4_summary.py` from the VS1-VS5 JSONL rows without re-running anything: per
split (dev, val, test; `fixed` = the VS1 named solids), per stage: cases, strict outcome per
criterion, success count, accuracy verdicts per tier, analytic faces kept / total, runtime
(median, max) and peak memory. One row per (case, tier, preserve flag); the latest source wins
(regression cases repeated in VS2-VS4, the SimJEB val models re-run in VS5; the superseded rows
are listed). Highlights (cases after de-duplication, `success`): dev 64 cases, 53 `success`; val 51 cases,
28 `success`, of which 16 SimJEB rows (2 tiers) with 0 `success` (13 `failed`, 3
`inconclusive`); test 54 cases, 47 `success`; fixed (named solids) 15 / 15. The test count is the
35 stage cases, the 4 SimJEB rows and 15 held-out rows (`bracket_002 combined` with the default
plan is one case in the stage list and the held-out list; the held-out row it replaced is
listed as superseded). 19 rows were superseded in total. VS1-VS4 rows keep the verdicts they were run with (S6 absolute); the SimJEB val rows of 121, 183,
280, 290 at `engineering` are the VS5 runs.

### Gaps for VS6 / remaining open

- **Cross-validation criterion for keeping analytic faces: not implemented** (documented gap;
  the held-out accuracy failures of `cover_plate` combined (test) and the VS3/VS4 cases remain).
- S4 (independent check) is inconclusive on 3 of 4 completed real test runs and on every real val
  run, and takes 80-300 s per real part; on SimJEB 183 it did not finish within 475 s.
- Real-part S6 gate: the edge update adds 0.007-0.024 mm of entity tolerance to real (518, VS4
  rows: about 0.17 mm)
  B-spline-heavy parts (the target tier `engineering` fails, `coarse` passes).
- SimJEB 329 coarse: `BRepCheck`-invalid result (self-intersecting wires, unorientable faces).
- 290 (val): no held-out number at `engineering` (S6 fails before the deviation).
- The analytic-plan limit scales with the tier (`0.5 tau`): the 6-23 % of VS4 were a `coarse`
  budget effect (diagnostic above); a tier-independent accuracy report per kept face would make
  this visible to users.
- `Heartbeat` granularity (face/edge ids) and per-stage memory peaks: unchanged from VS4.
- STEP files with coarse entity tolerances: the floor equals the reference's maximum tolerance,
  so most real parts are `NOT_RESOLVABLE` below `standard`.

### Suites and effort

Full suite (`-m "not gui"`, once, before the freeze, 2 SimJEB runs competing for the CPU): 589
passed in 294 s; one test (edge-fit fallback at pipeline level) was added after that run and
passed on its own, so the suite has 591 tests (590 without the `gui` test, which passed in this
environment earlier and needs an interactive desktop). After the documentation the fast suite
(`-m "not gui and not slow"`, idle machine): **561 passed in 89 s**; 29 tests are marked `slow`.
`ruff check` and `ruff format --check` are clean on `src/reshape`, `tests`, and the new or changed
`benchmarks` files. Coordinator verification at the VS5 boundary (idle machine, after the
documentation edits): full suite `-m "not gui"` **590 passed, 1 deselected in 295 s**; `ruff
check` and `ruff format --check` clean repo-wide (one README code block reformatted); the
source-tree hash recomputed equal to the freeze record; the README quick start run end to end
(bending in worker mode and expansion at `ultra`: both `success`, reference SHA-256 unchanged). Compute of VS5: verify 2 runs, diagnostic 5 runs, held-out 16 runs, test 39
runs (about 65 min of wall time in total, above the 50 min target, mainly the SimJEB runs: 80-600
s each, S4 and the STEP round trip dominate). One slip is recorded: an early `python -` heredoc
was started with the bare interpreter (the MKL conflict), it hung and was stopped; no output of
it was used.

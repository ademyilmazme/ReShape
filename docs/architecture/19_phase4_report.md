# 19 — Phase 4 report: production foundation and Mode 3 vertical slice

Date: 2026-12-15. Status: **complete, awaiting review**. The Phase 4 commits are local on
`Development` and not pushed.

Phase 4 built the production package `src/reshape/`. On top of it sits the Mode 3 vertical
slice: a reference STEP plus a nodal displacement file (`Node ID, X, Y, Z, UX, UY, UZ`) give a
morphed B-Rep solid, a strict validation, a STEP export and an independent re-check. It can be
used through the Python API (`reshape.api`) and a CLI (`scripts/reshape.py`). There is no GUI
and no proprietary CAD. The per-increment record, every deviation and the measured details are
in the [implementation log 18](18_phase4_implementation_log.md). This report summarises them
and judges the result against the Phase 4 criteria of [14 §2](14_implementation_roadmap.md).

## 1. Result in brief

- **Synthetic parts work within a restricted scope.** In the test split, evaluated once on the
  frozen code, 47 of 50 synthetic runs are `success` (10/10 affine, 37/40 non-affine). Every
  synthetic result in every split (113 non-affine and 51 affine runs) is a BRepCheck-valid closed
  solid with the reference topology and entity ids.
- **Real FE parts do not reach `success`.** None of the 20 SimJEB rows (val 16, test 4, at
  `engineering` and `coarse`) is `success`: 16 `failed`, 4 `inconclusive`.
  - 10 of the rows ran on the final code (val 6, test 4); all 10 failed or were inconclusive.
  - The other 10 val rows are VS4 rows that were not re-run (section 7).
  - The gates are S6 (the edge update adds 0.007–0.037 mm of entity tolerance on B-spline-heavy
    real parts, about 0.17 mm on 518) and S4 (the independent self-interference check is inconclusive on most real
    parts).
  - One result is BRepCheck-invalid (329 at `coarse`, caught by S1 and reported `failed`).
- **The non-affine dev/val strict-success rate is 75 % (55/73).** That is below the provisional
  95 % of criterion 4.5. Every non-successful run carries an issue code, and no failure is
  reported as success.
- **The kernel self-interference check is replaced** by an independent three-valued check. On
  the study corpus it had 0 false positives on 242 valid shapes and never cleared an
  intersecting shape; `inconclusive` is never upgraded.

This is therefore **not complete Mode 3 support**. Section 2 lists what is supported, and
section 8 lists what is open.

## 2. Delivered functionality

| Area | What exists | Where |
|---|---|---|
| Package structure | `core`, `geometry`, `kernel` (the only OCC importer), `mesh`, `morph`, `validation`, `pipeline`, `api`, `cli`. The dependency rules are enforced by `tests/architecture/test_dependencies.py`, and the core does not depend on PySide6, NX or CATIA | `src/reshape/` |
| Data models and configuration | frozen dataclasses; `Mode3Options` with a canonical-JSON fingerprint; `ToleranceSpec` with the five tiers 0.001/0.005/0.010/0.050/0.100 mm | `core` |
| Tolerance management | floor = quantisation + RSS(conditioning, input uncertainty, measurement, tessellation), including the reference's largest entity tolerance; budget 0.5τ surface and 0.25τ edges; verdicts `pass`/`fail`/`inconclusive`/`not_resolvable` from an [LB, UB] bracket whose basis is `exact`, `bounded` or `estimated` | `core.tolerance`, `validation` |
| Diagnostics, logging, errors | 73 registered issue codes in prefix families; exception hierarchy; OCC error translation (`occ_guard`); `ClassNotWrappedError` handled | `core.issues`, `kernel` |
| Worker execution | one spawned process per job; event pipe; cooperative cancel, then hard termination; `KERNEL.CRASH`; wall-time and memory budgets | `pipeline.worker` |
| Input | STEP import with reference validation; CSV/TXT nodal file; unit, scale and coordinate-system checks; duplicate, non-finite and far-node checks | `kernel.io`, `morph.nodal` |
| Correspondence | exact node-to-face association (trim-aware), held-out split of 20 % | `morph.associate` |
| Affine fields | rigid and similarity fits applied exactly with `BRepBuilderAPI_Transform` on a copy; face types kept | `morph.affine`, `kernel.transform` |
| Non-affine fields | NurbsConvert of a copy; fixed-(u,v) control-point least squares with refinement to about 4 nodes per pole and smoothing; joint G0/G1 shared-edge coupling | `kernel.convert`, `morph.solve`, `morph.transfer` |
| Analytic preservation | per-face plan: a plane, cylinder, cone, sphere or torus is kept if its unconstrained refit is identifiable and within 0.5τ at the training nodes; pcurves re-derived; snapping; bounded revert loop | `geometry.primitives`, `kernel.analytic`, `morph.plan` |
| B-Rep update | topology-preserving geometry replacement (`UpdateFace/Edge/Vertex`); one 3D curve per edge; seam pcurve pairs; degenerate edges; tolerances measured (`CheckSameParameter` + 2 %), never raised to pass | `kernel.update` |
| Strict validation | S1 BRepCheck, S2 closure, S3 one solid with positive volume, S4 independent self-interference check (kernel analyzer reported next to it), S5 topology and ids, S6 entity tolerances over the reference, S7 accuracy at the nodes | `validation.strict`, `validation.selfint`, `validation.deviation` |
| Export | STEP (AP242, `write.precision.mode = 1`) and BREP; STEP re-import check (validity, topology invariants, vertices ≤ 1e-6 mm, tolerance-aware volume and area) | `kernel.io`, `validation.roundtrip` |
| Interfaces | `morph_cad`, `check_nodal_file`; CLI `check-nodes` and `morph` (`--worker`, `--timeout-s`, `--memory-budget-mb`, `--preserve-parametrisation`); exit codes 0/1/2/3/130 | `api`, `cli`, [API doc](../api/mode3.md) |

The pipeline follows the Mode 3 rules:
- the reference is never edited: a SHA-256 of its bytes is taken before and after, and a change is `REFERENCE.MUTATED`;
- every morph starts from the reference;
- fields are never reversed automatically;
- no FEM or inverse analysis is run.

**Scope limits.**
- General affine fields are not exact (they take the B-spline path).
- Assemblies, multi-solid and non-solid references are outside the tested scope.
- Between the nodes no accuracy claim is made.
- Preserving B-Rep entity identities does **not** preserve native NX or CATIA parametric feature histories. The result is a B-Rep with the reference's topology and ids, not a parametric model.

## 3. Self-interference (S4): investigation of the 9 Phase 3 strict failures

The Phase 3 probe had 9 strict failures on the 24 held-out cases. In 8 of them the
self-interference report came from the kernel's `BOPAlgo_ArgumentAnalyzer`; the 9th was an
edge-tolerance case. The study (`research/prototypes/si_study`,
`benchmarks/manifests/p4_si_study_results.json`) measured each option on a labelled corpus.
Corpus A has 168 valid shapes (real and synthetic) and 23 deliberately self-intersecting ones;
corpus B has 74 valid shapes and the same 23 intersecting ones.

| Method | False positives (valid flagged) A / B | False negatives (intersecting missed) A / B |
|---|---|---|
| kernel `BOPAlgo_ArgumentAnalyzer` (= `BRepAlgoAPI_Check`) | 41/168 (24 %) / 1/74 | 0/23 / 0/23 |
| kernel `BOPAlgo_CheckerSI.HasErrors` | 0 / 0 | **23/23** / 23/23 |
| periodic representation + ArgumentAnalyzer | 30/168 / 1/74 | 0 / 0 |
| seam splitting + ArgumentAnalyzer | 14/168 / 0/74 | 0 / 0 |
| **independent geometric check (adopted)** | **0** / **0** | **0 cleared**; 2/23 `inconclusive` in each |

The independent check was inconclusive on 6/168 and 3/74 valid shapes. Its rule (v3,
`sicheck.py` SHA-256 `4f6037d1…`) was frozen before the test run. Applied once to the 8
flagged held-out cases, it returned `clear` on all 8 (margins 0.048–0.49 mm). Those 8 failures
were therefore kernel false positives, not defects.

In production, S4 is the independent check: `clear` passes, `intersecting` fails with a
witness, and `inconclusive` makes the run `INCONCLUSIVE`. The kernel result is reported
alongside. Validation was not weakened: no tolerance is inflated and no inconclusive result is
upgraded. The cost is time (80–300 s per real part), and on real parts the result is usually
`inconclusive` (section 8).

## 4. Benchmark results per split

Rows come from `benchmarks/manifests/p4_summary.json`, with one row per (case, tier,
preserve flag). The test split was run once after the freeze (source tree SHA-256 `27c8c095…`,
default options SHA-256 `e2c2bb48…`, unchanged after the runs). Nothing was tuned on test
rows. Dev/val rows come from VS1–VS5. They were produced by the code of their increment and
were not all re-run on the frozen code. For the synthetic parts (entity tolerances 1e-7 mm) the
S6 change of VS5 makes no difference.

| Split | Affine (exact path) | Non-affine synthetic | Real SimJEB | All |
|---|---|---|---|---|
| fixed (15 named known-answer solids) | 15/15 | – | – | 15/15 |
| dev | 17/17 | 36/47 (2 inconclusive) | – | 53/64 |
| val | 9/9 | 19/26 | 0/16 (3 inconclusive) | 28/51 |
| test | 10/10 | 37/40 (1 inconclusive) | 0/4 (1 inconclusive) | 47/54 |

Counts are `success` / runs.

Test split by stage:

| Stage | Success |
|---|---|
| 1 rigid | 3/3 |
| 2 expansion/contraction | 5/5 |
| 3 primitives (non-affine) | 7/7 |
| 4 shafts/flanges | 4/4 |
| 5 disks/cover plates | 3/4 |
| 6 bending/torsion/ovalisation | 2/3 |
| 7 B-spline families | 4/4 |
| 8 brackets/blocks | 4/5 |
| 9 SimJEB | 0/4 |
| Phase 2/3 held-out inputs | 15/15 (16 runs; `bracket_002` combined with the default plan is also a stage-8 case and is counted once) |

**Strict predicate (S1–S6) in the test split.** All 50 synthetic runs pass S1–S3, S5 and S6.
S4 is `inconclusive` in 1 (`block_fillets` combined).

**The 24 Phase 2/3 held-out cases.** These are 8 test inputs × 3 Phase 2 variants. Production
has one algorithm (the joint solve with edge coupling) and one switch
(`preserve_parametrisation`), so the re-run is 8 inputs × 2 = 16 runs. The uncoupled variant
does not exist in production.

| Variant | n | Earlier result | Phase 4 production |
|---|---|---|---|
| Phase 2 J/convert | 8 | E8 assembly valid 4, Phase 3 probe strict 5 | – |
| Phase 2 J/refit | 8 | 0 and 7 | – |
| Phase 2 none/convert | 8 | 4 and 3 | does not exist |
| production, default plan | 8 | – | **8 `success`**; held-out misfit 0.0016–0.0039 mm, median 0.0022 |
| production, `preserve_parametrisation` | 8 | – | **8 `success`**; 0.0009–0.0038 mm, median 0.0019 |

The comparison is not like for like: the strict predicate, the nodal files and the number of
algorithms all differ.

## 5. Accuracy

The accuracy verdict (S7) is exact at the nodes. It takes the maximum of the nodal misfit
`|S(u_i,v_i) − (X_i+U_i)|` and the exact node-to-result distance. Training and held-out nodes
are reported separately; held-out nodes never decide anything. **No claim is made between the
nodes.** The benchmark's ground-truth-to-result distance is sampled (300 samples), so it is a
lower bound (`estimated`); nothing here is a certified bound. Results for the non-affine
synthetic runs:

| Split | Training misfit median / max (mm) | Held-out misfit median / max (mm) | GT→result sampled RMS median / max (mm) | Largest G1 normal jump (deg) | Largest edge tolerance (mm) |
|---|---|---|---|---|---|
| dev | 0.0022 / 0.096 | 0.0036 / 0.097 | 3.5e-4 / 4.4e-3 | 0.88 | – |
| val | 0.0032 / 0.077 | 0.0039 / 0.086 | 5.3e-4 / 6.3e-3 | 0.64 | – |
| test | 0.0021 / 0.0096 | 0.0020 / 0.0295 | 3.2e-4 / 2.2e-3 | 0.74 | 1.7e-3 (median 9.9e-5) |

The dev/val maxima are the ovalisation field, which is discontinuous on its axis, and the 0.5 mm
bending cases. The test GT→result sampled maximum is 0.0149 mm (shaft ovalisation); its median
is 0.0017 mm.

**Affine path.**
- The largest deviation from the exact transformed CAD is 1.1e-11 mm on the named solids and
  ≤ 2e-13 mm on vertices; 7.6e-7 mm on one val primitive family is the precision of its nodal file.
- Face types are identical in every affine run.

**Per tier**, test split, 50 synthetic runs. The runs are at `engineering`; the verdicts at the
other tiers are of the same result.

| Tier | Target (mm) | Pass |
|---|---|---|
| ultra | 0.001 | 17 |
| high | 0.005 | 47 |
| engineering | 0.010 | 48 |
| standard | 0.050 | 50 |
| coarse | 0.100 | 50 |

**Real fields (SimJEB).** These are reported where S6 passed.
- Held-out error was 1.7 % of the largest displacement at `engineering` (val 280, with and
  without kept analytic faces: 0.0111 mm) and 1.2 % at `coarse` (test 552).
- The 6–23 % of VS4 were measured at `coarse`, where the analytic-plan limit 0.5τ is 0.05 mm.
- Targets below a STEP file's own entity tolerances (0.010–0.19 mm) are `not_resolvable`.

**Not measured.**
- **G2 continuity is not evaluated** by the slice.
- Shared-edge consistency is measured as edge tolerance (curve-to-face distance) and the G1
  jump, not as curvature.
- Volume and area change are reported per job: about 1e-5 relative for the 0.1 mm non-affine
  fields, and +6.12 % for the 2 % uniform expansion, as expected. The benchmark does not
  aggregate them.

## 6. Runtime and memory

Per-run wall time is measured through the CLI, including process start. Peak memory is the
working set of the process.

| Group | Median / max (s) | Peak (MiB) |
|---|---|---|
| affine, synthetic | 2–4 / 14 | ≤ 210 |
| non-affine, synthetic (test) | 16 / 52 | ≤ 522 |
| non-affine, synthetic (dev/val) | 16–18 / 150 | ≤ 654 |
| SimJEB (real parts, 16k–31k nodes in val) | 236–244 / 641 (600 s budget plus process start) | ≤ 1510 |

On real parts, `validate_nodes` takes 22–42 s and `strict_validation` 80–300 s (S4). SimJEB 183
did not finish S4 within its 600 s budget.

**Worker runner** (measured):
- cooperative cancel: 0.28 s;
- hard termination after a 5 s grace: 5.14 s;
- crash: reported as `KERNEL.CRASH` with the stage;
- time and memory budgets: enforced.

## 7. Failed and non-successful cases

**Test split, synthetic.**
- `cover_plate` combined: accuracy (held-out 0.0295 mm > 0.010).
- Shaft ovalisation: accuracy (held-out 0.0102 mm). The test field is discontinuous on the axis.
- `block_fillets` combined: S4 `inconclusive`.

**Dev/val, synthetic.**
- Ovalisation fields: accuracy.
- Aerofoil bending at 0.5 mm: S6 (VS2 rows).
- Accuracy is lost where kept analytic faces sit next to B-spline faces: `disk_002` bending,
  held-out 0.0104 mm against 0.0058 mm B-spline-only; `disk_001` combined; `aerofoil_000`
  bending.
- S4 diagnostic shaft and disk cases.
- Shaft torsion and axial elongation: S4 `inconclusive`.

**SimJEB.** Load cases are in brackets. Rows marked VS4 ran on the VS4 code and were not
re-run: their crashes are fixed in VS5, and their S6 is the old absolute definition.

| Model | Engineering | Coarse |
|---|---|---|
| 121 (ver) | `failed`: S6 +0.037 mm, S4 `inconclusive` (VS5; the tessellation crash is now a reported angular fallback) | VS4: tessellation crash |
| 121 (hor) | VS4: tessellation crash | VS4: tessellation crash |
| 183 (ver) | `failed`: 600 s budget hit in S4, no verdicts (VS5; the edge-interpolation crash is fixed) | VS4: edge-interpolation crash |
| 280 (hor) | `inconclusive`: S4 and round trip; accuracy `not_resolvable` at 0.01 mm, floor 0.015 mm (VS5). With `preserve_parametrisation` the run hit the 600 s budget; a repeat with 1500 s outside the harness gave the same verdicts | VS4: `inconclusive` (S4), held-out 6.3 % |
| 290 (ver) | `failed`: S6 +0.0071 mm, also with `preserve_parametrisation` (VS5) | VS4: `inconclusive` (S4), held-out 22.7 % |
| 518 (ver, dia) | VS4: S6 fails, result edge tolerance 0.184 mm against a reference maximum of 0.0122 mm (the morph added about 0.17 mm), S4 `inconclusive` | VS4: same |
| 329 (ver, test) | `failed`: S6 +0.0154 mm, S4 `clear` | **`failed`: S1 invalid shape** (self-intersecting wires, unorientable faces; 84 analytic faces kept). A defect found after the freeze, not fixed |
| 552 (ver, test) | `failed`: S6 +0.0212 mm, S4 `inconclusive` | `inconclusive`: S4 and round trip; accuracy pass at 0.1 mm |

Correction made after the report was pushed: an earlier version of this report and of log 18
attributed 518's 0.184 mm to the reference. The reference maximum is 0.0122 mm, so 518 fails
S6 under the VS5 definition as well; it is the largest S6 increase measured.

## 8. Unresolved risks and limitations

1. **Real parts.**
   - The edge-curve update adds 0.007–0.037 mm (518: about 0.17 mm) of entity tolerance on B-spline-heavy real
     parts, so S6 fails at `engineering`.
   - 329 at `coarse` produced a BRepCheck-invalid shape (wire/pcurve update with many kept faces).
2. **S4 on real parts.** The independent check is inconclusive on most real parts and costs
   80–300 s; on 183 it did not finish in 475 s. It is sound (no false clear on the corpus) but
   too often undecided for real geometry.
3. **Analytic preservation versus held-out accuracy.** There is no training-only criterion yet;
   the cross-validation inside the training nodes was designed but not implemented. The
   neighbour-revert rule of VS4 never fired. Kept faces cost held-out accuracy in 3–4 synthetic
   cases.
4. **Accuracy between nodes.** Accuracy is exact only at the nodes. There is no
   result-to-ground-truth distance for non-affine fields, because the field is known only at
   points, and G2 is not evaluated.
5. **Dev/val rows mix code versions.** Only the test rows and 6 SimJEB val rows come from the
   frozen code. The dev/val success rate of the final code is not re-measured; this includes 10
   VS4 SimJEB rows, of which the crashes are fixed (518 fails S6 under either definition).
6. **Granularity.** The heartbeat entity is the stage message (no face or edge ids), and peak
   memory per stage is not reported.
7. **Coarse STEP tolerances.** With real STEP files the floor is the reference's own maximum
   entity tolerance, so most real parts are `not_resolvable` below `standard`.
8. **Untested issue codes.** 10 issue codes are produced only in end-to-end runs and are not
   asserted by a test (log 18, VS5).

## 9. Acceptance against the Phase 4 criteria ([14 §2](14_implementation_roadmap.md))

| # | Criterion | Result | Met |
|---|---|---|---|
| 4.1 | dependency rules | architecture test passes; only `kernel` imports OCC | yes |
| 4.2 | suite and lint | full suite (section 10) and ruff clean | yes |
| 4.3 | nodal input | Phase 2 validator reproduced (identical statuses on the Phase 2 scenarios); metre-scaled and offset files rejected with `UNITS`/`NODAL` issues | yes |
| 4.4 | affine fields | 51/51 runs valid closed solids, face types identical, deviation ≤ 7.6e-7 mm (vertices ≤ 2e-13 mm) | yes; the round-trip deviation is measured on vertices (VS1 deviation 4) |
| 4.5 | non-affine strict success ≥ 95 % dev/val (provisional); 100 % valid closed with equal topology; every failure coded | 75 % dev/val (55/73), 92.5 % test (37/40); 100 % valid closed with equal topology on synthetic parts (113/113); real parts 0/20 and one invalid; every failure coded | **no** (rate); yes (validity on synthetic, coding) |
| 4.6 | topology preservation in successful cases | 100 % (S5 is part of success) | yes |
| 4.7 | analytic preservation | 100 % kept under rigid motion and uniform expansion; kept faces within 0.5τ at the training nodes | partly: "on dense samples" is not verified (the field is known only at the nodes) |
| 4.8 | accuracy verdicts | exact at the nodes with [LB, UB]; no measurement-caused `not_resolvable`; `inconclusive` runs: 1/50 test and 2/73 dev/val synthetic non-affine (S4), 4/20 real | yes on synthetic; real parts above 5 % |
| 4.9 | against E8 (median 5.1e-3 mm) | held-out nodal misfit median 0.0022 mm (default) and 0.0019 mm (preserve) on the 8 E8 inputs | yes on the nodal measure; not like for like (nodal misfit vs Hausdorff) |
| 4.10 | STEP round trip | passes in every synthetic success; `inconclusive` only through S4 after re-import | yes, with vertex-based deviation |
| 4.11 | cancellation, progress, crash | 0.28 s / 5.14 s; monotone progress; `KERNEL.CRASH` | yes |
| 4.12 | determinism | decisions, ids, issues and face plans identical; numbers to 1e-9 relative (residuals also 1e-9 mm absolute) | yes |

## 10. Tests and checks

**Full suite** (`-m "not gui"`): 590 passed, 1 deselected, in 295 s at the VS5 boundary on an
idle machine (591 tests including the `gui` test).
- 29 tests are marked `slow`.
- The fast suite (`-m "not gui and not slow"`) is 561 tests in 89 s.
- The tests include malformed input, inconsistent units, insufficient correspondence, invalid
  geometry, worker cancellation, hard termination, crash and budget recovery, and determinism.

**`ruff check` and `ruff format --check`** are clean repo-wide.

**The GUI test deselected in Phase 3** (`test_native_viewer_in_pyside6_widget`) passes on this
interactive desktop (`pytest -m gui`). It was deselected only to avoid opening windows; the
blocker is a headless machine (OpenGL needs a desktop session), not a defect.

**End-to-end CLI.** I re-checked each increment:
- metre-scaled input rejected;
- rigid at `ultra`;
- bending and torsion at `engineering`;
- worker mode with progress;
- the reference hash unchanged in every run.

At the end, the README quick start was run as written:
- the example was generated;
- `check-nodes` passed;
- bending in worker mode gave `success` with 3 of 7 analytic faces kept;
- uniform expansion at `ultra` gave `success` on the exact path;
- the reference SHA-256 was unchanged;
- no process was left behind.

## 11. Architecture deviations

All are recorded with their reason in [18](18_phase4_implementation_log.md); there are about 40
across VS0–VS5. The ones that change a documented rule:

- **S4.** S4 is the independent three-valued check, not the kernel analyzer. A new run status
  `INCONCLUSIVE` (exit 3) was added (VS2 1–2).
- **S6.** S6 judges the tolerance a morph adds over the reference entity. The floor includes the
  reference's largest entity tolerance, so targets below it are `not_resolvable` (VS5 1, which
  withdraws VS1 7). On synthetic parts both definitions agree.
- **No general-affine exact path** (VS1 1): `GTransform` turns planes into B-splines.
- **STEP round-trip deviation** is measured on vertices plus tolerance-aware volume and area
  (VS1 4, VS2 4).
- **Analytic faces.** The misfit is distance to the refit; the slip is reported (VS3 2).
- **`Mode3Options` defaults** take the E8-validated values (VS2 3); `preserve_parametrisation`
  defaults to off (VS3 1).
- **Fallbacks.** The tessellation angle fallback and the coarser edge-fit fallback always raise
  an issue (VS5 2–3).
- **Memory** is read at stage boundaries, not by a sampler thread (VS0 9), because OCC holds the
  GIL.

## 12. Process record

- **8-hour stall.**
  - Cause: an orphaned base-Python process left over from a Phase 2 heredoc busy-looped for
    hours (27,316 CPU-s), and an idle runtime-probe orphan stayed alive.
  - Both were stopped. The orphan's parent shell then re-ran a probe and edited a committed
    file; the file was restored and the re-run output matched.
  - Since then:
    - per-case timeouts of 300 s for synthetic cases and 600 s for SimJEB;
    - job budgets and at most 2 workers;
    - targeted tests during increments and the full suite at increment boundaries;
    - write scopes for agents;
    - a process check after each increment.
- **Scope breach.** A repo-wide `ruff format --fix` by the VS0 agent touched files of the
  parallel S4 study. Repo-wide fixes are now excluded from agent scopes.
- **VS1 scope reduction.** On review, VS1 was cut to the exact affine path plus validation, with
  no general-affine path and about 30 tests. It finished in about 21 min of agent time.
- **Agent time estimates were inflated.** These are the measured agent durations:

  | Increment | Measured | Claimed |
  |---|---|---|
  | VS2 | 38 min | 3 h |
  | VS3 | 58 min | 4 h |
  | VS4 | 57 min | 2.5 h |
  | VS5 | 71 min | 3.5 h |

  Benchmark compute in VS5 was about 65 min.
- **Ruff.** The VS3 agent reported ruff as missing and left 8 lint errors and 10 unformatted
  files; they were fixed before the commit.
- **Stray processes.** Three bare `python -` runs, in VS1, VS4 and VS5, hung on the MKL
  conflict and were stopped by the agents; no output of them was used.

## 13. Commits (local on `Development`, not pushed)

| Commit | Content |
|---|---|
| `1760e99` | VS0: production foundation and Mode 3 input skeleton |
| `60b81d8` | VS1: exact affine path, strict validation, STEP round trip |
| `82cea33` | self-interference study for S4 (research) |
| `edec271` | VS2: non-affine B-spline morph with topology-preserving update |
| `67c87e3` | VS3: analytic surface preservation |
| `2b020dd` | VS4: worker-process runner, complex parts, SimJEB fields |
| `6eb1f62` | VS5: hardening, freeze, held-out and test runs, API docs |
| (this commit) | this report, the index and the README link |

## 14. Decisions requested

1. **Push.** Approve pushing the Phase 4 commits to `origin/Development`. No push has been made.
2. **Phase 5 entry.** Phase 5 starts only on approval. Its first items follow from section 8:
   - the real-part S6 gate (the edge update);
   - the 329 invalid shape;
   - S4 decidability and runtime on real parts;
   - the cross-validation criterion for kept analytic faces;
   - G2 evaluation.

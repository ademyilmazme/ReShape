# Mode 3 (CAD morphing): API, CLI and contract

Phase 4 vertical slice, restricted scope. Mode 3 takes a reference CAD (STEP) and an
externally computed nodal displacement field and returns a morphed B-Rep with the **same
topology and entity ids** as the reference, validated by a strict solid predicate. ReShape
performs no finite-element, thermal or structural analysis: the field is an input.

Design documents: [architecture 03](../architecture/03_data_models_and_contracts.md)
(interfaces), [06](../architecture/06_brep_reconstruction_strategy.md) (strict predicate),
[07](../architecture/07_tolerance_strategy.md) (tolerances),
[08](../architecture/08_errors_and_diagnostics.md) (issues),
[09](../architecture/09_validation_and_measurement.md) (validation and measurement),
[15](../architecture/15_mode3_vertical_slice.md) (slice), and the implementation log
[18](../architecture/18_phase4_implementation_log.md) (deviations, measured results).

## 1. Python API

```python
from reshape.api import morph_cad, check_nodal_file, Execution, Mode3Options, ToleranceSpec
```

### `morph_cad`

```python
morph_cad(reference, nodal_file, *, tolerance, semantics, direction="unspecified",
          options=None, output_dir=None, cancel=None, progress=None, execution=None) -> RunResult
```

| argument | meaning |
|---|---|
| `reference` | path of the reference STEP file. Never modified (the run compares a BinTools SHA-256 before and after: `REFERENCE.MUTATED` is fatal). |
| `nodal_file` | path of the nodal CSV/TXT file (section 4). |
| `tolerance` | a tier name (`"ultra"` 0.001 mm, `"high"` 0.005, `"engineering"` 0.010, `"standard"` 0.050, `"coarse"` 0.100) or a `ToleranceSpec(absolute_mm=..., relative=..., combine="stricter"\|"looser")` (relative to the bounding-box diagonal). |
| `semantics` | what the field means; a recorded label, never inferred: `forward`, `converged_inverse`, `reversed_approximation` (warning: first order only), `unknown` (warning). |
| `direction` | `hot_to_cold`, `cold_to_hot` or `unspecified`; a label only. **Displacements are applied as given and never reversed.** |
| `options` | `Mode3Options` or a mapping (unknown keys raise `ConfigError`). See below. |
| `output_dir` | job directory (section 3). `None`: nothing is written, the result still carries the report. |
| `cancel` | a `CancelToken`; cooperative cancellation, checked between and inside stages. |
| `progress` | an object with `report(stage, fraction, message="")`; fractions are monotone. |
| `execution` | `Execution(...)`: where the run happens. |

It never raises for a failed run; it returns a `RunResult`. Misuse (bad argument types, unknown
option keys) raises `TypeError` / `ConfigError` / `ValueError`.

`Execution(mode="in_process" | "worker", timeout_s=None, memory_budget_mb=None, grace_s=5.0,
blas_threads=None)`. In `worker` mode the job runs in a spawned process (one job per process):
it can be cancelled (cooperatively, then terminated after `grace_s`: `CANCELLED.REQUESTED` /
`CANCELLED.TERMINATED`), is held to a wall-time budget (`RESOURCE.TIME_BUDGET`) and a
working-set budget (`RESOURCE.MEMORY_BUDGET`), and a crash of the kernel is `KERNEL.CRASH` with
the stage of the last heartbeat. Budgets need `mode="worker"`. A worker job needs a job
directory; without `output_dir` a temporary one is created and kept.

`Mode3Options` (frozen dataclass; `to_dict()`, `from_mapping()`, `fingerprint()` = the
configuration hash of the report) - defaults in brackets:

| option | meaning |
|---|---|
| `holdout_fraction` (0.2) | nodes kept out of the fit to measure the transfer error (seeded, per node) |
| `smoothing` (0.1), `nodes_per_pole` (4.0) | control-net smoothing weight, node density that stops knot refinement |
| `coupling_weight_g0` (10), `coupling_weight_g1` (1) | joint edge coupling (position, tangent) |
| `keep_analytic` (True) | keep analytic faces where the data allow (plan per face, section 6) |
| `preserve_parametrisation` (False) | `True` forces every face to B-spline (the fixed (u, v) parametrisation is kept; no analytic face survives) |
| `require_certified_accuracy` (False) | reserved |
| `unit_factor` (None) | declared factor from file units to mm (None means 1) |
| `input_uncertainty_mm` (0.0) | stated precision of the nodal data (raises the achievability floor) |
| `budget` | `ErrorBudget(surface_share=0.5, edge_share=0.25)`: shares of the target |
| `thresholds` | `NodalThresholds` of the nodal validation (units, offsets, coverage, far nodes, ...) |
| `seed` (0) | seed of every pseudo-random choice (hold-out, subsets) |

### `check_nodal_file`

```python
check_nodal_file(reference, nodal_file, *, semantics=None, direction=None, unit_factor=None,
                 options=None, cancel=None) -> NodalValidationReport
```

Validates the nodal file against the reference without morphing. Unreadable input does not
raise: the report carries one failed check and its fatal issue. `report.passed`,
`report.checks`, `report.issues`, `report.summary()`. `unit_factor` is the user-declared
factor to mm and is never inferred.

### `RunResult`, `Status`, exit codes

`RunResult(status, outputs, validation, issues, report, nodal)`; `outputs` maps `"report"`,
`"report_md"`, `"step"`, `"brep"` (or `"partial_step"`, `"partial_brep"`) to files; `issues_with(code)`;
`ok` is `status is SUCCESS`.

| `Status` | meaning | CLI exit code |
|---|---|---|
| `SUCCESS` | S1-S6 pass, the STEP round trip passes and the accuracy verdict at the target is `pass` | 0 |
| `FAILED` | a strict criterion fails, the round trip fails, the accuracy verdict is `fail`, or a fatal input / kernel problem; partial artefacts carry a `partial_` prefix | 1 |
| `NOT_RESOLVABLE` | valid solid, nothing fails, but the target is below the achievability floor or the accuracy bracket straddles the target; result files are kept | 3 |
| `INCONCLUSIVE` | nothing fails but S4 (self-interference, independent three-valued check) could not be decided, in memory or after the round trip; result files are kept; **never upgraded** | 3 |
| `CANCELLED` | cancelled by the caller | 130 |

CLI usage errors exit with 2. `check-nodes` exits 0 (passed), 1 (failed), 2 (usage).

## 2. Command line

```
python scripts/reshape.py morph --reference ref.step --nodes nodes.csv (--tier T | --target-mm X | --target-rel R)
                        --semantics {forward,converged_inverse,reversed_approximation,unknown}
                        [--direction {hot_to_cold,cold_to_hot,unspecified}] [--unit-factor F]
                        [--preserve-parametrisation] --out JOBDIR
                        [--worker [--timeout-s S] [--memory-budget-mb M] [--grace-s G]]
python scripts/reshape.py check-nodes --reference ref.step --nodes nodes.csv [--unit-factor F]
```

`python -m reshape ...` is the same once `src` is on `PYTHONPATH` (the package is not installed). `-v` / `-vv` raise
the log level. Quick start with generated example data: README, "Quick start (Mode 3)".

## 3. Job directory

```
<out>/
  report.json          the report (schema below); always written, also for failed runs
  report.md            the same as a Markdown summary
  outputs/
    result.step        morphed B-Rep (AP242 where the writer accepts it, else AP214)
    result.brep        the same shape, OpenCascade BinTools (exact round trip of the in-memory result)
    partial_result.*   instead of the two above when the run is FAILED after a shape existed
  checkpoints/         stage checkpoints (reserved)
  job.log.jsonl        event log of the worker runner (worker mode only)
  worker_result.json   result of the worker process (worker mode only)
```

Input files appear in the report by name and SHA-256 only, never by absolute path.

## 4. Nodal file contract

* Text file, CSV or whitespace/semicolon separated; the delimiter is taken from the first data
  row. Optional comment lines (`#` or `//`) before the data; `# units: mm` and similar are
  **recorded and checked, never used to rescale**.
* Columns `Node ID, X, Y, Z, UX, UY, UZ`. With a header the columns are found by name (common
  aliases such as `NID`, `DX`, `U1` are accepted, in any order; extra named columns are ignored
  and recorded; a missing or doubly mapped column is an input error). Without a header the file
  must have exactly seven columns in this order.
* Node IDs are unique integers (duplicates and non-positive ids are fatal; gaps are an info:
  a node file may be a subset of an FE model).
* **Units:** coordinates and displacements in the same length unit, **millimetres unless a
  `unit_factor` is declared**. A declared unit that disagrees with the applied factor is fatal
  (`UNITS.DECLARED_MISMATCH`); a bounding-box ratio that suggests another unit is fatal
  (`UNITS.SCALE_MISMATCH`) and names the factor to declare. Units are never inferred.
* **Coordinates** are those of the nominal reference geometry (the nodes lie on or within a
  small distance of the reference surface, in the CAD coordinate system). `X` are positions
  *before* the displacement.
* **Semantics:** `U` is the displacement of node `X` to its new position, `X + U`, computed on
  the reference geometry (`forward`). It is applied exactly as given. Reversed or inverse
  fields are *labels* (`converged_inverse`, `reversed_approximation`) that change the reported
  caveats, never the numbers; ReShape performs **no automatic reversal** and no inversion.
* **Direction** (`hot_to_cold`, `cold_to_hot`, `unspecified`) is a label for the record.
* Validation (all reported separately): columns, duplicate/missing ids, finite values,
  declared units, unit scale, coordinate-system hint, node-to-CAD distance (exact and mesh),
  face coverage, displacement magnitude / outliers / neighbour jumps. Fatal findings stop the
  run before any geometry is changed.

## 5. Report schema (`report.json`, `schema_version` 1)

Top level: `schema_version`, `created_utc`, `mode` (`"mode3"`), `status`, `environment`
(Python, platform, library and OpenCascade versions), `inputs` (name, SHA-256, bytes),
`configuration` (`hash`, `values`), `tolerance`, `stages` (name, status, seconds, working set),
`peak_working_set_bytes`, `verdicts`, `issues`, `sections`.

* `tolerance`: `spec`, `target_mm`, `floor_mm`, `floor_terms_mm`, `resolvable`, `vertex_tol_mm`,
  `budget` (shares and mm), `resolvable_tiers`.
* `verdicts`: `strict_predicate` (`pass` / `fail` / `inconclusive`), `S1`..`S6`,
  `step_roundtrip`, `accuracy_target`, `accuracy_<tier>` (`pass`, `fail`, `inconclusive`,
  `not_resolvable`).
* `sections`: `reference` (counts, surface types, bounding box, unit), `nodal_field`,
  `nodal_validation` (checks, thresholds), `affine_test` (the rigid / similarity fits and the
  residuals), `morph` (association, solver info, `face_plans` with the evidence and reason per
  face, `analytic_faces` kept / total, `analytic_revert_rounds`, `neighbour_rule`,
  `analytic_slip`, the update report with edge/vertex tolerances and `edge_fit_fallbacks`,
  reference checksum before/after), `strict_validation` (S1-S6 with details; S4 carries the
  independent check, the kernel analyzer result, margin and witnesses; S6 the absolute maxima
  and the increase over the reference), `roundtrip`, `deviation` (nodal misfit at training and
  held-out nodes, node-to-result distance, combined bracket with its basis, tier verdicts,
  mass change, edge-curve and G1 consistency).

Every measured number is a bracket with a basis (`exact`, `bounded`, `estimated`). The report
states, in the deviation section, that **no claim is made between the nodes**.

## 6. What is decided and how

* **Affine fields** (rigid or similarity within `0.5 tau` on all nodes) take the **exact
  transform path**: all analytic faces stay analytic, ids and topology are unchanged. A *general*
  affine field (e.g. anisotropic stretch) is **not** on this path: it goes to the B-spline path.
* **Other fields** take the **B-spline morph**: the reference is converted to rational B-splines
  (topology preserved), one joint least-squares solve with edge coupling, topology-preserving
  geometry update. A per-face plan keeps an analytic face (plane, cylinder, cone, sphere,
  torus) when its free refit on the training nodes meets `0.5 tau` and every adjacent edge and
  vertex stays within `0.25 tau`; otherwise the face becomes a B-spline (reasons in the report).
* **Strict solid predicate** (each reported separately; nothing is repaired or relaxed):
  S1 `BRepCheck`, S2 closure, S3 solid structure (count, closed shells, volume, orientation),
  S4 no self-interference (independent three-valued check), S5 topology equal to the reference,
  S6 entity tolerances. **S6 judges what the morph adds:** for every entity id
  `max(result tolerance - reference tolerance, 0) <= 0.25 tau`; the absolute maxima are reported
  as well. The reference's own entity tolerances (SimJEB STEP files: 0.010-0.19 mm) are
  inherited by a morph and cannot be removed by it. The same maximum enters the achievability
  floor, so a target below it is `NOT_RESOLVABLE`, not a failure.
* **Accuracy** (S7) is a statement about the nodes: the exact misfit of the result at the
  fixed (u, v) of each node and the exact node-to-result distance, training and held-out
  separately, judged against the tier by the interval rule of architecture 07.
* **STEP round trip**: the result is written, re-read and compared (S1-S5 on the re-import,
  vertex positions <= 1e-6 mm, volume and area within the entity tolerances).

## 7. Issue codes

Codes are `FAMILY.NAME`; severities `info`, `warning`, `error`, `fatal`; each has an entity list,
`measured` / `limit` / `unit` where numeric. Families:

| family | covers |
|---|---|
| `INPUT` | file not found / empty / unreadable, STEP and BREP read or write failures, nodal file format (columns, header, ragged rows, non-numeric, non-finite, bad unit factor) |
| `UNITS` | scale mismatch and suspect scale, declared-unit mismatch, applied factor, coordinate-system hint |
| `NODAL` | duplicate / non-positive ids, id gaps, offset to the CAD, far nodes, uncovered faces, displacement size / outliers / neighbour jumps, subset checks |
| `TOLERANCE` | target below the floor, target within 10x of the floor |
| `MORPH` | semantics unknown / reversed, affine model selected, non-affine field, unassociated nodes, faces without nodes, artificial samples, types converted |
| `KERNEL` | OpenCascade errors and failed builders, tessellation failure and its angular fallback, edge-fit fallback, worker crash (`KERNEL.CRASH`) |
| `VALIDATION` | S1-S6 failures, S4 inconclusive, kernel false positive (info), accuracy above target / inconclusive / not resolvable |
| `IO` | STEP round-trip mismatch |
| `REFERENCE` | reference mutated (fatal) |
| `RESOURCE` | wall-time or memory budget exceeded |
| `CANCELLED` | requested / terminated |
| `PIPELINE`, `INTERNAL` | stage not available, unexpected exception (bug barrier) |

Fallbacks that keep a run going are always issues: `KERNEL.TESSELLATION_FALLBACK` (the mesher
dropped a face at the requested angular deflection; a larger angle is used with the **same linear
deflection**), `KERNEL.EDGE_FIT_FALLBACK` (a very short edge curve was interpolated through
fewer samples; the deviation is part of the measured edge tolerance and S6 judges it).

## 8. Supported scope, and what is not

Supported (Phase 4, measured on synthetic parts and on SimJEB, see log 18):

* single-solid STEP references (AP203/214/242), millimetre geometry (other STEP length units are
  converted and reported);
* rigid, similarity and general fields on analytic, B-spline and mixed parts with fillets;
* strict validation, STEP + BREP export, reproducible reports (decisions, ids and issue codes
  identical across runs; numbers to 1e-9 relative);
* cancellation, wall-time and memory budgets in worker mode.

Not supported or not claimed:

* **No FEM and no field generation**; no inversion or reversal of a field (a `reversed_*`
  label only changes the report); no unit inference.
* **General affine fields are not exact**: only rigid and similarity maps take the exact path;
  a general affine field is morphed through the B-spline path.
* **S4 can be inconclusive on complex parts.** On the real SimJEB parts the independent check
  was inconclusive on every completed run except one (test model 329 at `engineering`: `clear`;
  near-edge bands, normal changes above 60 degrees between samples). The status is then
  `INCONCLUSIVE`, never `SUCCESS`.
* **Accuracy on real FE fields is limited.** Held-out error on SimJEB: 1.7 % of the largest
  displacement at `engineering` (val 280, with and without analytic faces), 1.2 % at `coarse`
  (test 552); the 6-23 % of VS4 were measured at `coarse`, where the analytic-plan limit
  `0.5 tau` is 0.05 mm (log 18, VS5 diagnostic). The criterion for keeping analytic faces from
  training data alone (cross-validation) is **not implemented** and remains an open gap.
  Accuracy failures are reported, not hidden.
* **Real parts (SimJEB) did not reach `SUCCESS` in any of the 20 SimJEB rows (val 16, test 4) at
  `engineering` or `coarse`** (S6 increase of the edge tolerances 0.007-0.037 mm; S4
  inconclusive; one `BRepCheck`-invalid result at `coarse`; one model exceeds a 600 s budget in
  the strict validation). Synthetic parts in the test split: 47 of 50 `success` (32 of 35 stage
  cases, 15 of 15 held-out rows; log 18, VS5).
* **Real STEP files carry coarse entity tolerances** (SimJEB: up to 0.19 mm). Targets below the
  reference's own tolerance are `NOT_RESOLVABLE`; the morph does not remove them.
* Preserving B-Rep entity ids does **not** preserve native NX / CATIA feature histories: the
  result is a B-Rep with the reference's topology and ids, not a parametric model.
* Assemblies and multi-solid references, compound reference with several roots, non-solid
  references and periodic / closed solids with degenerate topology beyond those tested are
  outside the tested scope.
* Between the nodes no claim is made; the independent distance measures in the benchmarks are
  sampled lower bounds.

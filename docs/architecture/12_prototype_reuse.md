# 12 — Reuse of the benchmark framework and the research prototypes

Deliverable 11. The question for each Phase 2–3 component: can production code reuse it,
and how, without breaking two rules:

- research stays separate from production ([01 §5](01_context_and_principles.md), principle 10);
- the benchmark stays independent of the algorithms it evaluates (principle 9).

## 1. Reuse modes

| Mode | Meaning |
|---|---|
| **promote** | The code is close to production quality. It is copied into `src/reshape/`, cleaned to the contracts of [03](03_data_models_and_contracts.md), and its tests are ported. The original stays where it is, so `rsbench` and the prototypes keep working unchanged. |
| **re-implement** | The *findings* and the *known-answer tests* are reused; the code is written anew, because the prototype mixes concerns, is monolithic or was shaped by the experiment. |
| **benchmark only** | Stays in `rsbench` and is never imported by `src/`: ground-truth generators, independent metrics, dataset tooling. |
| **retire** | Superseded or negative result; kept in `research/` as the record of the experiment. |

Copying promoted code instead of importing it duplicates a little code. That is deliberate:
the benchmark must remain an independent check, and research code must be free to change.
Cross-tests compare the two copies on known-answer cases, so a divergence is noticed.

## 2. Benchmark framework (`benchmarks/rsbench`)

| Component | Lines | Reuse | Target | Notes |
|---|---|---|---|---|
| `tolerances.py` (targets, floor, verdicts) | 143 | promote | `reshape.core.tolerance` | adds the measurement-uncertainty rule of [07 §2](07_tolerance_strategy.md) |
| `types.py` (`FaceGT`, `MeshGT`, `PartGT`) | 98 | benchmark only | — | ground-truth types |
| `occ_utils.py` (face maps, tessellation with exact labels, STEP/STL I/O) | 183 | re-implement | `reshape.kernel.topology`, `kernel.io` | production I/O adds units, XDE names, error wrapping; rsbench keeps its own independent copy |
| `manifest.py` (splits, checksums, environment record) | 89 | partial promote | `reshape.pipeline.report` (environment record, checksums) | splits are benchmark only |
| `deform/fields.py` (analytic fields, inverses) | 698 | **benchmark only** | — | production never generates deformation fields (PD-4) |
| `deform/nodal_io.py` (Node ID, X, Y, Z, UX, UY, UZ reader/writer) | 191 | promote (reader) | `reshape.morph.nodal_io` | the writer stays in rsbench |
| `deform/validate.py` (units, coordinate system, coverage, consistency checks) | 477 | promote | `reshape.morph.validate` | thresholds become explicit configuration; uses `kernel` exact queries instead of `MeshGT` |
| `deform/inputs.py`, `examples.py` | 569 | benchmark only | — | input generation |
| `metrics/brep.py` (validity, watertightness, topology counts) | 255 | re-implement | `reshape.validation.strict` | strict predicate of [06 §1](06_brep_reconstruction_strategy.md); rsbench keeps its own check, and the two are cross-tested |
| `metrics/distance.py`, `sampling.py` (sampled two-sided distances) | 486 | benchmark only | — | superseded for fine tiers by exact evaluation ([09](09_validation_and_measurement.md)) |
| `metrics/displacement.py`, `continuity.py` | 339 | re-implement (self-check subset) | `reshape.validation` | runtime self-validation of displacement preservation and G0/G1 |
| `metrics/segmentation.py`, `features.py`, `report.py`, schema | 433 | benchmark only | — | |
| `metrics/perf.py` (time, peak memory) | 127 | promote | `reshape.pipeline.resources` | resource monitoring and budgets |
| `synth/` (12 families, exact ground truth) | 1564 | benchmark only | — | also the source of test fixtures for production tests |
| `datasets/` (audits, subsets) | 1253 | benchmark only | — | |

## 3. Research prototypes (`research/prototypes`)

| Prototype | Reuse | Target | What is kept |
|---|---|---|---|
| `fitting/fit.py` (faithful and orthogonal fits, `Prep` centring/scaling, closed-form seeds) | re-implement | `reshape.fitting.analytic`, `reshape.geometry.frame` | verified formulas (02, `support/check_fitting_formulas.py`), conditioning by `Frame`, E4 known-answer tests (1e-14 mm) |
| `fitting/fillet.py` | re-implement | `reshape.recon.fillets` | tangent-contact estimator for 1-facet fillets, two-facet exact case (E5) |
| `fitting/constraints.py` | re-implement | `reshape.fitting.constraints` | statistical acceptance test (E6, provisional) |
| `edges_segmentation/meshgraph.py` (edge table, dihedrals, aspect) | promote | `reshape.mesh.topology`, `mesh.attributes` | vectorised edge table |
| `edges_segmentation/classifiers.py` | partial promote | `reshape.recon.edges` | dihedral threshold and the shallow-kink run rules only; **retire** the θ/2 tangent signature (F1 0.09) and SmI |
| `edges_segmentation/segment.py`, `fits.py` | retire (baseline) | — | kept as the E3 baseline that production segmentation must beat; facet-consistency rule re-implemented in `reshape.fitting` |
| `morphing/nurbs.py` (basis derivatives, design matrices, refinement) | promote | `reshape.geometry.bspline`; conversion to/from `Geom_BSplineSurface` in `reshape.kernel.convert` | vectorised evaluation and refinement |
| `morphing/solve.py` (TSVD, sparse regularised normal equations, smoothing rows, pole ties) | promote | `reshape.morph.solve` | solver set and smoothing (E8) |
| `morphing/assoc.py` | re-implement | `reshape.morph.associate` | exact-projection association; the candidate prefilter moves to `mesh` spatial index |
| `morphing/analytic.py` (free analytic refit) | promote with changes | `reshape.morph.plan` | acceptance on dense face samples and edge compatibility, not nodes only (requirement 5.2) |
| `morphing/morph.py` (809-line pipeline, J/S coupling) | re-implement | `reshape.morph.transfer`, `solve`, `update` | joint G0/G1 coupling algorithm as the reference; options as configuration |
| `morphing/assemble.py` (face rebuild + sewing) | **retire** | — | negative result (8/24 valid), replaced by the topology-preserving update ([06](06_brep_reconstruction_strategy.md)) |
| `morphing/evaluate.py` | benchmark only | rsbench (E8 evaluation) | superseded for fine tiers by exact evaluation |
| `e9_proximity` | findings only | `reshape.mesh.spatial` | rtree for needle-heavy tessellations; cKDTree for regular meshes (E9) |
| `brep_update` (Phase 3 probe) | re-implement | `reshape.kernel.update` | the update procedure and its API findings ([06 §3](06_brep_reconstruction_strategy.md)) |
| `exact_eval` (Phase 3 probe) | promote into rsbench; re-implement the runtime subset | `rsbench.metrics` (exact evaluation), `reshape.validation.deviation` | known-answer tests, bound procedure ([09](09_validation_and_measurement.md)) |
| `runtime_probe` (Phase 3 probe) | findings only | [10](10_execution_performance_memory.md) | measured throughput, memory, threading and cancellation facts |

## 4. Rules for promotion

1. Port the prototype's tests first, then the code. The ported tests must pass unchanged in
   their numerical tolerances.
2. Replace dictionaries of parameters (`dict` geometry in the prototypes) by the frozen models
   of [03 §4](03_data_models_and_contracts.md).
3. Remove experiment logic from production modules: sweeps, timing loops, JSON row writers.
4. Move every OCC call into `kernel`.
5. Keep the prototype untouched, so the Phase 2 results stay reproducible.
6. Record the provenance in the module docstring: "promoted from
   `research/prototypes/<path>`, Phase 2 experiment E<n>".

# 19 — Benchmark specification (Phase 2)

How ReShape is benchmarked: tolerances, ground truth for each mode and intent, input
contracts, dataset splits, acceptance criteria, reproducibility and reporting. The
framework lives in `benchmarks/rsbench/` (research tooling, not production code); the
datasets are audited in [18](18_dataset_audit.md); experiment results are in
[20](20_phase2_experiments.md).

## 1. Tolerances

No universal reconstruction tolerance is hard-coded (`rsbench/tolerances.py`).

**Targets.** A benchmark run states a target: an absolute value in mm, a value relative to
the bounding-box diagonal, or both (by default the stricter applies). The initial named
targets are:

| Tier | Target |
|---|---|
| Ultra Precision | 0.001 mm |
| High Precision | 0.005 mm |
| Engineering | 0.010 mm |
| Standard | 0.050 mm |
| Coarse | 0.100 mm |

They are benchmark targets, not guaranteed accuracies.

**Achievability floor.** For each input the framework computes the smallest deviation the
data and the measurement can resolve:

$$
f=\underbrace{\varepsilon_c\max_i\lVert\mathbf x_i\rVert_\infty}_{\text{quantisation (hard bound)}}
+\sqrt{(\kappa\,\varepsilon_{64}D)^2+\sigma_{\text{in}}^2+r_{\text{meas}}^2+\delta_{\text{tess}}^2},
$$

with $\varepsilon_c=2^{-24}$ for float32 inputs (binary STL) and $2^{-53}$ for float64,
$D$ the bounding-box diagonal, $\kappa$ a conditioning factor (default $10^3$),
$\sigma_{\text{in}}$ the stated input uncertainty (noise, FE result precision, printed
digits), $r_{\text{meas}}$ the resolution of the metric (sampling density, evaluation
deflection), and $\delta_{\text{tess}}$ the source deflection, included only for quantities
evaluated between input vertices. A result is reported as **pass**, **fail** or **not
resolvable** (target below the floor). Example: a float32 STL placed 50 m from the origin
cannot resolve 0.001 mm ($2^{-24}\cdot 50\,000\approx 0.003$ mm).

**Tolerance flow.** The target is an input, like the mode and the intent. Stage tolerances
(vertex tolerance, fit acceptance $\tau_{\text{rec}}$, kernel tolerances) are derived from
the target and the floor ([02 §9](02_mathematical_foundations.md),
[11 §6](11_proposed_reconstruction_methodology.md)); the floor is reported with every
result.

## 2. Modes, intents and ground truth

ReShape performs no FEM, thermal, structural or inverse analysis. Deformation fields in
the benchmarks are mathematical (`rsbench/deform/fields.py`): rigid motion, uniform
expansion, axial elongation with Poisson contraction, bending, torsion, non-uniform radial
expansion, local deformation, and combinations. Ground truth is always produced by exact
construction or exact analytic evaluation, never by the approximation a prediction would
use.

| Mode | Input generated | Design Intent ground truth | As-Is ground truth |
|---|---|---|---|
| 1. STL → CAD | kernel tessellation of an exact part (float32 STL), deflection variants, far-from-origin variant; for deformed input the deformed tessellation | the exact part: faces with types and parameters, edges with continuity, features with parameters, volume, area | for undeformed input the exact part; for deformed input exact samples $\varphi(S_0(u,v))$ of every face, and the exact deformed CAD for affine fields |
| 2. CAD + deformed STL → CAD | nominal STEP + deformed STL from an independent tessellation; correspondence withheld from the method | the nominal CAD (deviation reported, not removed silently) | exact samples $\varphi(S_0(u,v))$ with face id and $(u,v)$; exact deformed CAD for affine fields |
| 3. CAD + nodal data → CAD | nominal STEP + nodal file (Node ID, X, Y, Z, UX, UY, UZ) from an independent node set (different tessellation or surface sample) | the nominal CAD | exact samples $\varphi(S_0(u,v))$ for every material point $(u,v)$; exact deformed CAD for affine fields |

Real-data ground truth: ABC (STEP + meshes; labels as found in [18](18_dataset_audit.md)),
Fusion 360 Gallery (sketch-extrude sequences, segmentation labels), SimJEB (nominal STEP +
nodes + exact nodal displacements for Modes 2 and 3; deformed OBJ for Mode 1 As-Is),
Fit4CAD (primitive labels and parameters for recognition), Thingi10K (defect robustness
only; no CAD ground truth).

**Hot-to-cold and cold-to-hot.** The same Mode 3 algorithm applies whichever field it is
given; the direction is a metadata label only. ReShape never reverses displacement vectors.
For round-trip benchmarks the generator supplies an externally computed inverse field as
test data (exact for affine fields; by fixed-point inversion of the analytic field
otherwise, with its residual recorded).

## 3. Mode 3 input contract

A nodal data file is CSV or TXT with the columns Node ID, X, Y, Z, UX, UY, UZ (comma,
semicolon, tab or whitespace separated; an optional header; optional `#` comment lines
carrying metadata such as units, direction, source and coordinate system). Before
morphing, ReShape validates (`rsbench/deform/validate.py` prototype):

| Check | Failure example |
|---|---|
| IDs unique and complete, values finite, column count | duplicate node IDs, NaN |
| units | node bounding box about 1000 or 25.4 times the CAD box (m or inch against mm) |
| coordinate system | nodes offset or rotated from the reference CAD surfaces |
| geometric correspondence | CAD faces without nodes; nodes far from any face |
| displacement sanity | displacements large relative to the model; jumps between neighbours |

Nothing is fixed silently: each check returns pass, warn or fail with numbers, and the
user decides.

## 4. Splits and leakage rules

- Every case gets a split from a hash of its identifier (`manifest.split_of`): dev 60 %,
  val 20 %, test 20 %, independent of list order and reproducible.
- Methods and hyper-parameters are developed on **dev**, selected on **val**, and reported
  once on **test**. Test results are never used to change a method; any re-run on test
  after a change is reported as such.
- Synthetic parts are split per part (all tessellation and deformation variants of one
  part share its split), so variants of a test part never appear in development.
- Subsets of public datasets are selected by hashing, stratified where useful, never by
  looking at results ([18](18_dataset_audit.md)).

## 5. Metrics

Implemented in `rsbench/metrics/` (definitions follow [12 §3](12_benchmark_and_validation_strategy.md)):

| Group | Metrics |
|---|---|
| geometry | RMS, mean, maximum and percentile distances, bidirectional Hausdorff, Chamfer (unsquared L2, mean of both directions), each with sample counts and measurement resolution |
| deformation | normal and tangential physical deformation, reconstruction error, lost deformation $\ell$ and preservation $P$ ([02 §9.5](02_mathematical_foundations.md)), material-point correspondence error |
| solid properties | volume, area and centroid errors; CAx-IF validation criteria |
| B-Rep | validity, topology counts, Euler characteristic and genus, watertightness (free edges, closed shells) |
| continuity | G0 gap, G1 normal-angle jump, G2 curvature jump across shared edges |
| recognition | segmentation accuracy with optimal matching, over/under-segmentation, IoU, boundary precision/recall, surface-type confusion |
| features | precision, recall, F1, parameter errors |
| performance | runtime; peak memory (Python allocations and process working set) |

## 6. Acceptance criteria

Phase 2 fixes how acceptance is judged, not yet what a good method must reach for criteria
that have no baseline (setting those numbers before a baseline exists would be arbitrary).

| Criterion | Rule | Status |
|---|---|---|
| geometric accuracy | maximum deviation (and bidirectional Hausdorff) ≤ the stated tier target, judged against the floor | fixed |
| As-Is deformation | maximum lost deformation ≤ the target; material-point error ≤ the target (Mode 3) | fixed |
| validity | `BRepCheck` valid, closed shells, no free edges, for every delivered solid | fixed (hard requirement) |
| solid properties | volume and area within 1 %, centroid within 1 mm or 0.1 % of the diagonal (CAx-IF practice) | fixed (minimum); tighter for higher tiers when resolvable |
| continuity | G0 gap ≤ target; G1 jump on edges that are tangent in the ground truth ≤ an angle derived from the target and the local radius | fixed rule; value per case |
| segmentation, recognition, features | reported; pass thresholds set after Phase 2 baselines exist | provisional |
| performance | reported; budgets set in Phase 3 | provisional |

A benchmark case passes a tier only if every fixed criterion passes.

## 7. Reproducibility

- Environment: `environment.yml` and the explicit lock `conda-win-64.lock`; every result
  file records Python, pythonocc-core, NumPy, SciPy, trimesh and rtree versions
  (`manifest.environment_record`).
- Determinism: fixed seeds; parameter sampling and subsets by hashing; scripts idempotent;
  no network access during runs.
- Provenance: manifests list every input file with its SHA-256; dataset archives are
  verified against published checksums ([12 §2.3](12_benchmark_and_validation_strategy.md)).
- Data: generated data under `data/benchmarks/` (Git-ignored); only code, tests and small
  manifests are committed.

## 8. Reporting

Each run writes one JSON record per case (`rsbench/metrics/report.py`, schema
`benchmark_record.schema.json`): case id, mode, intent, dataset, split, tolerance target,
floor, metric values, verdicts per tier, runtime, memory, environment and input checksums;
plus a Markdown summary table per run. Results go to `data/benchmarks/results/<run>/`;
summary JSON files of the Phase 2 experiments are committed under `benchmarks/manifests/`.

## Phase 3 addition: exact evaluation (2026-12-15)

The Phase 3 exact-evaluation probe replaces the evaluation tessellation for the precision
tiers ([../architecture/09_validation_and_measurement.md](../architecture/09_validation_and_measurement.md) §7).
- *Method:* exact projections on exact $(u,v)$ samples in both directions.
- *Measurement term of the floor:* $\operatorname{hypot}(8\varepsilon_{64}\max|x|,\ t_{\text{shape}})$,
  with no tessellation term.
- *Reporting:* each maximum is a [LB, UB] bracket with its basis (exact, bounded, estimated).
- *Verdicts:* gain `inconclusive` when the bracket straddles the target.

The benchmark record schema will carry these fields when the evaluator is promoted
([../architecture/12_prototype_reuse.md](../architecture/12_prototype_reuse.md)).

# 21 — Phase 2 completion report: dataset and benchmark preparation

Date: 2026-12-15. Phase 2 prepared the data, the benchmark framework and the ground truth for
all three reconstruction modes and both intents, and ran the planned experiments where
feasible with isolated research prototypes. No production reconstruction code was written.
Details: [18](18_dataset_audit.md) (datasets), [19](19_benchmark_specification.md)
(specification), [20](20_phase2_experiments.md) (experiments).

## 1. Deliverables

| Deliverable | Where | Status |
|---|---|---|
| `rtree` 1.4.1 (+ `libspatialindex` 2.1.0) in the Conda environment; `environment.yml`, lock, README updated | repo root | done; the solve added only these two packages |
| benchmark framework core: tolerance targets and floors, ground-truth types, exact kernel helpers, manifests and splits | `benchmarks/rsbench/` | done |
| synthetic CAD generator: 12 families (primitives incl. 1–5° cones and lemon tori, holes, slots, pockets, fillet chains and vertex blends, chamfers, shafts, flanges, disks, cover plates, untrimmed/trimmed B-spline solids, NACA blades, brackets), exact face/edge/feature ground truth, tessellation variants incl. far-from-origin | `rsbench/synth/` | done (36 default parts; 96+ generated for experiments) |
| mathematical deformation fields (rigid, uniform expansion, axial elongation, bending, torsion, non-uniform radial, ovalisation, local, combined) with exact affine transforms; Mode 2 and Mode 3 input generation; nodal file I/O (Node ID, X, Y, Z, UX, UY, UZ) and validation | `rsbench/deform/` | done |
| validation metrics (distances, Hausdorff, displacement preservation and correspondence, volume/area, B-Rep validity, topology, watertightness, G0/G1/G2, segmentation, features, runtime, memory) and JSON/Markdown reporting with schema | `rsbench/metrics/` | done |
| dataset audit and deterministic subsets (ABC 300, Fusion 360 150 + 150, SimJEB 40, Thingi10K 150, Fit4CAD 225; 7.57 GB extracted; SHA-256 per file) | `rsbench/datasets/`, [18](18_dataset_audit.md) | done |
| benchmark specification (tolerances, ground truth, input contract, splits, acceptance, reproducibility, reporting) | [19](19_benchmark_specification.md) | done |
| experiments E1–E6, E8–E10 | `research/prototypes/`, [20](20_phase2_experiments.md) | done; E7 not run (needs Phase 3 pipeline) |
| tests | `tests/benchmarks/` (8 files) | 159 tests pass (24 Phase 0 + 135 new) |

Generated data: 9.2 GB under the Git-ignored `data/benchmarks/` (subsets 8.4 GB, experiments
0.5 GB, synthetic 0.24 GB). Only code, tests, documents and small JSON manifests are committed.

## 2. Tolerances, modes and ground truth

- Tolerances are configurable (absolute, relative, or both); the five tiers (0.001, 0.005, 0.010,
  0.050, 0.100 mm) are benchmark targets. Each verdict is pass, fail or **not resolvable**
  against a floor from coordinate precision, conditioning, input uncertainty, measurement
  resolution and (where relevant) tessellation ([19 §1](19_benchmark_specification.md)).
- Modes 1–3 and the intents Design Intent and As-Is have independent ground truth
  ([19 §2](19_benchmark_specification.md)): exact parts, exact analytic samples
  $\varphi(S_0(u,v))$, exact deformed CAD for affine fields, real FE fields from SimJEB.
- ReShape performs no FEM, thermal, structural or inverse analysis. Mode 3 accepts externally
  computed nodal displacements and validates units, coordinate system, correspondence and
  consistency before use; the same algorithm serves hot-to-cold and cold-to-hot; nothing is
  reversed automatically.

## 3. Experimental evidence (summary of [20](20_phase2_experiments.md))

| Topic | Validated finding | Provisional / open |
|---|---|---|
| data (E1) | vertices lie on the B-Rep in ABC, SimJEB, Fusion 360; SimJEB row order verified (381 models); ABC `stl2` has no triangle labels | NX/CATIA exporters untested |
| edges (E2) | single 25° threshold = tessellation-aware classifier on sharp edges (F1 0.997/0.996); plane–plane kinks from 1° | tangent θ/2 signature **failed** (F1 0.09); kinks next to arcs only above about 30° |
| segmentation (E3) | facet-consistency check essential; edge classification costs about 8 accuracy points | type accuracy 0.73 even with oracle partition; free-form faces fragment |
| fitting (E4) | 1e-14 mm after centring and scaling; faithful form 30–100× cheaper; kernel cylinder vertices fit a sphere exactly; torus only if $s>16\tau/L^2$ | noise beyond float32 untested |
| fillets (E5) | exact from 2 facets; 1 facet only via tangent contact | Gaussian noise model; segment detection not tested |
| constraints (E6) | statistical acceptance has lower false acceptance (0.020 vs 0.094) | small test split |
| Mode 3 (E8) | smoothing required; joint edge coupling: gaps 7.6e-5 mm; Hausdorff median 5.1e-3 mm; SimJEB held-out error 0.1–0.3 % of displacement | valid solids after morphing only 8 of 24; floor 3.5e-3 mm limits tier judgement |
| Mode 2 (E8) | registration loses tangential displacement | untuned baseline, 3 parts |
| hot/cold (E10) | same algorithm both directions; round trip within two morph errors; chaining accumulates error (up to 23×) | 3 parts; no real inverse-analysis data |
| proximity (E9) | rtree and cKDTree exact; kd-tree faster on regular meshes, slower on needle meshes | single loaded-machine run |

## 4. Failures and limitations

1. **Tangent-edge detection by a local rule failed** (E2). Phase 1's θ/2 signature is not
   usable; tangent boundaries must come from fitting.
2. **B-Rep assembly after morphing** produced valid solids in only 8 of 24 cases (E8); E7 (B-Rep
   assembly in Mode 1) could not be run without a reconstruction pipeline.
3. **Measurement floor** of the current evaluation (3.5e-3 mm, from a 0.02 mm evaluation
   tessellation) makes the Ultra and High Precision tiers "not resolvable" in E8; exact
   projection-based evaluation is needed.
4. **ABC labels:** the downloaded `feat` labels index a mesh that is not in the downloaded archives
   (inferred to be the ABC `obj` mesh); no triangle labels for `stl2`. Labels must be derived from
   the STEP or the `obj` archive obtained.
5. **Coverage:** the hash split put few parts of some families in the test set; the catalogue
   had no sharp edges below 15° and no fillets narrower than 3–4 facets from the kernel, so
   dedicated parts and exact sampling were added; noise models are Gaussian; one machine,
   loaded, so runtimes are indicative only.
6. **Process:** two experiment agents were interrupted by a usage limit and resumed; one E10 run
   used a wrong naive-reversal definition and was discarded (kept as `e10_superseded_*` raw
   data, not in the manifests); the E3 sweep was reduced from 14 to 2 tessellation settings
   for runtime. 6 of 40 SimJEB STEP files are invalid for OpenCascade and one FEM deck is empty.

## 5. Unresolved questions

From [14 §11](14_open_research_questions.md): still open or only partly answered — Q1
(tangent edges), Q4, Q5 (no comparison with published methods on CAD tessellations), Q6, Q9,
Q12 (provisional), Q17, Q19, Q20–Q22 (E7), Q27/Q40 (keeping analytic types in Mode 3 needs edge
re-intersection), Q28 (Mode 1 As-Is accuracy needs the pipeline), Q29, Q31, Q38 (no real inverse
data). Answered under the tested conditions: Q2, Q3, Q7, Q8, Q10, Q15, Q30, Q35, Q39. Q25, Q32
(accuracy requirements per use case) and the field semantics of real hot-to-cold workflows
remain user and vendor inputs.

## 6. Recommendations for Phase 3

*Phase 3 note (2026-12-15).* The following recommendations have since been settled:
- recommendation 2 (convert analytic faces by default) is superseded by analytic
  preservation (ADR-008);
- the data and requirement questions of item 5 were settled by the user's decisions
  ([../architecture/01_context_and_principles.md](../architecture/01_context_and_principles.md) §1):
  no further downloads, synthetic ground truth where labels are missing, five configurable
  targets, hot/cold semantics as recorded labels.

1. **Mode 1 pipeline order:** dihedral partition with a threshold from the tessellation's
   angular resolution plus run rules for shallow kinks; then fitting-driven region splitting
   (Benkő–Várady filters, tolerance acceptance with the facet-consistency rule) to find tangent
   boundaries; centring and scaling before every fit; torus acceptance by $s>16\tau/L^2$;
   tangent-contact fillet estimator for 1-facet fillets.
2. **Mode 3:** joint edge coupling with control-net smoothing; convert analytic faces by default
   (superseded in Phase 3 by analytic preservation, ADR-008);
   build the edge/trim reconstruction needed for valid solids (the main open risk); morph from
   the original CAD with accumulated fields; record field semantics and direction.
3. **Mode 2:** treat as registration plus Mode 3; report the unobservable tangential component;
   prefer Mode 3 whenever nodal data exist.
4. **Evaluation:** replace the sampled evaluation floor by exact projection-based distances to
   make the precision tiers resolvable; then set the provisional acceptance thresholds
   (segmentation, features, performance) from Phase 3 baselines on dev/val, keeping test held
   out.
5. **Data decisions for the user:** whether to download the ABC `obj` archive for chunk 0000
   (triangle labels); whether CC3D access is wanted; accuracy requirements per use case (Q32);
   the field semantics delivered by the user's hot-to-cold workflows (Q38).
6. **Proximity backend:** keep trimesh + rtree for needle-heavy tessellations; a kd-tree
   candidate search is faster for regular meshes.

## 7. Reproducibility

Environment: `environment.yml` + `conda-win-64.lock` (with `rtree`). Every manifest records the
environment and input checksums. Regenerate: `benchmarks/scripts/generate_synthetic.py`,
`benchmarks/scripts/build_subsets.py`, `benchmarks/scripts/audit_datasets.py`, and the run scripts in
each `research/prototypes/*/` folder (see their READMEs). Splits are hash-based and stable.

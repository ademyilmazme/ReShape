# 00 — Research index

Phase 1 of ReShape: literature review and algorithm selection for reconstructing
editable CAD models (B-Rep, features) from triangle meshes, for nominal geometry
(Design Intent) and deformed geometry (As-Is). Status: Phase 1 complete 2026-12-15;
**Phase 1B** (supplementary review, scientific audit, three modes, datasets) complete
2026-12-15, summarised in [17](17_supplementary_review_and_scientific_audit.md).
**Phase 2** (dataset and benchmark preparation, experiments E1–E10, E7 not run) is summarised in
[21](21_phase2_completion_report.md); the benchmark framework is in `benchmarks/rsbench/` and the
experiment prototypes in `research/prototypes/`.
**Phase 3** (software architecture and implementation plan) is documented in
[../architecture/](../architecture/00_index.md), starting with its report
[17](../architecture/17_phase3_report.md).
No production reconstruction code has been implemented so far; the scripts in
[support/](support/) are verification experiments only.

## 1. Document map

| Doc | Content | Main question answered |
|---|---|---|
| [01_literature_review](01_literature_review.md) | method, coverage matrix, per-paper summaries, cross-cutting findings, the wider literature | what is known |
| [02_mathematical_foundations](02_mathematical_foundations.md) | distances, faithful fitting, axis estimation, constrained fitting, RANSAC, B-splines, ReShape's mesh error model | which formulas, and are they right |
| [03_mesh_preprocessing](03_mesh_preprocessing.md) | input classes, welding, validity, normals, curvature, sharp edges | what to do before segmentation |
| [04_segmentation_and_recognition](04_segmentation_and_recognition.md) | segmentation families, type recognition, model selection | how to find the faces |
| [05_surface_fitting](05_surface_fitting.md) | analytic fitting, robust estimation, swept surfaces, constraints | how to fit each face |
| [06_freeform_reconstruction](06_freeform_reconstruction.md) | B-spline fitting, parametrisation, knots, continuity, OpenCascade tools | what to do when no analytic type fits |
| [07_brep_reconstruction](07_brep_reconstruction.md) | topology sources, edge geometry, vertices, tolerances, validity | how to build a valid solid |
| [08_parametric_feature_reconstruction](08_parametric_feature_reconstruction.md) | blends, primary features, symmetry, history quality, NX/CATIA delivery | how to recover an editable feature tree |
| [09_deformed_geometry_reconstruction](09_deformed_geometry_reconstruction.md) | scenarios S1–S3, method families, analytic-or-freeform rule | how to reconstruct deformed parts |
| [10_algorithm_comparison](10_algorithm_comparison.md) | classical vs modern; one comparison matrix per stage | which algorithm, and why |
| [11_proposed_reconstruction_methodology](11_proposed_reconstruction_methodology.md) | three modes (§0), shared infrastructure, hot/cold workflows, end-to-end pipeline, two intents, error propagation, checkpoints | how the pieces fit |
| [12_benchmark_and_validation_strategy](12_benchmark_and_validation_strategy.md) | data sources, metrics, thresholds, protocol (planned, not executed) | how success will be measured |
| [13_technology_compatibility](13_technology_compatibility.md) | probes of the installed stack; capability map; dependency candidates | can the stack do it |
| [14_open_research_questions](14_open_research_questions.md) | 40 open questions, contradictions, and the Phase 2 readiness classification | what is not known |
| [15_additional_papers_required](15_additional_papers_required.md) | acquisition requests; status after Phase 1B (11 of 12 Critical obtained) | what to read next |
| [16_bibliography](16_bibliography.md) | every cited key with its verified record | where each claim comes from |
| [17_supplementary_review_and_scientific_audit](17_supplementary_review_and_scientific_audit.md) | Phase 1B: new evidence, errors and corrections, changed recommendations, modes, hot/cold, SimJEB, `rtree`, Phase 2 readiness | what changed after Phase 1, and why |
| [18_dataset_audit](18_dataset_audit.md) | Phase 2, E1: formats, units, correspondence, licences, ground truth and subsets of ABC, Fusion 360, SimJEB, Fit4CAD, Thingi10K | what the data really contain |
| [19_benchmark_specification](19_benchmark_specification.md) | Phase 2: tolerance targets and floors, ground truth per mode and intent, Mode 3 input contract, splits, metrics, acceptance, reproducibility, reporting | how ReShape is benchmarked |
| [20_phase2_experiments](20_phase2_experiments.md) | Phase 2: results of experiments E1–E10 and their consequences | what the experiments showed |
| [21_phase2_completion_report](21_phase2_completion_report.md) | Phase 2 completion report: deliverables, evidence, failures, limitations, Phase 3 recommendations | where Phase 2 stands |
| [papers/](papers/) | P01–P14: reviews of the 14 local papers; P15–P25: reviews of the 11 supplementary papers (Phase 1B) | |
| [literature_notes/](literature_notes/) | L1–L8: topic notes on about 460 additional publications | |
| [support/](support/) | verification scripts and their reports | |

## 2. Reading order

- **Decision makers:** architecture [17](../architecture/17_phase3_report.md) → 21 → 20 → 17 → 11 → 10 → 14 → 15.
- **Implementers of a stage:** 11 (that stage) → the stage document (03–09) → 02 (its
  formulas) → 13 (its OpenCascade calls) → the cited reviews and notes.
- **Reviewers of the evidence:** 01 → papers/ → literature_notes/ → 16.

## 3. Conventions

- **Citation keys** `AuthorYear` refer to [16_bibliography](16_bibliography.md). Local
  papers also appear as P01–P14, the topic notes as L1–L8.
- **Evidence tags** in the stage documents: `[lit: …]` a published source; `[probe]` a
  behaviour verified on the installed stack by
  [probe_stack_capabilities.py](support/probe_stack_capabilities.py); "ReShape
  experiment" or "ReShape derivation" results produced in this phase by the scripts in
  [support/](support/); "reviewer derivation" a derivation not printed in the cited
  paper, checked numerically.
- **Access levels** of a source: FULL, PARTIAL, ABSTRACT, METADATA. Claims resting on
  ABSTRACT or METADATA sources are marked where they are used.
- **★** in [14](14_open_research_questions.md) marks a question that affects a
  provisional algorithm selection.
- **Modes** (Phase 1B, [11 §0](11_proposed_reconstruction_methodology.md)): Mode 1 Mesh
  Reconstruction (STL only), Mode 2 Reference-Assisted Reconstruction (original CAD +
  deformed STL), Mode 3 CAD Morphing (original CAD + FE nodes and displacements). The Phase 1
  scenario labels map as S1 = Mode 1 with deformed input, S2 = Mode 2, S3 = Mode 3.
- **Intents**: Design Intent (idealise) and As-Is (preserve). Phase 1 called them "modes"; the
  paper reviews P01–P14 and the literature notes keep that older wording.
- **Hot-to-cold / cold-to-hot**: see [11 §0.2](11_proposed_reconstruction_methodology.md);
  geometric morphing is distinguished from inverse thermo-mechanical analysis.

## 4. Research coverage matrix

Coverage: **good** = the recommended method rests on sources read in full and verified
formulas or probes; **partial** = a recommended method depends on a Critical acquisition
or an untested assumption; **thin** = the literature itself is sparse.

| Stage | Local papers | Notes | Document | Probes / experiments | Coverage | Main gap |
|---|---|---|---|---|---|---|
| Mesh preprocessing, normals, curvature | P01, P04, P06, P15 | L1 | 03 | tessellation dihedral study, fit sampling study | good (preprocessing); partial (edge classification) | edge classifier unvalidated; Di Angelo does not test CAD tessellations (Q1, E2); Jiao & Bayyana requested |
| Segmentation | P01, P03, P05, P06, P11, P21, P22, P23 | L1, L2 | 04 | — | partial | no CAD-tessellation benchmark (Q5, E3) |
| Type recognition, model selection | P03, P05, P07, P20, P21 | L2 | 04 | — | good | systematic residuals (Q6) |
| Analytic fitting | P07, P09, P03, P20 | L2 | 02, 05 | formula checks (confirmed by P20) | good | torus near $s\to0$ (Q10) |
| Constraints | P08, P09, P16, P17, P22 | L2, L5 | 05 | — | partial | no published acceptance test (Q12, E6) |
| Freeform surfaces | P10, P11 | L3 | 06 | OpenCascade fitting probes | good | smoothing weight (Q15) |
| B-Rep topology | P01, P03, P11, P18, P19, P22 | L4 | 07 | intersection, sewing, cell probes | partial | tangent edges (Q19), valence ≥ 4 (Q20) |
| Parametric features | P02, P14, P19 | L5 | 08 | defeaturing probe | partial | editability metric (Q24); narrow fillets (Q8, E5) |
| Deformed geometry (Modes 2, 3; Mode 1 As-Is) | P24, P25 | L6 | 09, 11 §0 | deformation preservation study, hot-to-cold study | partial (Mode 3 core confirmed); thin (Modes 1–2) | edge coupling, Mode 2 accuracy, hot-to-cold semantics (Q27–Q31, Q38–Q40; E8, E10) |
| Machine learning | P11, P12, P13, P14 | L7 | 10 | — | good | no tests on CAD tessellations or FE meshes |
| Benchmarks and metrics | P13, P14 | L7 | 12 | SimJEB sample inspection | good | ABC contents (Q35); C12 still missing |
| Industry, open source, licences | — | L8 | 13 | — | good | vendor feature-tree import (Q25) |
| Technology stack | — | L8 | 13 | 177 names, 18 behaviour probes | good | OpenCascade 8.0.2 fixes (Q22) |

Per-paper coverage (pages read, status) is in [01 §2](01_literature_review.md); counts of
the additional literature by access level are in [01 §6.1](01_literature_review.md).

## 5. Verification scripts

Run in the activated `.venv` environment, from the repository root:

```powershell
python docs\research\support\probe_stack_capabilities.py
python docs\research\support\check_fitting_formulas.py
python docs\research\support\tessellation_dihedral_study.py
python docs\research\support\fit_sampling_study.py
python docs\research\support\deformation_preservation_study.py
python docs\research\support\hot_to_cold_inversion_study.py
```

Each prints its results to standard output; the `*_report.md` files next to the
scripts hold the outputs committed with this phase, produced with the Phase 0 environment (pythonocc-core 8.0.1.2, OpenCascade
8.0.1, NumPy 2.5.5, SciPy 1.18.1, trimesh 5.2.5).

## 6. Maintenance

- A new paper gets a review in `papers/` with the next P number and the same template,
  an entry in [01 §2](01_literature_review.md) and [16](16_bibliography.md), and is
  removed from [15](15_additional_papers_required.md).
- An answered question moves from [14](14_open_research_questions.md) into the stage
  document, with its evidence.
- Research PDFs, datasets and other `references/` content are never committed.

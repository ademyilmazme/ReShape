# 00 — Architecture index (Phase 3)

Phase 3 designs ReShape's production architecture from the evidence of Phases 1, 1B and 2
([research index](../research/00_research_index.md)). It is documentation plus three isolated
feasibility probes; no production code exists yet. Status: **complete, awaiting review**
(2026-12-15). The phase report is [17](17_phase3_report.md). Phase 4 (production foundation
and the Mode 3 vertical slice) is recorded in [18](18_phase4_implementation_log.md) and
reported in [19](19_phase4_report.md).

## 1. Documents and deliverables

| Doc | Content | Phase 3 deliverable |
|---|---|---|
| [01 Context and principles](01_context_and_principles.md) | established decisions, modes and intents, recovery levels R1–R4, quality attributes, principles | — |
| [02 Package structure](02_package_structure.md) | directory layout, components, ownership, dependency rules | 1, 2 |
| [03 Data models and contracts](03_data_models_and_contracts.md) | core types, IR, feature graph, kernel handles, stage contract, public API | 3 |
| [04 Pipelines](04_pipelines.md) | end-to-end pipelines of Modes 1–3; tangent-boundary recovery; Mode 2 observability | 4 |
| [05 Geometry ownership](05_geometry_ownership.md) | ownership, lifetime, threading, determinism with OpenCascade | 5 |
| [06 B-Rep strategy](06_brep_reconstruction_strategy.md) | strict success predicate, topology-preserving update, analytic preservation, Mode 1 construction, healing policy, probe evidence | requirement 5.1, 5.2 |
| [07 Tolerances](07_tolerance_strategy.md) | quantities, floor, error budget, propagation, kernel tolerances | 6 |
| [08 Errors and diagnostics](08_errors_and_diagnostics.md) | failure classes, exceptions, recovery ladders, logging, crash isolation | 7 |
| [09 Validation and measurement](09_validation_and_measurement.md) | self-validation vs benchmark, exact vs sampled, metrics, benchmark integration, evaluation protocol per tier | 8, requirement 5.6 |
| [10 Execution, performance, memory](10_execution_performance_memory.md) | worker processes, cancellation, progress, parallelism, measured budgets | 9 |
| [11 Decisions (ADRs)](11_architecture_decisions.md) | 25 decision records with alternatives and trade-offs | 10 |
| [12 Prototype reuse](12_prototype_reuse.md) | what to promote, re-implement, keep in benchmarks, retire | 11 |
| [13 Risk register](13_risk_register.md) | 22 risks with evidence, mitigation and status | 12 |
| [14 Roadmap](14_implementation_roadmap.md) | Phases 4–9 with measurable acceptance criteria | 13 |
| [15 Mode 3 vertical slice](15_mode3_vertical_slice.md) | increments VS0–VS5 for the first production code | 14 |
| [16 Open questions](16_open_questions.md) | research questions after Phase 3; architectural questions A1–A12 | 15 |
| [17 Phase 3 report](17_phase3_report.md) | decisions, justification, alternatives, risks, limitations, order, criteria, commits | completion report |
| [18 Phase 4 implementation log](18_phase4_implementation_log.md) | per-increment record of VS0–VS5: deviations with reasons, decisions, findings, benchmarks | Phase 4 |
| [19 Phase 4 report](19_phase4_report.md) | Mode 3 slice: functionality, results per split, accuracy, runtime, failures, risks, acceptance, commits | Phase 4 completion report |
| [20 Phase 5 log](20_phase5_log.md) | per-increment record of P5.0–P5.2: S4 relative to the reference, update robustness on real parts | Phase 5 |
| [21 Phase 5 report](21_phase5_report.md) | real FE fields (SimJEB): final runs, acceptance, limitations | Phase 5 completion report |
| [22 Phases 6–11](22_phases_6_to_11.md) | Mode 2, Mode 1 As-Is and Design Intent, GUI, CAD adapters, release: built, validated, limits | Phases 6–11 |
| [23](23_v1_1_plan.md), [24](24_v1_1_report.md) | plan after 1.0; what 1.1 changed and measured | 1.1 |
| [25](25_s4_faces_and_gui.md), [26](26_industrial_nasa.md) | within-face S4, GUI rework; NASA EEE parts as targets | 1.2, 1.3 |
| [27](27_redesign_feasibility.md), [28](28_redesign_round2.md) | reconstruction redesign: feasibility and second round, the 0.10 mm default, determinism | 1.4 |
| [29](29_mode3_gaun_s4_r3.md) | Mode 3 on Gaun et al. (2014), acceptance policy | 1.4 |
| [31](31_cad_repair_workspace.md), [34](34_retopology_workspace.md) | CAD repair workspace; Retopology workspace | 1.4 |
| [32](32_analysis_situs_review.md), [33](33_analysis_situs_audit.md) | Analysis Situs and Mobius: review and source audit | 1.4 |
| [35 Release benchmark](35_release_benchmark.md) | all modes at 0.10 mm, roadmap | 1.4 |
| [36 Global segmentation](36_global_segmentation.md) | Mode 1: boundary evidence, exact faces, selected networks, assembly feedback | after 1.4 |
| [37 Certified S4](37_certified_s4.md) | self-intersection: derivations, one engine, what is proven and what is estimated; comparison with report 35 | after 1.4 |
| [38 Accuracy certification](38_accuracy_certification.md) | Mode 1: distance to the mesh, chord error of the mesh, estimated and certified accuracy; Fusion 116576 | after 1.4 |
| [39 Surface network](39_surface_network.md) | shared vertices and edges first, then faces that follow them; proof along whole edges; realization with readback; benchmark against reports 35, 37 and 38 | after 1.4 |
| [40 Siemens NX](40_nx_export.md) | why exports failed, hand-over to other CAD systems, feature history from the solid, native features built, measured and tried out in NX 2506 | after 1.4 |
| [41 Surface consolidation](41_surface_consolidation.md) | research: which faces are needless and which are needed, sets of possible surfaces, proofs, rule for joins, joint replacement, consolidated reference before the morph, exact faces at the noise of a mesh, algorithm and order of work; defects found | after 1.4 |
| [42 Large exact meshes](42_large_exact_meshes.md) | Mode 1 on a cooled turbine blade of 1.9 million triangles: why it gave no solid, in two runs; budget by mesh size, walls by sections, accuracy of a fine mesh, assembly of exact fine meshes (seams, shared edges, trimming curves), early stop; state of the blade and what is open | after 1.4 |
| [43 Feature-history morphing](43_feature_history_morphing.md) | research: how the feature history of the original CAD part can be kept while the part takes the cold shape of Mode 3; what NX, CATIA and SolidWorks give access to, three levels of editing, what counts as preserved, a staged plan |
| [44 The blade in NX](44_blade_in_nx.md) | what NX found wrong in a solid that OpenCascade accepts, traced to needless faces; whole faces on exact fine meshes, closer surfaces, the export's own faults; one complete run of the blade, clean in NX 2506 | after 1.4 |
| [45 The original's feature history](45_native_history_editing.md) | the NX part that the hot reference came from is edited to the cold shape of Mode 3: numbers, definitions, single faces; what is checked, sixteen cases in NX 2506, what was preserved, what is refused, cost, limits | after 1.4 |

Feasibility probes (isolated research code, `research/prototypes/`):

| Probe | Question | Report |
|---|---|---|
| `brep_update` | Does a topology-preserving geometry update give valid solids after morphing? | [README](../../research/prototypes/brep_update/README.md), [06 §8](06_brep_reconstruction_strategy.md) |
| `exact_eval` | Can accuracy be measured reliably down to 0.001 mm? | [README](../../research/prototypes/exact_eval/README.md), [09 §7](09_validation_and_measurement.md) |
| `runtime_probe` | How do progress, cancellation, threads, processes and memory behave with OpenCascade? | [README](../../research/prototypes/runtime_probe/README.md), [10 §1](10_execution_performance_memory.md) |

## 2. Reading order

- **Decision makers:** 17 → 01 → 06 → 13 → 14 → 15.
- **Implementers:** 01 → 02 → 03 → 05 → the pipeline section of their mode in 04 → 07 → 08 →
  09 → 12.
- **Reviewers of the evidence:** 06 §8, 09 §7, 10 §1, then the probe READMEs.

## 3. Conventions

- Research documents are cited as `[NN](../research/NN_...md)`; architecture documents by
  number.
- ADRs are cited as ADR-NNN, risks as R-NN, architectural questions as A1–A12, acceptance
  criteria as phase.number (e.g. 4.5).
- *Validated* means measured in Phases 2–3 under the stated conditions; *provisional* means a
  design value to be calibrated on dev/val data before the held-out test evaluation.

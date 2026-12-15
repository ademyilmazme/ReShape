# 16 — Open questions and unresolved technical decisions

Deliverable 15. Two parts:

- the research questions of [14](../research/14_open_research_questions.md) as they stand after
  Phase 3, with the architectural place where each will be answered;
- new questions that the architecture raises.

The established decisions ([01 §1](01_context_and_principles.md)) are **not** open questions.
Accuracy targets, dataset scope, the hot/cold algorithm and the Mode 3 input format are fixed.

## 1. Research questions after Phase 3

| Q | Status after Phase 3 | Where it is answered | When |
|---|---|---|---|
| Q1 tangent edges | design changed: local detection retired; tangent boundaries by competing fits ([04 §2.2](04_pipelines.md)) | `recon.tangent`, criterion 6.4 | Phase 6 |
| Q4 welding bounds | rule set in [07 §4](07_tolerance_strategy.md) (exact first, then $\tau_v$, never collapsing edges shorter than $10\tau_v$) | `mesh.preprocess` | Phase 6 |
| Q5 segmentation vs published methods | open; no CAD-tessellation benchmark of published methods exists | benchmark comparison against the E3 baseline | Phase 6 |
| Q6 model selection with systematic residuals | partly; triangle-level evidence made mandatory | `fitting`, `recon.recognise` | Phase 6 |
| Q9 eigenvalue-gap thresholds | open; the architecture avoids them where fits decide | `recon.recognise` | Phase 6 |
| Q12 constraint acceptance | provisional statistical test (E6) | `fitting.constraints`, criterion 7.1 | Phase 7 |
| Q13 global constraint selection | deferred research | — | after Phase 7 |
| Q14 Benkő 2002 formulas | must be re-derived before constrained fitting is implemented | `fitting.constraints` | Phase 7 (blocking) |
| Q17 exact G1 vs G1 within tolerance | partly (E8: about 10 % error cost) | `morph.solve` options | Phase 5 |
| Q19 safe dihedral for intersection | partly (E2) | `recon.edgegeom` | Phase 6 |
| Q20 valence ≥ 4 vertices | open | `recon.edgegeom`, E7 | Phase 6 |
| Q21 sewing tolerance for coarse meshes | answered by policy: sewing is a fallback with $\tau_{\text{sew}}=\min(0.25\tau,\ell_{\min}/2)$, audited ([07 §5](07_tolerance_strategy.md)) | — | — |
| Q22 OCCT 8.0.1 robustness on near-tangent configurations | open; tracked as risk R-06 | environment decision when pythonocc builds against 8.0.2 | when available |
| Q23–Q26 features, editability, history import | deferred | `features`, adapters | Phases 7, 9 |
| Q27 / Q40 analytic faces in Mode 3 | design decided: keep analytic when a free refit meets $0.5\tau$ on dense samples and the edges stay consistent ([06 §4](06_brep_reconstruction_strategy.md)); the budget share is to be calibrated | `morph.plan` | Phase 4 |
| Q28 Mode 1 As-Is accuracy | open (needs the pipeline) | criterion 6.6 | Phase 6 |
| Q29 C0 field projection error | partly (E8) | hold-out error in every Mode 3 report | Phase 4–5 |
| Q31 label transfer after non-rigid registration | partly; observability diagnostics designed ([04 §3](04_pipelines.md)) | `reference` | Phase 5 |
| Q32 accuracy needs per use case | closed by PD-3: the five targets are configurable; the user picks one per job | — | — |
| Q33 contact-induced topology changes | out of scope; detected and reported as `REFERENCE.TOPOLOGY_MISMATCH` | `reference` | — |
| Q34 design intent from deformed parts | deferred research | — | — |
| Q36, Q37 CAx-IF thresholds, ISO form tolerances | acquisition still pending; validation reports least-squares and max deviations separately | `validation` | before Phase 6 reports |
| Q38 field semantics | closed by PD-5/PD-6 as a policy: semantics and direction are labels supplied by the user and recorded; no detection is attempted | `morph` | — |

Questions not listed (Q2, Q3, Q7, Q8, Q10, Q11, Q15, Q16, Q18, Q30, Q35, Q39) are answered for
the tested conditions or deferred as in [14 §11](../research/14_open_research_questions.md).

## 2. Architectural questions

| # | Question | Options | Proposed default | Decide by |
|---|---|---|---|---|
| A1 | Packaging of `reshape` | (a) pytest `pythonpath` + launcher script, no build backend; (b) add `setuptools` as a build-only dependency for an editable install | (a) until distribution is needed; (b) needs approval because it adds a dependency ([11 ADR-016](11_architecture_decisions.md)) | first external user |
| A2 | Error-budget shares (0.5τ surface, 0.25τ edges) | fixed defaults vs per-mode calibration | calibrate on dev/val in the vertical slice | Phase 4 |
| A3 | Exact-evaluation sample density per tier; rigorous upper bounds beyond affine fields | probe densities (4 to 29 nodes per direction median) with heuristic bounds; rigorous second-derivative bounds from surface curvature bounds | probe protocol ([09 §7](09_validation_and_measurement.md)); rigorous bounds researched in Phase 5 | Phase 4–5 |
| A4 | Mode 2 tangential regulariser | minimum-norm, smoothness (membrane), or user constraints | smoothness, always labelled `assumed` | Phase 5 |
| A5 | Parallel face solves inside one part | joint solve couples faces, so per-face parallelism is limited; block-parallel solve or none | none in Phase 4; revisit with measured profiles | Phase 5 |
| A6 | IR schema governance | versioned JSON schema in `reshape.ir`, adapters pinned to a major version | as proposed | Phase 7 |
| A7 | NX Open Python version compatibility | the IR loader must run in NX's embedded interpreter (version depends on the NX release) | stdlib-only `ir` with no syntax newer than the oldest supported NX Python | Phase 9 (needs the user's NX version) |
| A8 | Persistent face identity in STEP output | XDE names/attributes on faces vs a side-car JSON map | side-car JSON (always) + XDE names where the receiving CAD reads them | Phase 5 |
| A9 | Multi-body and assembly inputs | per solid, per part; assemblies flattened | per solid, with locations recorded ([05 §2](05_geometry_ownership.md)) | Phase 4 |
| A10 | Mode 1 on very large scans (> 10 M triangles) | streaming/out-of-core vs in-memory with budgets | in-memory within the measured budgets (default 2 GB covers up to 4.5 M triangles; a raised budget up to the machine's memory); inputs beyond the budget rejected with `RESOURCE` before work starts | Phase 6 |
| A11 | Are the self-interference flags on closed spline faces after morphing real or checker artefacts (risk R-22)? | periodic re-imposition; independent embedding check; id-preserving seam split | compare on dev/val in VS2; S4 stays strict until then ([06 §8](06_brep_reconstruction_strategy.md)) | Phase 4 (VS2) |
| A12 | Error-budget share for keeping analytic faces when the B-spline neighbour is less accurate (probe: thin faces rejected because the B-spline morph was 5–9e-3 mm off although the analytic refit was exact) | judge each face against the field, not against the neighbour's morph; tighten the neighbour's refinement | first option, calibrated in VS3 | Phase 4 (VS3) |

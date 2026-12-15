# 17 — Phase 3 report: software architecture

Date: 2026-12-15.

Phase 3 designed the production architecture of ReShape from the Phase 1–2 evidence. It also
resolved the three largest architectural uncertainties with isolated feasibility probes. No
production code was written. The Mode 3 vertical slice and Phase 4 wait for approval.

## 1. Deliverables

| # | Deliverable | Where |
|---|---|---|
| 1 | production package and directory structure | [02 §1](02_package_structure.md) |
| 2 | component responsibilities and dependency diagram | [02 §2–§4](02_package_structure.md) |
| 3 | core data models and interface contracts | [03](03_data_models_and_contracts.md) |
| 4 | end-to-end pipelines for Modes 1–3 | [04](04_pipelines.md) |
| 5 | geometry and topology ownership rules | [05](05_geometry_ownership.md) |
| 6 | tolerance propagation strategy | [07](07_tolerance_strategy.md) |
| 7 | error handling and failure classification | [08](08_errors_and_diagnostics.md) |
| 8 | validation and benchmark integration | [09](09_validation_and_measurement.md) |
| 9 | performance and memory management | [10](10_execution_performance_memory.md) |
| 10 | Architecture Decision Records (25) | [11](11_architecture_decisions.md) |
| 11 | prototype reuse assessment | [12](12_prototype_reuse.md) |
| 12 | technical risk register (22 risks) | [13](13_risk_register.md) |
| 13 | implementation roadmap with acceptance criteria | [14](14_implementation_roadmap.md) |
| 14 | Mode 3 vertical-slice plan | [15](15_mode3_vertical_slice.md) |
| 15 | updated open questions | [16](16_open_questions.md) |
| — | valid B-Rep strategy and analytic preservation (requirements 5.1, 5.2) | [06](06_brep_reconstruction_strategy.md) |
| — | probes: `brep_update`, `exact_eval`, `runtime_probe` (code, READMEs, 28 tests, manifests) | `research/prototypes/`, `tests/benchmarks/`, `benchmarks/manifests/p3_*.json` |
| — | research documents and README updated | research 00, 10, 11, 13, 14, 19, 20, 21; `README.md` (status, layout, roadmap) |

Established project decisions (no downloads; synthetic ground truth where labels are missing;
five targets; no FEM; one hot/cold algorithm; no automatic reversal) are recorded in
[01 §1](01_context_and_principles.md) and in the project memory, and are not reopened.

## 2. Architecture in brief

- **Layers** ([02](02_package_structure.md)):
  - `core` (tolerances, issues, run context);
  - the NumPy packages `mesh`, `geometry` and `fitting`;
  - `kernel`, the only OpenCascade importer;
  - `ir` (stdlib-only intermediate representation);
  - `validation`;
  - mode front ends: `recon`, `features`, `reference`, `morph`;
  - `pipeline`;
  - `api`/`cli`.

  The GUI and the NX/CATIA adapters live outside the core. Dependencies point one way, checked
  by a test.
- **Shared layers.** All modes share the kernel, the fitting infrastructure, the tolerance model
  and the validation framework. Mode 2 is registration followed by the Mode 3 engine.
- **Stages** are plain functions over frozen dataclasses with a run context. That context
  carries cancellation, progress, diagnostics and the tolerance context. There is no framework
  (ADR-003).
- **Success** for solid workflows is a strict predicate (S1–S7): valid, closed, oriented, free
  of self-interference, expected topology, tolerances within budget, and accurate with a
  resolvable verdict ([06 §1](06_brep_reconstruction_strategy.md)).

## 3. Key decisions and their justification

| Decision | Evidence | Alternatives rejected |
|---|---|---|
| **Topology-preserving geometry update** for Modes 2/3 (ADR-007) | probe: valid closed solids with the reference topology in **24/24** E8 test cases (E8 face rebuild + sewing: 8/24, and 0/24 by the strict definition); 21/21 val, 42/42 dev; edge tolerance ≤ 4.0e-3 mm with joint coupling; update 0.26 s median; independently re-checked | face rebuild + sewing; `BRepTools_Modification` subclass; re-reconstruction from a dense mesh |
| **Analytic preservation** by free refit acceptance (ADR-008; replaces Phase 2's "convert by default") | probe: exact path kept all types; mixed cases kept 124/137 analytic faces in valid solids; E8: refit wrong under bending, so acceptance uses dense samples | always convert; constrain to nominal parameters (Design Intent only) |
| **Exact, tessellation-free evaluation with [LB, UB] brackets** (ADR-015) | probe: known answers to 4e-19–4e-12 mm (re-checked independently); floor about $\varepsilon_{64}\max\lvert x\rvert$; old tessellated measure missed maxima by up to 49 % and passed a case that fails; all five tiers resolvable for float64 inputs near the origin | denser evaluation meshes; Lipschitz bounds (rigorous but 0.6–1.8 mm loose) |
| **Worker processes** for background work; cancellation by termination (ADR-017/018) | probe: OCC calls hold the GIL (independently confirmed: 1 heartbeat during a long BRepMesh call vs 183 per 0.2 s idle); progress indicators cannot be subclassed; termination in 0.04–0.05 s; `Queue` deadlocks, `Pipe` works | GUI threads; OCC progress callbacks |
| **Tangent boundaries by competing fits**; triangle-level evidence mandatory (ADR-011/012) | E2: θ/2 signature F1 0.09; E4: cylinder vertices fit spheres exactly; E3: facet check worth 24 points | local tangent detection; vertex-only type tests |
| **Mode 2 observability diagnostics** (ADR-013) | E8: registration loses tangential motion | presenting registration as a physical field |
| **CAD-independent IR** (stdlib JSON) and macro-parametric feature graph; adapters out of process (ADR-019) | research 08 §8: no evidence that NX/CATIA import STEP history | STEP construction history; adapters inside the core |
| **Benchmark independence**, promotion by copy (ADR-020) | Phase 2 protocol | sharing code between evaluator and predictor |

## 4. Measured budgets (runtime probe, loaded machine; [10](10_execution_performance_memory.md))

| Item | Measured |
|---|---|
| mesh arrays | 104 B per triangle persistent; 0.4 GB per million triangles with transients (NumPy loaders) |
| scaling | linear stages scale with exponent 1.0–1.1 |
| default job budget | 2 GB up to 4.5M triangles |
| worker baseline | 135 MB |
| STEP import | 0.31 s/MB, peak 7× file size |
| `BRepCheck` | peak 19 KB/face |
| welding | lexsort 4× faster than `np.unique(axis=0)` |
| shape transfer | BinTools 2.3–3× smaller than BREP text |
| exact evaluation | 0.35 ms/point (B-Rep engine), 1.9–2.6 ms/point (callable engine); 1.7–6.4× the tessellated evaluation |

## 5. Unresolved risks and limitations

1. **Self-interference flags on closed spline faces (R-22, new).** Only 15/24 test cases pass the
   strict definition, because `BOPAlgo_ArgumentAnalyzer` flags closed revolved spline faces after
   morphing; an exactly converted sphere is also flagged. Whether these are real or checker
   artefacts is **not established**. S4 stays strict. The first experiment of VS2 compares
   three remedies ([06 §8](06_brep_reconstruction_strategy.md)).
2. **Probe scope.**
   - B-Rep update: synthetic parts only; one field family (combined, 0.1 mm); $\tau$ = 0.01 mm
     chosen in the probe; seam-crossing trims and kept cone apices not exercised.
   - Exact evaluation: 12 val cases, B-spline faces only.
   - Heuristic upper bounds: tested on one synthetic bump and three dense references.
3. **Timings** were measured on a machine shared with other jobs. Throughput rates above
   1.12M triangles come from synthetic subdivided meshes.
4. **Mode 1 remains unproven end to end.** E7 (B-Rep assembly from a mesh) still needs the
   pipeline, and fit-driven tangent-boundary recovery is a design with no measurements yet
   (R-04, R-05).
5. **Error-budget shares** (0.5τ surface, 0.25τ edges) are provisional defaults. One probe
   observation already shows the interaction: thin analytic faces were rejected because their
   B-spline neighbour was 5–9e-3 mm off (A12).
6. **External dependencies:** OCCT 8.0.1 near-tangent robustness (Q22); NX/CATIA environments
   and their Python versions (A7, Q25); CAx-IF and ISO references still missing (Q36, Q37).
7. **Process notes:**
   - the B-Rep probe's strict-success rule (tolerance ≤ τ) used a τ the probe chose itself;
   - the exact-evaluation probe found and fixed a bug in its own certificate threshold before
     its final run;
   - one exact-evaluation case did not finish in 12 minutes and was replaced;
   - no probe tuned on test parts; the B-Rep probe ran the frozen method once on test.

## 6. Implementation order and acceptance criteria

The order is set by risk ([14](14_implementation_roadmap.md)):

1. **Phase 4:** foundation and the Mode 3 vertical slice, increments VS0–VS5:
   - VS0: skeleton and nodal validation;
   - VS1: affine exact path;
   - VS2: B-spline morph, including resolving R-22;
   - VS3: mixed analytic/B-spline;
   - VS4: complex topology, SimJEB and the worker runner;
   - VS5: hardening and one held-out test run.
2. **Phase 5:** Mode 3 completion and Mode 2.
3. **Phase 6:** Mode 1 As-Is (R1/R2, E7).
4. **Phase 7:** Mode 1 Design Intent (R3).
5. **Phase 8:** GUI.
6. **Phase 9:** NX and CATIA adapters.

Key acceptance criteria for Phase 4:

| Criterion | Target |
|---|---|
| affine fields | 100 % valid solids with face types identical to the reference, deviation ≤ 1e-6 mm |
| non-affine synthetic fields | ≥ 95 % strict success on dev/val (provisional) and 100 % valid closed solids with equal topology |
| analytic preservation under rigid motion and uniform expansion | 100 % |
| accuracy | resolvable verdicts down to 0.001 mm for float64 inputs near the origin |
| exchange | STEP round trip within 1e-6 mm |
| runtime | cancellation within one kernel call plus a 5 s grace period |
| determinism | decisions, ids and issues identical between runs |

Numbers marked provisional are fixed on dev/val before the single test evaluation.

## 7. Tests and checks

- **Test suite:** 187 tests in total: the 159 from Phase 2 plus 28 probe tests (8 B-Rep update,
  8 exact evaluation, 12 runtime). 186 pass with the GUI smoke test deselected (`-m "not gui"`).
  The probe agents also ran the full suite including it: 187 passed.
- **Lint:** `ruff check` and `ruff format --check` are clean (223 files), including the Python
  sketches in the architecture documents.
- **Data:** large outputs stay under the Git-ignored `data/`. The committed manifests total
  221 KB.
- **Content scan:** no absolute local paths or personal data in committed files.
- **Independent checks by the main session:**
  - one B-Rep update case re-run with separately written validity checks;
  - known-answer exact distances at the origin and 1e4 mm;
  - the GIL and progress-indicator findings.

## 8. Commits

Local commits on `Development` after `143b521` (Phase 2, pushed), not pushed:

| Commit | Content |
|---|---|
| `4b71406` | probe: topology-preserving B-Rep update after morphing |
| `a33999b` | probe: exact tessellation-free accuracy evaluation |
| `5f1e601` | probe: OpenCascade runtime, threading and memory |
| `fa025cf` | architecture documents 00–16 |
| `f94f956` | README and research documents updated for Phase 3 |
| this commit | this report |

Phase 3 is not pushed until approved, and Phase 4 does not start until approved.

## 9. Decisions requested from the user

- Approval of the architecture (ADR-001 – ADR-025) and of the implementation order.
- Approval to push the Phase 3 commits to `origin/Development`.
- Approval to start Phase 4 with the Mode 3 vertical slice.

None of the established decisions (§1) needs to be revisited.

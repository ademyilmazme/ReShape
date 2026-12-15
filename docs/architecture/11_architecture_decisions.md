# 11 — Architecture Decision Records

Deliverable 10. Each record gives the context, the decision, the alternatives with their
trade-offs, the consequences and the evidence. Status is *accepted (pending Phase 3
approval)* unless stated. A later change to a decision gets a new record that supersedes the
old one; records are not edited after approval.

## ADR-001 — Layered packages with a single OpenCascade-importing package

- **Context.** OCC objects have lifetime, threading and crash characteristics that differ from
  NumPy data. Phase 2 prototypes mixed OCC calls into numerical code (e.g. `morph.py`), which
  made them hard to test and to parallelise.
- **Decision.** Only `reshape.kernel` imports `OCC` (and the separate `reshape_gui`, for display only). The numerical packages work on NumPy data
  and frozen models; dependencies point one way ([02 §3](02_package_structure.md)), checked by
  a test.
- **Alternatives.** (a) OCC everywhere, as in the prototypes: fewer conversions, but
  untestable numerics and scattered lifetime rules. (b) An abstract "geometry kernel interface"
  with OCC as one implementation: allows other kernels in theory, but adds a large abstraction
  with a single implementation (premature).
- **Consequences.** Conversions NumPy ↔ `Geom_*` live in one module. The numerical core can be
  tested without OCC. Replacing OCC is not a goal; confining it is.
- **Evidence.** [13 §5](../research/13_technology_compatibility.md): per-point OCC calls about
  10⁴× slower than NumPy.

## ADR-002 — Numerical core in NumPy/SciPy; OCC never inside optimisation loops

- **Decision.** Fitting residuals, B-spline evaluation, design matrices and solves are
  vectorised NumPy/SciPy. OCC is used for exact construction, exact queries in validation, and
  topology.
- **Alternatives.** OCC evaluation in loops (simple, about 0.1–0.2 ms per point); Numba/C
  extensions (excluded by PD-9).
- **Evidence.** [13 §3](../research/13_technology_compatibility.md) timings; E4 and E8
  prototypes ran this way.

## ADR-003 — Plain functions and frozen dataclasses; no framework

- **Decision.** Stages are functions `(inputs, ctx) -> outputs` ([03 §10](03_data_models_and_contracts.md)).
  No plugin registry, dependency-injection container, event bus or abstract factory.
- **Alternatives.** A pipeline framework (DAG engine, plugin system): flexible, but hides
  control flow and adds dependencies; class hierarchies of "stages": more ceremony, same
  behaviour.
- **Consequences.** Mode pipelines are short explicit functions in `pipeline`. A new variant
  is a new function, reviewed like any code.

## ADR-004 — Millimetres internally; units converted once at the boundary

- **Decision.** `kernel.io` and `morph.nodal_io` convert to mm and record the factor; nothing
  else converts units. Nodal units are declared or confirmed by the user, and inferred only as
  a validation check.
- **Evidence.** E1: Fusion 360 in cm, ABC `stl2` in m; the Phase 2 validator caught a
  metre-scaled nodal file in three independent checks.

## ADR-005 — Tolerance targets are configuration; floor and `NOT_RESOLVABLE`

- **Decision.** A run takes a `ToleranceSpec` (PD-3). A floor is computed per run; verdicts
  are `PASS`, `FAIL`, `INCONCLUSIVE` or `NOT_RESOLVABLE`, from a [LB, UB] bracket with its basis. Local
  decisions use budget shares of $\tau$ ([07](07_tolerance_strategy.md)).
- **Alternatives.** A global reconstruction tolerance (rejected by the user in Phase 2);
  per-stage user tolerances (too many knobs, inconsistent results).
- **Consequences.** A result may be valid and accurate but not certifiable at the requested
  tier; it is then reported as such, never as a pass.

## ADR-006 — Strict success predicate for solid workflows

- **Decision.** `SUCCESS` requires a valid, closed, correctly oriented, non-self-intersecting
  solid with the expected topology, entity tolerances within budget, and accuracy within the
  target ([06 §1](06_brep_reconstruction_strategy.md)). Partial artefacts are written only with
  a `partial_` prefix.
- **Alternatives.** Report the best available output as success with warnings (common in
  tools; rejected by requirement 5.1).

## ADR-007 — Topology-preserving geometry update for Modes 2 and 3

- **Context.** E8 rebuilt faces independently and sewed them: 8 of 24 valid solids.
- **Decision.** Copy the reference B-Rep and replace geometry in place: one new 3D curve per
  shared edge, pcurves kept where $(u,v)$ are fixed and re-projected where a face changed
  surface, measured tolerances; no sewing in the normal path
  ([06 §3](06_brep_reconstruction_strategy.md)).
- **Alternatives.** (a) Face rebuild + sewing (E8): simple, fails on seams and analytic
  neighbours, loses identities. (b) `BRepTools_Modifier` with a custom
  `BRepTools_Modification`: the kernel's own mechanism, but it needs a subclass with virtual
  overrides. pythonocc provided no director for the OCC base class that was tested
  (`Message_ProgressIndicator`), and this route was not pursued, because direct `BRep_Builder`
  updates worked. (c) Full re-reconstruction from a dense mesh of the
  morphed faces (Mode 1 route): discards known topology.
- **Consequences.** Face, edge and vertex ids are preserved, so nominal feature trees and
  setups stay attached. Requires an explicit edge-curve step and careful seam and degenerate
  handling.
- **Evidence.** Phase 3 probe [brep_update](../../research/prototypes/brep_update/README.md)
  ([06 §8](06_brep_reconstruction_strategy.md)):
  - same 24 E8 test cases: valid closed solids with the reference topology in 24/24
    (E8: 8/24, and 0/24 by the strict definition);
  - strict success (including self-interference): 15/24; the remaining flags are risk R-22;
  - independent re-check of one case confirmed validity, topology counts and tolerances.

## ADR-008 — Preserve analytic faces when a free refit meets the target

- **Context.** Phase 2 recommended converting analytic faces to B-splines by default, because
  a free refit loses tangential (material) motion. The user requires analytic preservation
  where the target is met (requirement 5.2).
- **Decision.** The face plan has three outcomes: *affine exact* (whole shape transformed),
  *keep analytic* (free refit, accepted if its max error on dense samples of the transferred
  field is within $0.5\tau$ and its edges stay consistent), *morph B-spline* otherwise. As-Is
  never constrains to nominal parameters.
- **Alternatives.** Always convert (E8 default; loses CAD semantics of planes and cylinders);
  constrained update of nominal parameters (Design Intent only, not As-Is).
- **Consequences.** The material correspondence inside a kept analytic face is not
  represented (an analytic surface has its own parametrisation). Reports therefore separate
  *shape accuracy* (always) from *correspondence* (B-spline-morphed faces only). A job option
  `preserve_parametrisation` forces B-spline morphing for users who need correspondence.
- **Evidence.** E8: refit correct for rigid and size changes, wrong for bending/torsion
  (Hausdorff 0.28 vs 0.009 mm), so the acceptance test must use dense samples and reject such
  faces. Phase 3 probe:
  - exact path kept all types (14/14 per field);
  - mixed test cases kept 124/137 analytic faces in valid solids;
  - bending kept end planes (66/137), torsion kept surfaces of revolution (73/137).

## ADR-009 — Mode 1: shared-topology construction; sewing as audited fallback

- **Decision.** Build every edge once from the topology graph, use it in both faces with
  opposite orientation, explicit pcurves, then shell and solid. Sewing and
  `BOPAlgo_MakerVolume` are fallbacks with $\tau_{\text{sew}}$ limits and audit.
- **Alternatives.** Independent faces + sewing (gaps hide in tolerances; the E8 assembly
  failure mode); cell complex from extended faces (`MakerVolume`) as the primary route
  (robust closure, but needs face extension, which is fragile on near-tangent faces, Q23).
- **Evidence.** [07 §5](../research/07_brep_reconstruction.md); probe sewing and MakerVolume
  ([13 §3](../research/13_technology_compatibility.md)).

## ADR-010 — Healing is audited and bounded

- **Decision.** `ShapeFix` runs only with recorded before/after topology counts and
  tolerances, precision $\varepsilon_k$ and limit $\tau_{\text{heal}}=0.25\tau$. Topology changes
  or tolerance growth beyond the limit fail the run.
- **Alternatives.** Unbounded `ShapeFix_Shape` (default behaviour; can hide large gaps and
  change topology silently).

## ADR-011 — Tangent boundaries from competing fits, not local edge classification

- **Decision.** Local classification marks only sharp edges; tangent boundaries are placed
  where two accepted surface hypotheses meet, and tangent edges are constructed from a joint
  tangency fit ([04 §2.2](04_pipelines.md)).
- **Alternatives.** θ/2 signature (failed, F1 0.09); curvature-based detection (unstable on CAD
  tessellations, [03](../research/03_mesh_preprocessing.md)); learned edge detection (no
  training data with exact CAD tessellations; excluded stack).
- **Evidence.** E2.

## ADR-012 — Triangle-level evidence is mandatory for surface-type decisions

- **Decision.** A type decision uses vertex residuals *and* facet consistency (sagitta and
  normal). `TypeDecision` keeps all candidates and the separating quantity.
- **Evidence.** E4 (cylinder vertices fit a sphere exactly), E3 (accuracy 0.70 → 0.46 without
  the facet check).

## ADR-013 — Mode 2 is registration followed by the Mode 3 morph, with observability diagnostics

- **Decision.** Mode 2 estimates a displacement field from the deformed STL and morphs with the
  Mode 3 engine. Tangential displacement is treated as unobservable: reported per face from a
  slippage analysis, labelled `assumed` and excluded from displacement verdicts.
- **Alternatives.** Direct refit of every face to the STL without a reference correspondence
  (loses face identity, risks topology changes); claiming the registration as the physical
  field (wrong, E8).

## ADR-014 — Mode 3 engine: fixed-parameter least squares, joint edge coupling, smoothing, morph once

- **Decision.** Gaun's fixed $(u,v)$ control-point least squares with knot refinement, joint
  G0/G1 coupling across all shared edges (including analytic neighbours), control-net
  smoothing; always morph from the original reference; an explicit field-composition utility
  for successive fields.
- **Alternatives.** Gaun's sequential coupling (S: applies only to iso-boundaries between two
  B-spline faces); RBF or free-form deformation of the whole part (no face-wise accuracy
  control); chaining morphs (accumulates error, E10).
- **Evidence.** E8 (smoothing required; J gaps 7.6e-5 vs 0.016 mm), E10 (chaining up to 23×).

## ADR-015 — Exact, tessellation-free evaluation with stated uncertainty

- **Decision.** Validation and benchmarks measure deviations by exact kernel queries on exact
  samples of both sides (no evaluation tessellation). Sampled maxima carry a bound or a stated
  uncertainty, which enters the verdict ([09](09_validation_and_measurement.md)).
- **Alternatives.** Evaluation meshes (Phase 2: floor 3.5e-3 mm); denser meshes (cost grows
  quadratically with 1/deflection and still leaves a floor).
- **Evidence.** Phase 3 probe [exact_eval](../../research/prototypes/exact_eval/README.md)
  ([09 §7](09_validation_and_measurement.md)):
  - known-answer errors of 4e-19 to 4e-12 mm, re-checked independently;
  - floor about $\varepsilon_{64}\max|x|$ (1.9e-15 mm at the origin);
  - all five tiers resolvable for float64 inputs near the origin;
  - the old tessellated measure missed maxima by up to 49 % and passed one case that
    exact evaluation fails;
  - cost: 1.7–6.4× the tessellated evaluation.

## ADR-016 — `src/` layout; packaging deferred

- **Decision.** Production code in `src/reshape`. Tests and scripts use `pythonpath`; no build
  backend is added until distribution is needed. Adding `setuptools` as a build-only
  dependency then needs approval (pip is present, setuptools is not).
- **Alternatives.** Flat layout (risk of importing from the working directory); immediate
  packaging (new dependency without need).

## ADR-017 — Execution: synchronous core, cooperative cancellation, worker processes for background jobs

- **Decision.** The core runs synchronously in the caller's thread and checks a cancellation
  token at bounded intervals. Background jobs (GUI, batch) run in a separate **process** that
  reports progress, logs and issues through a `Pipe` and writes results to a job directory.
  Hard cancellation terminates the worker.
- **Alternatives.** Threads in the GUI process: no isolation from native crashes, and the GUI
  thread would freeze because OCC calls hold the GIL. OCC progress indicators: not possible
  from Python. Asyncio: no benefit for CPU-bound kernel calls.
- **Evidence.** Phase 3 runtime probe, re-checked independently
  ([10 §1](10_execution_performance_memory.md)):
  - long OCC calls hold the GIL (heartbeat 0–3 % of idle);
  - `Message_ProgressIndicator` cannot be subclassed;
  - `Message_ProgressScope` is not wrapped;
  - terminating a worker takes 0.04–0.05 s;
  - `multiprocessing.Queue` deadlocks with OCC-busy workers, so `Pipe` is used.

## ADR-018 — Parallelism by processes; OCC internal parallelism only where canonicalised

- **Decision.** Independent units (parts, solids, benchmark cases) run in worker processes;
  shapes cross processes as BinTools bytes. OCC internal parallel modes are off in validation runs
  and used elsewhere only where results are canonicalised.
- **Evidence.** Phase 3 runtime probe ([10 §1, §3](10_execution_performance_memory.md)):
  - two OCC calls in two threads: 0.95–0.99× (no speedup);
  - BRepMesh `InParallel`: up to 4.4× on multi-face parts;
  - Boolean `SetRunParallel`: 2.0×;
  - BinTools transfer is 2.3–3× smaller than BREP text and reads 70–90× faster than STEP.

## ADR-019 — CAD-independent IR and macro-parametric feature graph; adapters out of process

- **Decision.** `reshape.ir` (stdlib only) defines `TopologyGraph` and `FeatureGraph` as
  versioned JSON next to a STEP AP242 file. NX and CATIA adapters are separate packages that
  read these files and replay features through their APIs, verifying against the STEP.
- **Alternatives.** STEP construction history (no evidence of NX/CATIA import; Q25);
  adapters calling into the ReShape core (couples the core to vendor runtimes and their Python
  versions).
- **Evidence.** [08 §8](../research/08_parametric_feature_reconstruction.md).

## ADR-020 — Benchmark independence; promotion by copy

- **Decision.** `rsbench` never imports `reshape` internals for ground truth or metrics and
  calls only `reshape.api` for predictions. Code promoted from `rsbench` or prototypes is
  copied, and the copies are cross-tested ([12](12_prototype_reuse.md)).

## ADR-021 — Spatial index per mesh type

- **Decision.** `mesh.spatial` offers an rtree triangle index (default, robust to needle
  triangles) and a cKDTree candidate search (faster on regular meshes). The choice is made
  from the measured triangle aspect distribution.
- **Evidence.** E9: both exact to 1.3e-9 mm; kd-tree 4–8× faster on regular meshes, 1.2–2×
  slower on needle meshes.

## ADR-022 — Standard-library logging, JSON Lines job logs

- **Decision.** `logging` with named loggers and a `NullHandler` in the library; the runner
  writes JSON Lines. No logging dependency.

## ADR-023 — Checkpoints as NPZ/JSON/BREP with resume by checksum and configuration hash

- **Decision.** Optional per-stage checkpoints; resume only when the input checksums and the
  configuration hash match ([04 §5](04_pipelines.md)).
- **Alternatives.** Pickle (unsafe to load and version-fragile; OCC objects do not pickle);
  no checkpoints (failures on large parts cost full reruns).

## ADR-024 — Feature recovery levels; history never claimed

- **Decision.** Results state their level R1–R3 ([01 §3](01_context_and_principles.md)); R3
  features are delivered only when replay-verified; the original design history (R4) is never
  claimed.

## ADR-025 — Stay on OCCT 8.0.1 until pythonocc-core builds against 8.0.2

- **Decision.** Keep the locked environment; track Q22 (near-tangent robustness) through
  tests; re-evaluate when conda-forge publishes a pythonocc-core build for OCCT 8.0.2.
- **Alternatives.** Build pythonocc-core against 8.0.2 ourselves (maintenance burden, not
  conda-forge).

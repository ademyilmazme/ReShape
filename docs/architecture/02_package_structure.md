# 02 — Package structure, responsibilities and dependencies

Deliverables 1 and 2: the production package and directory structure, component
responsibilities, ownership and the dependency rules.

## 1. Repository layout

```text
ReShape/
├── src/
│   ├── reshape/                  production package (new, Phase 4 onwards)
│   │   ├── core/                 foundation: units, tolerances, errors, diagnostics, run context
│   │   ├── mesh/                 indexed mesh, I/O, preprocessing, mesh topology, spatial index
│   │   ├── geometry/             NumPy geometry: analytic and B-spline surfaces/curves, frames
│   │   ├── surfnet/              shared vertices and edges, and faces that follow them (report 39)
│   │   ├── fitting/              analytic and B-spline fitting, model selection, constraints
│   │   ├── kernel/               the ONLY OpenCascade importer: conversion, topology, builders,
│   │   │                         healing audit, exact queries, validity, STEP/BREP I/O
│   │   ├── ir/                   CAD-independent intermediate representation (stdlib only)
│   │   ├── validation/           runtime self-validation and reports
│   │   ├── recon/                Mode 1 front end: edges, segmentation, recognition, topology
│   │   ├── features/             feature recognition → feature graph (Design Intent, later)
│   │   ├── reference/            Mode 2 front end: registration, correspondence, observability
│   │   ├── morph/                Mode 3: nodal input, association, transfer, face plans, solve
│   │   ├── pipeline/             jobs, stage runner, checkpoints, workers, artefacts
│   │   ├── api.py                public programmatic interface
│   │   └── cli.py                command-line interface (argparse)
│   ├── reshape_gui/              PySide6 + OCC V3d application (later phase)
│   └── reshape_adapters/
│       ├── nx/                   runs inside NX Open's Python; reads IR JSON + STEP
│       └── catia/                pycatia/COM replay; reads IR JSON + STEP
├── benchmarks/rsbench/           benchmark framework (Phase 2; independent of reshape algorithms)
├── research/prototypes/          isolated research code (Phases 2–3; never imported by src/)
├── tests/
│   ├── reshape/                  unit and integration tests mirroring src/reshape/
│   ├── benchmarks/               existing Phase 2–3 tests
│   └── architecture/             dependency-rule tests (§3)
└── docs/{research,architecture}/
```

The `src/` layout keeps `import reshape` from accidentally picking up the working directory.
Until packaging is decided ([11 ADR-016](11_architecture_decisions.md)), pytest's `pythonpath`
gets `src`, as it already has `benchmarks` and `research/prototypes`. The GUI and the
adapters are top-level siblings of `reshape` so that the core can never import them.

## 2. Components

Each package has one responsibility and owns the concepts listed; no other package
re-implements them.

| Package | Responsibility | Owns | Must not |
|---|---|---|---|
| `core` | shared vocabulary and services with no geometry | `Units`, `ToleranceSpec`, `ToleranceContext`, `Floor`, `Verdict`, error classes and issue codes, `Issue`/`StageReport`/`RunReport`, `RunContext` (config, cancellation, progress, logger, seed), deterministic ids | import NumPy-heavy modules beyond NumPy, import OCC |
| `mesh` | everything on triangle meshes | `IndexedMesh`, `MeshTopology` (edges, incidence, adjacency, boundary loops, components), attributes (normals, areas, dihedrals), STL/OBJ readers, welding, orientation, statistics, spatial index (rtree/cKDTree), mesh sampling | import OCC; know about faces of a CAD model |
| `geometry` | evaluable NumPy geometry | `Frame` (centring and scaling), analytic surface and curve models, `BSplineSurfaceModel`/`BSplineCurveModel` (evaluation, derivatives, design matrices, knot refinement), point–surface distances | fit; import OCC |
| `fitting` | estimate geometry from samples | analytic fits (algebraic starts, faithful and orthogonal refinement), facet-consistency test, model selection, B-spline least squares (scattered, fixed-parameter, regularised), constrained multi-surface fitting, `FitReport` | import OCC; decide topology |
| `surfnet` | surface networks: what the faces of a B-Rep share, and the smallest changes that make them meet ([39](39_surface_network.md)) | authoritative vertices and edge curves, per-edge budgets, bounded corrections of pole nets, joint adjustment of analytic faces, settling of loose edges, bounds of the distance between an edge and its face, consistency stages | import OCC; fit data (it starts from the fits of `fitting`, `recon` and `morph`); repair silently |
| `kernel` | all OpenCascade use | `ShapeHandle`, `TopologyIndex` (stable ids), NumPy↔`Geom_*` conversion, B-Rep builders (shared-topology builder, topology-preserving updater), sewing/healing with audit, exact queries (projection, distance, `BRepGProp`), validity predicate, STEP/BREP I/O, tessellation for display/export | contain reconstruction decisions (which face, which type) |
| `ir` | CAD-independent model exchange | `TopologyGraph` (persistent entity ids, provenance), `FeatureGraph` (datums, sketches, features, relations with tolerance intervals), JSON schema and versioning | import anything outside the Python standard library (it must run inside NX's interpreter) |
| `validation` | self-checks used by every mode at runtime | strict solid predicate, deviation measurement through `kernel` exact queries, displacement preservation, continuity, measurement-floor bookkeeping, report assembly | judge itself against benchmark ground truth (that is `rsbench`) |
| `recon` | Mode 1 front end | edge classification, segmentation (sharp partition, fit-driven growth and splitting), recognition, tangent-boundary recovery, region adjacency → topology graph | build OCC shapes directly (uses `kernel` builders) |
| `features` | R3 feature recovery (Design Intent) | blend/chamfer recognition, datum clustering, zone-graph sketch–extrude search, revolves, patterns, replay verification → `FeatureGraph` | call proprietary CAD APIs |
| `reference` | Mode 2 front end | rigid and non-rigid registration, correspondence with uncertainty, observability (slippage) analysis, label transfer, displacement estimate for Mode 3 | claim tangential displacement it cannot observe |
| `morph` | Mode 3 core, also used by Mode 2 | nodal file reader and validator, node–face association, displacement transfer, face plans (affine exact / keep analytic / B-spline morph), joint control-point solve with edge coupling, edge and vertex updates | solve physics; reverse displacement vectors |
| `pipeline` | orchestration | `Job`, stage sequencing per mode, checkpoints and artefacts, in-process and worker-process runners, progress and cancellation plumbing | contain geometry algorithms |
| `api`, `cli` | public entry points | stable functions (`reconstruct_mesh`, `reconstruct_with_reference`, `morph_cad`, `validate_model`), CLI commands mirroring them | duplicate pipeline logic |
| `reshape_gui` | interactive application | Qt widgets, OCC viewer, job monitoring | reconstruction logic; it calls `api`/`pipeline` only |
| `reshape_adapters.*` | native CAD replay | translation of `FeatureGraph` JSON to NX/CATIA builders, verification against the STEP | depend on `reshape` internals |

### 2.1 Module granularity

Inside a package, modules follow the stages of the methodology, e.g.
`recon/edges.py`, `recon/segment.py`, `recon/recognise.py`, `recon/tangent.py`,
`recon/topology.py`; `morph/nodal_io.py`, `morph/validate.py`, `morph/associate.py`,
`morph/transfer.py`, `morph/plan.py`, `morph/solve.py`, `morph/update.py`. A module that grows
past about 600 lines or two responsibilities is split. No module named `utils` or `helpers`:
shared code moves to the package that owns the concept.

### 2.2 Modules of the redesigned parts (reports 36, 37, 39 and 42)

**Mode 1, `recon`:**

| Step | Modules |
|---|---|
| mesh context, edges, creases | `meshgraph`, `meshctx`, `edges`, `creases` |
| exact faces before any grouping, accuracy of the mesh | `exactsplit`, `slices`, `precision` |
| groups, growth and splitting, merging | `segment`, `absorb`, `partition`, `groupspline`; groups of more than 40 000 triangles: `gaps`, `walls` |
| fits | `fits`, `identify`; freeform: `freeform`, `bsurface`, `tube`, `sections` (`slicing`, `anchors`, `pleats`), `seamhold` |
| boundary evidence, selected network | `evidence`, `selection` |
| regions and their network of curves | `regions`, `network`, `topology`, `boundary` |
| regions that are no faces | `sortout`, `misfit`, `bands`, `narrow` |
| assembly with feedback | `reconstruct`, `accept`, `blame`, `skins`, `repair`; in `kernel`: `arrangement`, `build`, `fitsurface`, `buildface`, `edgecurve`, `trims`, `splitline`, `seam`, `rims`, `pieces`, `borders`, `folds`, `wires`, `lines`, `crossing`, `tangency` |

**S4, `validation`:** one engine, the subdivision of Bezier cells in `hullsep`. Only its exact
steps can clear a face or a pair; samples look for a contact in what they leave open.

| Step | Modules |
|---|---|
| check of a result against its reference | `selfint_rel` |
| exact check of the faces, then of the pairs | `exact`; faces: `facesep`, `facenet`, `netcone`; pairs: `hullstage`, `hullsep`, `hullcells`, `together`, `curvedsep` |
| beside a shared edge: its tolerance and angle at every place, the certificate of an edge | `sharedband`, `edgerun`, `edgebox` |
| corners at which a third face comes to a point | `needle` |
| trimmed outline and control hulls | `trimdomain`; in `kernel`: `outline`, `bezier`, `curvehull` |
| contacts the reference has as well | `inherited`, `sameplace`, `passed` |
| common points and their proof | `meeting`, `witness` |
| shapes without a reference (Mode 1, Retopology) | `planar_si` (planar pairs), `exact.settle` (all others) |
| search for a contact by samples | `selfint` |
| after STEP | `roundtrip` |

**Surface network, `surfnet` and the packages that use it:** prediction, correction and
realization are separate steps ([39](39_surface_network.md)).

| Step | Modules |
|---|---|
| the reference as exact B-splines, its loose edges | `surfnet`: `exact`, `settle`; `kernel`: `preflight`, `convert`, `exactcopy`, `settle` |
| shared vertices and edges, budgets | `surfnet`: `skeleton`, `clearance`, `tips` |
| analytic faces changed together | `surfnet`: `joint`, `tangent` |
| B-spline faces that follow the edges and corners | `surfnet`: `correction`, `bounded`, `corners` |
| the solved network in OpenCascade, read back | `kernel`: `realize`, `update`, `network`, `stated` |
| proof along whole edges | `surfnet`: `span`; `geometry`: `bernstein`, `unroll`; `kernel`: `certify` |
| where a network first becomes inconsistent | `surfnet`: `diagnose` |
| Modes 2 and 3 | `morph`: `network`, `transfer`, `edges`, `faces`, `solve` |
| Mode 1 and Retopology | `recon`: `follow`, `accept`, `blame`, `misfit`, `borrowed`, `sortout`, `swept`, `sweptjoin`; `kernel`: `build`, `buildface`, `trims`, `foot` |

## 3. Dependency rules

```mermaid
flowchart BT
    core[core]
    ir[ir<br/>stdlib only]
    mesh[mesh] --> core
    geometry[geometry] --> core
    fitting[fitting] --> geometry
    fitting --> mesh
    surfnet[surfnet] --> geometry
    kernel[kernel<br/>only OCC importer] --> surfnet
    kernel --> mesh
    kernel --> ir
    validation[validation] --> kernel
    recon[recon / Mode 1] --> fitting
    recon --> kernel
    recon --> validation
    features[features] --> recon
    features --> ir
    reference[reference / Mode 2] --> fitting
    reference --> kernel
    reference --> morph
    morph[morph / Mode 3] --> fitting
    morph --> kernel
    morph --> validation
    pipeline[pipeline] --> recon
    pipeline --> features
    pipeline --> reference
    pipeline --> morph
    api[api / cli] --> pipeline
    gui[reshape_gui] --> api
    adapters[reshape_adapters] -.reads JSON + STEP.-> ir
    rsbench[benchmarks/rsbench] -.calls for predictions.-> api
```

Arrows point from a package to what it may import (transitively allowed downwards). Rules:

1. `core` imports only the standard library and NumPy; `ir` only the standard library.
2. Only `kernel` (and `reshape_gui`, for display) import `OCC.*`. The numerical packages
   (`mesh`, `geometry`, `fitting`, `surfnet`) never see an OCC object.
3. Mode front ends do not import each other, with one exception: `reference` (Mode 2) uses
   `morph` (Mode 3) for its geometry update, because Mode 2 is registration followed by a
   morph ([04 §3](04_pipelines.md)).
4. `pipeline` is the only package that knows all modes; `api` and `cli` only call `pipeline`.
5. Nothing in `src/` imports `rsbench`, `research.prototypes` or test code. `rsbench` may call
   `reshape.api` to produce predictions, never `reshape` internals for ground truth.
6. `PySide6` is imported only in `reshape_gui`; NX Open and `pycatia` only in their adapters.

These rules are checked by a test (`tests/architecture/test_dependencies.py`) that parses
the `import` statements of every module with `ast` and compares them with an allowed-edges
table. No new dependency is needed for this.

## 4. Third-party dependencies per package

| Package | Allowed third-party imports |
|---|---|
| `core` | numpy |
| `ir` | — |
| `mesh` | numpy, scipy (sparse, csgraph, spatial), trimesh (I/O only, optional), rtree |
| `geometry`, `fitting`, `surfnet` | numpy, scipy |
| `kernel` | OCC (pythonocc-core), numpy |
| `validation`, `recon`, `features`, `reference`, `morph` | numpy, scipy, rtree (through `mesh`) |
| `pipeline`, `api`, `cli` | standard library (multiprocessing, logging, argparse, json) |
| `reshape_gui` | PySide6, OCC.Display |

No new dependency is required for any component in this document. `planegcs` (2D sketch
constraints) and `pycatia` (CATIA adapter) remain candidates for their phases
([13 §6](../research/13_technology_compatibility.md)), subject to approval.

## 5. Public surface

Only `reshape.api`, the dataclasses re-exported by it, `reshape.ir` and the CLI are public.
Everything else is internal and may change between versions without notice. The public
functions take paths or in-memory objects plus a configuration and return a result object
([03 §9](03_data_models_and_contracts.md)); they never print, never call `sys.exit`, and never
change global state (logging handlers are attached by the CLI and GUI, not by the library).

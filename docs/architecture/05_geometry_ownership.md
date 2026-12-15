# 05 — Geometry and topology ownership, OpenCascade lifetime and threading

Deliverable 5, and the OpenCascade part of requirement 6: object ownership, lifetime
management, thread safety and memory behaviour. Measured facts come from the Phase 3 runtime
probe ([runtime_probe](../../research/prototypes/runtime_probe/README.md)); §6 lists them.

## 1. Who owns what

| Object | Owner | Created by | Lifetime | Mutable? |
|---|---|---|---|---|
| input files | the caller | — | outside ReShape | never written by ReShape |
| `IndexedMesh` and its arrays | the stage that created it, then the job | `mesh.io`, `mesh.preprocess` | the job, or until the next checkpoint frees it | no (read-only arrays) |
| NumPy geometry models (`SurfaceModel`, `BSplineSurfaceModel`) | the stage output that contains them | `fitting`, `morph` | the job | no (frozen) |
| `TopoDS_Shape` of the reference CAD | a `ShapeHandle` created by `kernel.io` | STEP/BREP import | the job | **never** (read-only reference) |
| `TopoDS_Shape` under construction | a `ShapeEditor` (kernel-internal) | `kernel.build` or `kernel.update` | one stage | yes, only inside that stage |
| result shape | a `ShapeHandle` returned by the stage | `ShapeEditor.finish()` | the job | no |
| `Geom_*` / `Geom2d_*` objects | the shape that references them | `kernel.convert` | reference-counted by OCC handles | **never modified in place** once attached to a shape |
| `TopologyIndex` | its `ShapeHandle` | built once from `TopExp.MapShapes` | same as the handle | no |
| `TopologyGraph`, `FeatureGraph` (IR) | the job's outputs | `kernel` export, `features` | serialised with the results | no after emission |

## 2. Rules

1. **Single writer.** A shape is modified only inside the stage that created its
   `ShapeEditor`. When the stage returns, the editor is closed and the shape is wrapped in an
   immutable `ShapeHandle`. Downstream stages that need changes call
   `handle.copy_for_update()`, which takes a deep copy (`BRepBuilderAPI_Copy` with geometry
   copied).
2. **No in-place geometry edits.** OCC shares `Geom_Surface` and `Geom_Curve` handles between
   copies unless geometry is copied, so `SetPole` on a surface could change another shape.
   Updates therefore attach **new** geometry objects through `BRep_Builder.UpdateFace`,
   `UpdateEdge` and `UpdateVertex` ([06 §3](06_brep_reconstruction_strategy.md)).
3. **OCC objects never leave `kernel` as raw objects.** Other packages see `ShapeHandle`s,
   entity ids and NumPy data. `kernel` returns geometry to the numerical packages as
   `SurfaceModel`/`BSplineSurfaceModel`, and accepts it back in the same form.
4. **Stable entity ids.** `TopologyIndex` numbers faces, edges and vertices in
   `TopExp.MapShapes` order. It is computed once per handle and carried as `EntityId`s
   (`ref:F12`). This order is deterministic for a given shape. Ids are not derived from Python
   `hash()` or from memory addresses (`TopoDS_Shape.__hash__` is an address-based hash and
   differs between runs).
5. **Persistent identity across updates (Modes 2 and 3).** The topology-preserving update
   keeps every sub-shape of the copy in place. The face, edge and vertex ids of the reference
   are therefore the ids of the result, and the mapping is the identity. This is what lets a
   nominal feature tree, PMI or simulation setup refer to deformed faces. A rebuild-and-sew
   approach loses this mapping.
6. **Identity in Mode 1.** Ids come from regions (`reg:57`) and are stable for a given input,
   configuration and environment. They are not stable across configuration changes, and they
   are not claimed to be.
7. **Locations and assemblies.** STEP files with assemblies or located instances are flattened
   at import into one compound per part, with each location applied (`BRepBuilderAPI_Transform`
   with copy) and recorded. Inside the pipeline, faces carry identity locations, so the
   $(u,v)$ of a face refer to its surface directly. Multi-body inputs are processed per solid.
8. **Units at the boundary.** `kernel.io` reads STEP in mm (`xstep.cascade.unit`) and writes STEP
   in mm, recording the source unit. No other code converts units.

## 3. Lifetime and memory

- pythonocc wraps OCC objects in proxies that hold an OCC handle (reference count) or own the
  object, so an object stays alive while a Python reference exists.
  - Sub-shapes obtained from explorers are converted to their concrete type (`topods.Face(...)`)
    and kept as independent `TopoDS_*` values.
  - Code never keeps the explorer's internal `Current()` reference past the next `Next()`.
- Large objects are released by dropping references at stage boundaries. The pipeline keeps
  only what later stages declare they need. Examples: the triangle soup is dropped after
  welding, and per-face design matrices after the solve.
- Process memory is the measured peak working set. OCC's allocator and NumPy may keep freed
  memory in their pools, so budgets ([10 §4](10_execution_performance_memory.md)) are enforced
  per job, and long-lived processes such as the GUI run jobs in worker processes, which return
  all memory when they exit.

## 4. Threading

| Rule | Reason |
|---|---|
| A shape and everything derived from it are used by **one thread** at a time. | OCC shapes are not internally synchronised. Reading a shape from several threads is safe only while nobody writes, and the single-writer rule (§2) is easier to enforce per thread than per object. |
| No Python threads for parallel geometry work. Parallelism is by **processes** (per part, per face batch where the work is independent) or by OCC's own internal parallel algorithms where they exist. | Long OCC calls hold the GIL (measured: 0.95–0.99× with two threads; §6 and [10 §1](10_execution_performance_memory.md)). Processes also isolate native crashes ([08 §5](08_errors_and_diagnostics.md)). |
| Shape-to-id maps use OCC maps (`TopTools_IndexedMapOfShape`), not Python dicts or sets. | Python `hash()` ignores orientation while `==` does not (§6). |
| Shapes cross process boundaries as BinTools bytes (no triangulation), not as pickles. | BinTools is 2.3–3× smaller and much faster than BREP text, which is what pickling produces (§6) |
| BLAS threads are limited per worker (`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS`) when several workers run. | otherwise workers oversubscribe the cores (the E8 runner already did this) |
| The GUI thread never runs reconstruction; it talks to a worker ([10 §2](10_execution_performance_memory.md)). | responsiveness and crash isolation |

## 5. Determinism with OpenCascade

- **Order.** Iteration over sub-shapes uses `MapShapes` indices. No code iterates a Python `set`
  of shapes, and no dictionary keyed by shape hashes feeds a decision.
- **OCC parallelism.** OCC's internal parallel modes (`BRepMesh` in parallel, Boolean
  `SetRunParallel`) can change the order of results. They are allowed only where the result is
  canonicalised afterwards (sorted by geometry or index), and are switched off by default in
  validation runs.
- **Environment record.** Kernel versions (OCCT, pythonocc-core) are recorded in every run
  report. A result produced with another OCCT version is not expected to be bitwise identical.

## 6. Measured facts (Phase 3 runtime probe)

From the probe (11 lifetime tests, each in its own process; 0 crashes):

| Pattern | Result | Rule kept |
|---|---|---|
| `Geom_Surface` and triangulation handles used after the shape is deleted | valid (reference-counted handles) | allowed, but geometry is still never modified in place (§2) |
| faces, `TopExp_Explorer.Current()` results and `FindKey` results used after the parent is deleted | usable | allowed for read access; the explorer rule of §3 stays as a coding rule |
| Python `==` on shapes | orientation-sensitive (`IsEqual`), while `hash()` ignores orientation | maps from sub-shapes to ids use `TopTools_IndexedMapOfShape` (`IsSame` semantics), never Python dicts keyed by shapes |
| four threads reading one shape | identical results | concurrent reads are safe; the one-thread rule stays because OCC work holds the GIL ([10 §1](10_execution_performance_memory.md)), so threads give no speedup |
| `Message_ProgressIndicator.Start(None)` | segfault | never called; no progress indicators from Python |
| create/destroy loops (Boolean, BREP round trip, small STEP; 50 iterations) | flat memory | — |
| repeated mid-size STEP import (60 iterations) | plateau at about +65 MB after 16 iterations (allocator pools) | worker recycling bounds long-lived pools |
| `TopoDS_Shape` pickling | works (as BREP text) | not used; BinTools bytes for transfer |
| `Standard_Failure` | arrives as `RuntimeError`/`TypeError` with `OpenCASCADE Error [Name]` | `kernel` wrapper parses it into `KernelError` |

# 10 — Execution model, background processing, performance and memory

Deliverable 9, and the execution parts of requirement 4:
- GUI-independent execution;
- background processing with cancellation and progress reporting;
- memory management and performance.

All numbers come from the Phase 3 runtime probe
([runtime_probe](../../research/prototypes/runtime_probe/README.md), manifest
`benchmarks/manifests/p3_runtime_probe.json`) unless another source is cited. The machine
(6 cores / 12 threads, 32 GB, Windows 10) was shared with other jobs, so absolute times are
indicative; ratios and scaling exponents are the robust part.

## 1. Measured facts that drive the design

| Question | Finding | Consequence |
|---|---|---|
| Can Python receive progress or cancel inside an OCC call? | **No.** `Message_ProgressIndicator` has no constructor and no SWIG director in pythonocc-core 8.0.1.2, so it cannot be subclassed. `Message_ProgressScope` is not wrapped. `Start(None)` segfaults. A default `Message_ProgressRange()` is accepted but inactive. | Progress granularity is one kernel call. Hard cancellation means terminating a process. |
| Do long OCC calls release the GIL? | **No.** A heartbeat thread got 0–3 % of its idle rate during BRepMesh, Booleans, BRepCheck and STEP reading. The same holds for BRepMesh with `InParallel`: OCC's own threads work, but the calling thread holds the GIL. Two OCC calls in two Python threads: 0.95–0.99× (no speedup). An independent re-check measured 1 heartbeat during a long BRepMesh call, against 183 in 0.2 s idle. Subclassing `Message_ProgressIndicator` failed with "No constructor defined", and `Message_ProgressScope` raised "not wrapped". | A GUI or progress thread cannot stay responsive in the process that runs OCC work, so all OCC work runs in worker processes. |
| Do NumPy/SciPy release the GIL? | BLAS, sort and `cKDTree` queries: yes (heartbeat 0.9–1.0 of idle; 1.3–1.8× with two threads). `np.unique(axis=0)`: no. | Threads are useful only for GIL-releasing numerics, inside a worker. |
| OCC internal parallelism | BRepMesh `InParallel` is per face: 1.0× on a 2-face sphere, 4.4× on 176 faces, 2.1× on 2318 faces. Boolean `SetRunParallel`: 2.0×. | Use both inside a worker for display/export meshing and Booleans. Keep them off in validation runs where determinism matters ([05 §5](05_geometry_ownership.md)). |
| Worker start-up (spawn) | 0.10 s bare; 0.55 s with OCC modules; 1.16 s with OCC + SciPy + trimesh | Keep workers warm (a pool) for batches. The entry module imports only what the job needs. |
| Shape transfer between processes | BinTools binary is 2.3–3× smaller than BREP text and reads 70–90× faster than re-reading STEP (2318-face ABC part: 1.8 MB, 0.025 s read). `TopoDS_Shape` pickles as BREP text. Without triangulation the size is about one third. | Shapes cross processes as BinTools bytes without triangulation. Pickling is allowed but not used, because the text form is larger and slower. |
| IPC | `multiprocessing.Queue`'s feeder thread starves while OCC holds the GIL; the probe's first worker deadlocked. A warm `Pipe` round trip takes 21 µs. | Workers talk to the parent through `multiprocessing.Pipe` (or files), never `Queue`. |
| Exceptions | `Standard_Failure` surfaces as `RuntimeError`/`TypeError` with the text `OpenCASCADE Error [Name]: …`. Some failures are silent: a missing STEP file returns status 2, `ReadFromString` of garbage returns `None`, `MakeBox(-1, …)` builds a solid. Using an unwrapped class raises pythonocc's `ClassNotWrappedError`, which derives from `BaseException`, not `Exception` (verified independently). | `kernel` wrappers check statuses and results explicitly, parse the error name, and catch `ClassNotWrappedError` explicitly ([08 §2](08_errors_and_diagnostics.md)). |

## 2. Execution model

```mermaid
flowchart LR
    subgraph caller [caller process: CLI, GUI, notebook, rsbench]
      API[reshape.api] --> RUN{Execution}
      RUN -->|in_process| PIPE1[pipeline.run in caller thread]
      RUN -->|worker| SUP[JobSupervisor]
    end
    subgraph worker [worker process, spawn]
      ENTRY[pipeline.worker_main] --> PIPE2[pipeline.run]
    end
    SUP <-->|Pipe: progress, issues, log records, heartbeat| ENTRY
    PIPE2 --> JOB[(job directory:<br/>inputs manifest, checkpoints,<br/>outputs, report, job.log.jsonl)]
    SUP --> JOB
```

- **In-process** (`Execution.in_process()`): the pipeline runs in the caller's thread. Use it
  for scripts, tests and debugging. Cancellation is cooperative only, and a native crash ends
  the caller.
- **Worker** (`Execution.worker()`): the default for the GUI and batch runs. A supervisor in
  the caller starts a spawned process, sends the job description (paths, configuration,
  tolerance spec), and receives events through a `Pipe`. Results are written to the job
  directory, not sent through the pipe.
- **Events** (worker → caller): `Started`, `StageStarted(stage)`,
  `Progress(stage, fraction, message)`, `IssueRaised(issue)`, `Log(record)`,
  `Heartbeat(stage, entity)`, `Finished(status, outputs)`. The GUI subscribes through the
  supervisor's callback. The library itself has no Qt dependency.
- **Cancellation:**
  1. *Cooperative.* The supervisor sends `Cancel`; the worker's `CancelToken` is checked
     between kernel calls and loop iterations, and the run ends with `CANCELLED` and partial
     artefacts.
  2. *Hard.* If the worker does not stop within a grace period, the supervisor terminates it
     (measured: the process is joined in 0.04–0.05 s). The status is `CANCELLED (terminated)`.
  - **Latency** of cooperative cancellation equals the longest single kernel call between
    checks. Measured: 0.09 s per face on a 176-face SimJEB part, but 4 s for one call on a
    2318-face ABC part. The default grace period is therefore 5 s, configurable.
- **Progress** is reported per stage and per unit of work (face, region, iteration), because
  OCC calls cannot report progress. Fractions are weighted by measured stage costs and are
  monotone.
- **Crash isolation:** an abnormal worker exit becomes `KERNEL.CRASH`, with the last heartbeat's
  stage and entity ([08 §5](08_errors_and_diagnostics.md)).

## 3. Parallelism

| Level | Mechanism | Use |
|---|---|---|
| between jobs or parts | worker pool (spawn), one part per worker | batch runs, benchmarks, multi-body inputs |
| inside a worker, kernel | `BRepMesh` `InParallel`, Boolean `SetRunParallel` | display/export meshes, Booleans (feature replay); off in validation runs |
| inside a worker, numerics | BLAS threads; `cKDTree.query(workers=n)` | large solves and queries |
| faces of one part | not parallel in Phase 4 | the joint solve couples faces; revisit with profiles (A5 in [16](16_open_questions.md)) |

Rules:

- The worker count times the BLAS threads per worker must not exceed the core count (the
  supervisor sets `OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS` per worker).
- Python threads are never used for parallel OCC work.

## 4. Memory budgets

Measured rates (least-squares fits through the origin over 9 meshes, 2.5k–4.49M triangles; the
three largest meshes are synthetic subdivisions):

| Item | Measured | Budget rule |
|---|---|---|
| worker baseline after imports | about 135 MB | 0.2 GB per worker |
| persistent indexed mesh (float64 vertices, int32 triangles, edges, incidence, normals, areas, dihedrals) | 104 B per triangle (24 B minimum for geometry alone) | 0.1 GB per million triangles |
| transient peaks of mesh stages (parse, weld, adjacency, dihedrals) | 114–210 MB per M triangles; `trimesh.load` 440–550 MB per M | 0.4 GB per M triangles with NumPy loaders; avoid `trimesh.load` for large inputs |
| STEP import | 0.31 s per MB; peak about 7× the file size, retained about 2.5× | 8× file size reserved during import |
| B-Rep in memory | 1.7 KB/face (simple faces) to 30–70 KB/face (SimJEB) | measured per model, after import |
| `BRepCheck_Analyzer` | peak about 19 KB per face | included in the validation budget |
| rtree build | 148 MB per M triangles | only when a triangle index is needed |

Default job budget: **2 GB for meshes up to 4.5M triangles**. Larger inputs need a raised
budget or are rejected with `RESOURCE.MEMORY_BUDGET`, before work starts. The estimate comes
from the triangle count in the STL header or the file size. During the run the supervisor
samples the worker's working set; exceeding the budget ends the job with `RESOURCE`, rather
than letting Windows swap.

**Mode 3 solve memory.** E8 limited dense TSVD to ≤ 1200 unknowns per problem; larger
problems use sparse regularised normal equations. Dense memory is $8n^2$ bytes, so 1200
unknowns take 11.5 MB and 10⁴ unknowns would take 0.8 GB. The solver choice is part of the
budget check.

Memory hygiene:
- stage outputs drop what later stages do not need ([05 §3](05_geometry_ownership.md));
- long-lived processes (GUI) never hold kernel data of a finished job;
- a mid-size STEP import loop plateaued at about +65 MB after 16 iterations, so it is bounded,
  not a leak, and worker recycling after N jobs (default 20) keeps such pools bounded.

## 5. Performance budgets

Throughput, seconds per million triangles (median of 3, loaded machine):

| Operation | s per M | Decision |
|---|---|---|
| NumPy binary STL parse | 0.04 | use NumPy parsing for binary STL; trimesh for ASCII and OBJ |
| `trimesh.load` (no merge / merge) | 0.61 / 2.0 | not for large inputs |
| welding: `np.unique(axis=0)` / lexsort | 3.4 / 0.82 | lexsort-based welding (same result, 4× faster) |
| edge–face adjacency + manifold check | 0.57 | — |
| dihedral angles | 0.34 | — |
| connected components | 0.07 | — |
| `cKDTree` build / rtree build | 0.34 / 7.4 | rtree only where needle triangles require it (E9) |

Scaling exponents are 1.0–1.1, so the linear stages are linear in practice. Per-query costs:
- rtree `nearest`: 80–330 µs, nearly independent of N;
- `cKDTree` queries: data-dependent;
- `trimesh.proximity.closest_point`: 2–34 ms per point and up to 4.3 GB transient, so it is
  not used at scale.

**Budgets for Phase 4 and later** (to be confirmed on a quiet machine before they become
acceptance criteria):

| Stage | Budget |
|---|---|
| Mode 1 preprocessing (parse, weld, adjacency, dihedrals) | ≤ 3 s per M triangles |
| STEP import | ≤ 0.5 s per MB |
| Mode 3 morph, synthetic parts (E8 sizes) | ≤ the E8 prototype runtime on the same case (the production code must not be slower than the prototype) |
| validation (exact) | see [09 §5](09_validation_and_measurement.md) |
| cooperative cancellation latency | ≤ one kernel call; ≤ 5 s grace before hard termination |

## 6. GUI independence

The core never imports Qt. The future `reshape_gui` will:
1. call `reshape.api` with `Execution.worker()` and a progress callback;
2. marshal events to the Qt thread with signals;
3. load results from the job directory for display with OCC V3d/AIS.

Because display happens in the GUI process and reconstruction in the worker, the GUI needs
only the result files (STEP/BREP or BinTools, report JSON). The CLI uses the same API and the
same worker runner, so the GUI duplicates no reconstruction logic.

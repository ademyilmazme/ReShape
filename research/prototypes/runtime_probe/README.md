# Phase 3 runtime feasibility probe

Prototype code, not production code. It measures how pythonocc / OpenCASCADE, NumPy and SciPy
behave with respect to progress, cancellation, the GIL, worker processes, memory and mesh-scale
throughput, to give the Phase 3 architecture numbers instead of assumptions.

Environment: Windows 10, 6 cores / 12 logical CPUs, 32 GB RAM, Python 3.14, pythonocc-core 8.0.1.2
(OCCT 8.0.1 headers), NumPy 2.5.5, SciPy 1.18.1, trimesh 5.2.5, rtree 1.4.1, psutil not installed
(working set read with `GetProcessMemoryInfo` via `ctypes`). The workstation was shared: other
jobs ran during the probe, so absolute times are indicative; ratios and orders of magnitude are
the finding. Timings are medians of 3 repeats unless stated.

Run (from the repository root, with the project environment): `p1_progress.py`,
`p1b_cooperative.py`, `p2_gil.py`, `p2b_parallel.py`, `p3_startup.py`, `p3_process.py`,
`p4_memory.py`, `p4b_extra.py`, `p5_throughput.py`, then `aggregate.py`. Total about 40 minutes.
Raw outputs: `data/benchmarks/experiments/runtime_probe/` (Git-ignored, also holds the generated
meshes); aggregate: `benchmarks/manifests/p3_runtime_probe.json`. Fast tests:
`tests/benchmarks/test_runtime_probe.py`.

Measurement note: a Python sampler thread inside the measured process cannot sample while OCC
holds the GIL (see Q2), so peak working set of OCC-heavy stages is sampled from the parent
process (`common.run_staged`, 5 ms interval) and each stage runs in a fresh child process.

## Q1. Progress and cancellation inside OCC calls

| Mechanism | Result |
|---|---|
| Python subclass of `Message_ProgressIndicator` (override `Show`, `UserBreak`) | **Not possible.** The class has no constructor (`AttributeError: No constructor defined`), no SWIG director, no concrete subclass anywhere in `OCC.Core`; `Message_ProgressScope` is not wrapped |
| `Message_ProgressIndicator.Start(None)` | **Segfault** (access violation, exit 0xC0000005). Never pass a null handle |
| Default `Message_ProgressRange()` | Accepted by `BRepMesh_IncrementalMesh(shape, params, range)`, `BRepAlgoAPI_Fuse.Build(range)`, `BRepBuilderAPI_Sewing.Perform(range)`, `STEPControl_Reader.TransferRoots(range)`; inactive, so no progress and no break |
| `UserBreak` returning True stops the call | Not testable: no way to install an indicator |
| Terminate a worker process mid-call (fallback) | **Works.** `Process.terminate()` during a running fine `BRepMesh`: joined in 0.04-0.05 s (3 runs), no partial state to clean up |
| Cooperative cancel between Python-level steps (face by face meshing) | Works with ~0 overhead (face-by-face 0.94-1.00x of whole-shape time), but latency = the longest single call: 0.09 s (simjeb 630, 176 faces) vs **4.0 s** (ABC 00007380, 2318 faces, one face took 36 % of the total) |
| Timeout | Only meaningful on a worker process (an in-process OCC call cannot be interrupted) |

Conclusion: progress inside one OCC call is not available in this build. Cancellation of an
OCC call = kill the worker process. Progress = coarse, between Python-level steps (per phase,
per face batch, per Boolean).

## Q2. GIL behaviour

Heartbeat thread (1 ms sleep loop, idle rate about 750-870 per second) while the call runs in the
main thread; the fraction is heartbeats per second relative to idle.

| Call | Wall s | Heartbeat fraction | Longest gap s | Releases GIL? |
|---|---|---|---|---|
| `BRepMesh_IncrementalMesh` (sphere, 0.002) | 6.6 | 0.000 | 6.6 | no |
| Boolean fuse chain (40 spheres) | 1.5 | 0.03 | 0.07 | no (only between calls) |
| `BRepCheck_Analyzer` x3 (largest SimJEB) | 0.23 | 0.02 | 0.08 | no |
| `STEPControl_Reader` (largest ABC) | 1.6 | 0.003 | 1.4 | no |
| `BRepMesh` with `InParallel=True` (4 s) | 3.7 | 0.0006 | 3.7 | no (OCC worker threads run, GIL still held by the caller) |
| NumPy matmul 3000x3000 | 0.28 | 0.97 | 0.006 | yes |
| NumPy sort 8M | 0.14 | 0.90 | 0.006 | yes |
| `np.unique(axis=0)` 1.5M rows | 1.6 | 0.02 | 1.6 | **no** |
| `cKDTree` build 1.5M / query (workers 1 or 4) | 0.7 / 1.3 / 0.4 | 0.97-1.0 | 0.004 | yes |

Two OCC calls in two Python threads (independent shapes), median of 3 runs:

| Job | 2x sequential s | 2 threads s | Speedup |
|---|---|---|---|
| BRepMesh sphere | 7.1 | 7.5 | 0.95 |
| Boolean fuse chain | 1.50 | 1.52 | 0.99 |
| NumPy matmul 2500 / sort 6M | 0.33 / 0.20 | 0.26 / 0.11 | 1.26 / 1.77 |

OCC internal parallelism (releases nothing to Python, but uses cores inside one call):

| Setting | Off s | On s | Speedup |
|---|---|---|---|
| `BRepMesh` `InParallel`, 1-2 face sphere | 3.62 | 3.73 | 1.0 (parallel is per face) |
| `BRepMesh` `InParallel`, 176-face SimJEB part | 0.66 | 0.15 | **4.4** |
| `BRepMesh` `InParallel`, 2318-face ABC part (one face = 36 % of work) | 8.85 | 4.30 | 2.1 |
| Boolean `SetRunParallel` (40-sphere chain) | 1.70 | 0.86 | 2.0 |

Consequences: OCC calls hold the GIL for their whole duration, so a GUI or progress thread in the
same process freezes (and so does a `multiprocessing.Queue` feeder thread in the worker: use
`Pipe` / `Connection.send`, observed as a deadlock in the probe). Threads give no speedup for OCC.
Parallelism comes from (a) OCC's own `InParallel` / `SetRunParallel` inside one call, (b)
worker processes. NumPy/SciPy BLAS, sort, and `cKDTree` release the GIL; `np.unique(axis=0)` does not.

## Q3. Process-based parallelism (Windows, spawn)

Start-up (median of 5), measured from a light main module (`p3_startup.py`):

| Worker | Time to ready |
|---|---|
| bare interpreter | 0.10 s |
| + NumPy | 0.20 s |
| + OCC modules (mesh, Boolean, STEP, check, GProp, BRepTools) | 0.55 s |
| + OCC + first tiny mesh/Boolean | 0.56 s |
| + OCC + NumPy + SciPy + trimesh | 1.16 s |
| warm worker `Pipe` round trip (small message) | 21 microseconds |

A spawned main module is re-imported in the child: a heavy `__main__` (here `rsbench`) adds
about 0.6 s; keep worker entry points in a light module.

Shape transfer (string, median of 3; "STEP" = reading the file again in the worker):

| Part | Faces | STEP re-read s | BREP text MB / write s / read s | BinTools MB / write s / read s | With triangulation: BREP / Bin MB |
|---|---|---|---|---|---|
| SimJEB 630 | 176 | 0.74 | 8.25 / 0.30 / 0.078 | 2.77 / 0.007 / 0.009 | 11.0 / 4.1 |
| SimJEB 466 | 283 | 1.19 | 9.04 / 0.30 / 0.10 | 3.11 / 0.009 / 0.013 | 12.8 / 4.8 |
| ABC 00007380 | 2318 | 1.72 | 4.13 / 0.17 / 0.10 | 1.80 / 0.022 / 0.025 | 25.9 / 11.5 |
| ABC 00007379 | 1957 | 1.38 | 3.60 / 0.16 / 0.08 | 1.56 / 0.020 / 0.022 | 20.0 / 8.9 |
| Fusion seg largest | 42 | 0.06 | 0.36 / 0.011 / 0.005 | 0.13 / 0.0005 / 0.0008 | 1.0 / 0.4 |
| Fusion recon largest | 90 | 0.07 | 0.21 / 0.013 / 0.004 | 0.09 / 0.0008 / 0.0011 | 0.5 / 0.2 |

- All paths round-tripped exactly (face count and volume): `breptools.WriteToString/ReadFromString`,
  `breptools.Write/Read` (file), `bintools.Write/Read` to a file and to `bytes` (in memory).
- `TopoDS_Shape` **is picklable** in this build; the pickle is the BREP text (same size as
  `WriteToString`, 8.25 MB for SimJEB 630, dumps 0.25 s, loads 0.08 s).
- `bintools` (binary) is 2.3-3x smaller than text BREP, reads 4-9x and writes 8-40x faster, and reading it back is 70-90x faster than a STEP re-read.
  Triangulation roughly triples the size; ship geometry without it and re-mesh in the consumer unless the
  mesh is the product.
- End-to-end parent -> warm worker (Pipe) -> rebuild: 0.48 s for the 7.9 MB BREP string (worker read 0.078 s),
  0.23 s for 3.9 MB.

## Q4. Memory and lifetime

Fresh process per file, sampled from outside. Baseline after imports about 135 MB working set.
"Peak" is over the stage start; "retained" is the working set after the stage.

| File | STEP MB | Faces / edges | Read s, peak, retained MB | `BRepCheck` s, peak MB | `BRepGProp` (vol + area) s | Mesh 0.05 s, triangles, peak MB |
|---|---|---|---|---|---|---|
| SimJEB 630 | 8.1 | 176 / 462 | 0.62, 44, 12 | 0.07, 3 | 0.84 | 0.24, 24k, 6 |
| SimJEB 466 | 7.4 | 283 / 747 | 1.05, 58, 14 | 0.16, 6 | 2.34 | 0.36, 27k, 4 |
| SimJEB 316 | 7.1 | 568 / 1562 | 1.23, 40, 18 | 0.20, 11 | 1.93 | 0.37, 28k, 11 |
| ABC 00007380 | 5.1 | 2318 / 5731 | 1.53, 39, 20 | 0.51, 48 | 0.30 | 1.26, 140k, 53 |
| ABC 00007379 | 4.4 | 1957 / 4888 | 1.21, 33, 16 | 0.40, 42 | 0.25 | 0.75, 89k, 40 |
| ABC 00006377 | 3.4 | 1504 / 3866 | 1.25, 28, 16 | 0.43, 29 | 0.42 | 0.47, 52k, 46 |

- STEP import: 0.31 s per MB of STEP (median), peak working set about **7x the STEP file size**, retained
  about **2.5x** the file size (about 12-20 MB for 4-8 MB files). Memory per face varies with surface
  type (B-spline heavy SimJEB 30-70 KB/face, ABC 7-10 KB/face); use file size or measured
  data, not a per-face constant, for STEP-derived shapes.
- Synthetic compound of copied boxes (6k, 24k, 96k faces): retained **1.7 KB per face** after build,
  **1.6 KB per face** more after meshing, `BRepCheck` peak **19 KB per face** and 0.30 ms per face,
  meshing 0.20 ms per face, build 17 microseconds per face. Everything returned to baseline (+4-10 MB)
  after `del` + `gc.collect()`.
- Mesh retained in OCC: about 77 MB per million triangles (small samples).
- Leak loops (create / mesh / check / destroy, `gc.collect()` each iteration): Boolean+mesh 50
  iterations +0.3 MB total (slope 0.004 MB/iter), BREP string round trip 50 iterations 0.0 MB,
  small STEP 50 iterations +1.5 MB (slope -0.003 MB/iter). Mid-size STEP (5 MB) 60 iterations: working set
  rises from 155 to about 215-220 MB by iteration 16 and then stays flat (median of iterations 11-30:
  212, 31-60: 220 MB; it oscillates between about 165 and 220 MB as the allocator trims). Bounded
  plateau of about +65 MB, not a leak.
- Lifetime (each test in its own process, 0 crashes): a `Geom_Surface` handle from `BRep_Tool.Surface`
  and a `Poly_Triangulation` handle stay valid after the shape and all faces are deleted and the heap is
  churned (handle ref counting works); a face, an `Explorer.Current()` result and `IndexedMap.FindKey`
  result stay usable (no crash, correct values) after the explorer / map / parent shape are deleted (the
  wrappers copy the ref-counted `TopoDS_Shape`). Shapes are usable from another thread; four threads running
  `BRepGProp` on one shared shape (serialised by the GIL) gave identical results.
- Hash/equality: Python `==` is `IsEqual` (location, TShape and orientation): a face and its reversed copy
  compare unequal; `hash()` ignores orientation (equal hashes). A dict keyed by shapes therefore keeps reversed
  copies as separate keys and found all 42 faces from a second exploration of the same shape. Use `IsSame`
  when orientation-free topological identity is wanted (OCC `TopTools` maps do).
- Crash-prone: `Message_ProgressIndicator.Start(None)` segfaults. Null shapes are safe to explore (0 items) and
  `topods.Face(null)` returns a null face.

## Q5. Mesh-scale throughput

Meshes (binary STL, each run in a fresh process, 100 000 query points): real: Fusion 360 recon
largest OBJ (2.5k triangles), SimJEB 394 OBJ (332k), ABC STL (547k and 992k), Thingi10K 64446 OBJ (515k)
and 226669 STL (1.12M); **synthesised** (one level of 4x subdivision, no mesh above 1.12M exists in the
subsets): SimJEB 394 (1.33M), Thingi 64446 (2.06M), Thingi 226669 (4.49M). Timings are medians of 3
repeats up to 1.12M triangles and a single run above (the 4x meshes). The textured Thingi OBJ cannot be
loaded by `trimesh.load` here (needs Pillow, not installed), so OBJ was read with a small NumPy/Python parser.

Fitted rates (least squares through the origin on all nine meshes; "peak" = extra working set during
the operation over its start; log-log exponents of 0.94-1.12 show the
linear operations are near-linear):

| Operation | s per million triangles | Peak MB per million triangles |
|---|---|---|
| NumPy binary-STL parse (`frombuffer`, float64 soup) | 0.04 | 114 |
| `trimesh.load` process=False | 0.61 | 440 |
| `trimesh.load` process=True (merge) | 2.0 | 550 |
| Weld, `np.unique(axis=0)` | 3.4 | 208 |
| Weld, `np.lexsort` (same result, checked equal) | 0.82 | about 160 |
| Edge-face adjacency + manifold counts | 0.57 | about 165 |
| Dihedral angles (normals, areas, arccos) | 0.34 | about 190 |
| Connected components (SciPy csgraph) | 0.07 | noisy (below 30 for most, 405 at 4.5M) |
| `cKDTree` build (centroids) | 0.34 | about 30 |
| `cKDTree` query 1e5 points, 1 worker / 4 workers | 0.1-8 s per 1e5 queries, data dependent (not N dependent) / about 3.3x faster | small |
| rtree bulk build (triangle boxes) | 7.4 | 148 |
| rtree `nearest(1)` for 1e5 points (box distance only) | 8-33 s total, 80-330 microseconds per query, about independent of N | 0 |
| `trimesh.proximity.closest_point` (exact), 1000 points | 2 s (332k) to 34 s (4.5M): **2-34 ms per point** | 0.4-4.3 GB transient |

Two of the real meshes are not watertight (ABC 547k: 932 non-manifold edges; Thingi 64446:
7115 boundary edges, 7 non-manifold), so the checks found real defects; ABC 992k, Thingi 226669 and
SimJEB 394 are closed manifolds (5, 5 and 14 components).

Reasonable indexed layout, measured as the arrays actually built (per triangle, closed manifold, V = F/2,
E = 1.5 F): vertices float64 12 B, faces int32 12 B, unique edges int32 12 B, edge counts int64 12 B,
interior face pairs int32 12 B, face normals float64 24 B, areas float64 8 B, dihedrals float64 12 B =
**104 B per triangle (104 MB per million)**. Minimal geometry (vertices + int32 faces) is 24 B per triangle
(36 with int64 faces); the triangle soup used while loading is 72 B per triangle in float64 (50 B per
triangle in the STL file). Persistent arrays 104 MB + transient 160-210 MB per million triangles for the
NumPy pipeline gives a planning figure of about **0.3-0.4 GB per million triangles** peak; going through
`trimesh.Trimesh` costs about 0.55 GB per million. Plan 4.5M triangles at roughly 1.5-2 GB with the NumPy pipeline.

## Q6. pythonocc facts

- pythonocc-core 8.0.1.2, OCCT 8.0.1 (`Standard_Version.hxx`), Python 3.14.
- `Standard_Failure` surfaces as a plain Python exception whose message is `OpenCASCADE Error [<Name>]:
  <message> (in <where>)`: `StdFail_NotDone` -> `RuntimeError` (e.g. `BRepBuilderAPI_MakeEdge` of coincident points),
  `Standard_TypeMismatch` -> `TypeError` (`topods.Face(solid)`). It is **not** an instance of `Standard_Failure`;
  match on the message prefix. Raised identically inside a worker thread.
- Silent failure modes (no exception): `STEPControl_Reader.ReadFile` of a missing file returns a status (2);
  `breptools.ReadFromString("garbage")` returns `None` and prints a message to the console; `BRepPrimAPI_MakeBox(-1,1,1)`
  builds a solid. Check status codes and `IsNull()` / `IsDone()` explicitly.
- Python exceptions inside callbacks: not applicable (no callbacks can be installed).

## Caveats

- Timings on a shared workstation (other jobs ran during the probe); the first p2 run also overlapped
  an earlier killed run and was discarded and repeated alone.
- OCC performance depends strongly on the model (one face dominates in some ABC parts); the BRepMesh
  and Boolean numbers are for the models named here.
- Meshes above 1.12M triangles are subdivided copies of real meshes (coplanar, regular), so their
  adjacency and tree timings are optimistic compared with real needle-heavy CAD tessellations (see E9).
- `ckdtree_query` and trimesh closest-point times depend on geometry (extent, clustering, aspect), not
  only on N; the fits for those rows are descriptive only.

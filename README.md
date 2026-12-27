# ReShape

Standalone engineering software for mesh-to-B-Rep reconstruction, design-intent recovery and
deformed-geometry reconstruction, with Siemens NX and CATIA V5 adapters. The geometry kernel is
OpenCascade, used through `pythonocc-core`.

**Status: v1.4.0.** Three modes, each a command, a `reshape.api` function and a task in the
desktop GUI (`ReShape.exe` on Windows, `run.bat` or `reshape-gui` from source):

- **Mode 3, CAD morphing** (`reshape morph`, `morph_cad`). A reference STEP plus an externally
  computed nodal displacement field gives a morphed B-Rep with the reference topology and
  entity ids. Every run has a strict validation report and STEP/BREP outputs.
- **Mode 2, reference-assisted** (`reshape mode2`, `morph_to_mesh`). A reference STEP is
  morphed onto a deformed STL.
- **Mode 1, mesh to CAD** (`reshape mode1`, `reconstruct_mesh`). A closed STL gives a valid
  solid, with analytic faces where they fit and B-spline faces for freeform regions.
  `--design-intent` adds relations, holes, fillets, circular patterns, `feature_graph.json`
  and a verified feature history that `reshape-adapters nx --features` builds as native,
  editable NX features.

**Results.** The benchmark has 199 cases at the default target of 0.10 mm, run once with the code of 24 December 2026
([report 39](docs/architecture/39_surface_network.md), section 13):

| Mode | Cases | Success | With warnings | Inconclusive | Mesh too coarse to tell | Failed |
|---|---|---|---|---|---|---|
| 1, mesh to CAD | 114 | 65 | 10 | 0 | 33 | 6 |
| 2, CAD onto a deformed STL | 53 | 49 | 1 | 0 | 0 | 3 |
| 3, CAD with FE displacements (SimJEB) | 32 | 32 | 0 | 0 | 0 | 0 |

- ReShape was developed with these cases. Parts it has never seen may do worse.
- The 32 cases of Mode 3 were run again with the code of 1.4.0: 32 successes. Mode 1 has changed since for exact fine meshes. 15 of its
  cases were run again: 13 gave the same result, 2 a closer one. Mode 2 was not run again.
- Mode 1 returns a valid solid for 108 of the 114 meshes. 104 of them are complete CAD solids, the other four
  keep facets where no surface was found.
- "Mesh too coarse to tell" does not mean that the solid is wrong: 30 of the 33 are within 0.10 mm of the
  true part. Mode 1 does not have the original CAD, so it never certifies accuracy against it. It
  reports an estimate, separate from the distance to the mesh.
- Neighbouring faces share one solved edge. Its distance from both faces is proved along the whole edge, in
  the file that was written, and self-intersections are ruled out by proof, not by samples.
- **Known defect in Mode 2:** three cases with turned parts (a flange, a disk) that worked before now end as `failed`,
  because OpenCascade cannot mesh a full-turn cone face of the result. The solid is kept as
  `unverified_result.brep`.

**Siemens NX** ([report 40](docs/architecture/40_nx_export.md)). `reshape-adapters nx`, or *Export to NX* in the GUI,
writes a native part with NX 2506 in batch. Before you get it, the part is measured inside NX against ReShape's
solid, saved, opened again and measured the other way round.

- Without `--features` it holds the exact solid. With `--features` it holds sketches, Extrude, Revolve, Hole, Edge
  Blend, Pattern Feature and Replace Face with named dimensions, which are tried out by changing them one at a time.
- If NX cannot build a feature, the part holds the verified solid instead, and the message says which feature and why.
- All 296 test parts are verified in NX. The 96 machine parts among them (shafts, hubs, brackets, housings, pipes) are
  native from the base on, and so are 55 of the 56 that went from an STL through Mode 1. Of 108 solids of the Mode 1
  benchmark 79 have a native base, 3 native features on an imported body, 26 none; of 36 unseen CAD models 25, 6 and 5.
- Turbine vanes, castings, bent pipes and other bodies without extruded or turned parts stay imported solids.

**Your own NX part, brought to the cold shape** ([report 45](docs/architecture/45_native_history_editing.md)). If you have
the NX part that the hot reference came from, *NX history...* in the GUI or `reshape-adapters nx-history` edits its features
after Mode 3 until it is the cold shape. Sketches, constraints, formulas and features stay the same objects.

- It changes numbers first, then curves, splines, planes and directions, and last, if you allow it, single faces.
- A copy is edited, never your file. The new part is opened in a second NX session and compared with the original, feature
  by feature, and with the cold shape. If it is not within 0.10 mm, there is no part, and the Mode 3 result stays as it is.
- 15 of 16 test cases end with a verified part; the last, a bent shaft, is refused. They are small parts made for this test.

1.4: Mode 3 follows Gaun et al. (2014) B-spline morphing (edge curves first, then faces with
their shared boundaries as constraints; accuracy by Gaun's Eq. 21), the default target is
0.10 mm in all modes, and valid results with local deviations are delivered with warnings
([report 29](docs/architecture/29_mode3_gaun_s4_r3.md), [report 28](docs/architecture/28_redesign_round2.md)).
The desktop GUI has a **CAD repair workspace** (Repair & Edit CAD): merge faces (exactly, onto
an analytic surface or one B-spline, a faceted airfoil included), remove extra edges and small
faces, delete, stitch and split faces, check the geometry; every edit is previewed, measured
against the tolerance, undoable and checked again before export
([report 31](docs/architecture/31_cad_repair_workspace.md)).

Mode 1 finds the exact analytic faces of a mesh before it groups the rest
([report 36](docs/architecture/36_global_segmentation.md)). The self-intersection check decides by
bounds on the exact surfaces only ([report 37](docs/architecture/37_certified_s4.md),
[report 39](docs/architecture/39_surface_network.md)). A Mode 1 result is no longer called accurate because
it matches a coarse mesh ([report 38](docs/architecture/38_accuracy_certification.md)).

Results and limits: [1.1 report](docs/architecture/24_v1_1_report.md),
[Phase 5 report](docs/architecture/21_phase5_report.md),
[Phases 6–11](docs/architecture/22_phases_6_to_11.md), [user guide](docs/user_guide.md),
[docs/api/mode3.md](docs/api/mode3.md). See [Roadmap](#roadmap).

## Technology stack

| Component | Version | Source |
|---|---|---|
| Python | 3.14.11 | conda-forge |
| pythonocc-core | 8.0.1.2 (`novtk` build) | conda-forge |
| OpenCascade (OCCT) | 8.0.1 (`novtk` build) | conda-forge |
| NumPy | 2.5.5 (MKL BLAS) | conda-forge |
| SciPy | 1.18.1 | conda-forge |
| trimesh | 5.2.5 | conda-forge |
| rtree / libspatialindex | 1.4.1 / 2.1.0 (added in Phase 2) | conda-forge |
| PySide6 / Qt | 6.12.1 | conda-forge |
| pytest / pytest-cov | 9.2.0 / 7.1.0 | conda-forge |
| Ruff | 0.17.7 | conda-forge |

All packages come from conda-forge. Nothing is installed with pip.

### Why this combination

- **pythonocc-core 8.0.1.2** is the newest release on conda-forge. It requires
  exactly OCCT 8.0.1 (`occt ==8.0.1`), so the OCCT version follows from it.
  OCCT 8.0.2 also exists on conda-forge, but no pythonocc-core build uses it yet.
- **The `novtk` build variant.** pythonocc-core and OCCT come in `all` and `novtk`
  variants. The `all` build of OCCT depends on `vtk`/`vtk-base`. ReShape uses
  OpenCascade's native OpenGL visualization (V3d/AIS), so the `novtk` variant
  keeps VTK out of the environment entirely.
- **Python 3.14** is the newest Python with pythonocc-core 8.0.1.2 builds
  (3.10–3.14; there is no 3.15 build). SciPy, NumPy and PySide6 also publish
  3.14 builds, and a trial solve gave the same package set as Python 3.13 apart
  from the interpreter. 3.14 is in its 11th bugfix release and is supported
  longer.
- The other direct dependencies are pinned to the minor version that was
  verified. The solver chose every transitive package.

## Environment

The environment is a prefix-based Conda environment in `./.venv` (not a named
environment, and not a Python `venv`).

| File | Purpose |
|---|---|
| `environment.yml` | Portable spec: direct dependencies, `conda-forge` + `nodefaults`. |
| `conda-win-64.lock` | Explicit win-64 lock: exact URLs and MD5s for all 99 packages. |
| `.venv/.condarc` | Environment-local config: `conda-forge`, `channel_priority: strict`. |

### Create

Run these from the repository root. For an exact rebuild on Windows (recommended):

```powershell
conda create -p .\.venv --file conda-win-64.lock
```

For a portable solve (any platform; transitive versions may differ):

```powershell
conda env create -p .\.venv -f environment.yml
```

### Activate

```powershell
conda activate .\.venv
```

If PowerShell reports `Run 'conda init' before 'conda activate'`, either run
`conda init powershell` once (this edits your PowerShell profile), or load the
hook for the current session only:

```powershell
(& conda "shell.powershell" "hook") | Out-String | Invoke-Expression
```

> **Always activate before use on Windows.** On this machine the base Miniconda
> `Library\bin` (which holds an older MKL and TBB) is on the system `PATH`. If
> you run `.venv\python.exe` without activating, NumPy's MKL can load those
> DLLs and the interpreter crashes with `0xc06d007f`. Activation puts
> `.venv\Library\bin` first. `tests/conftest.py` stops pytest with a clear
> message when the environment is not activated. To run a single command
> without activating, use `conda run -p .\.venv <command>`.

### Update or recreate

```powershell
conda env update -p .\.venv -f environment.yml --prune
```

```powershell
conda env remove -p .\.venv
```

After changing dependencies, regenerate the lock (`Out-File` avoids
PowerShell 5.1's UTF-16 output from `>`):

```powershell
conda list --explicit --md5 -p .\.venv | Out-File -Encoding ascii conda-win-64.lock
```

User-level `~/.condarc` lists `defaults` after `conda-forge`, and conda merges
channel lists across config files. Use `environment.yml` (which declares
`nodefaults`) or `--override-channels -c conda-forge` to keep `defaults` out
entirely.

## Verification

```powershell
python -m pytest
```

```powershell
python -m pytest --cov=tests --cov-report=term
```

```powershell
ruff check .
```

```powershell
ruff format --check .
```

The smoke tests in `tests/` build their geometry in code (a 40×30×20 box with
an R5 through-hole). They don't use the benchmark datasets, and they write
files only to pytest's temporary directories.

| Module | Covers |
|---|---|
| `test_occ_kernel.py` | Imports and versions (pythonocc, conda record, loaded `TKernel.dll`, STEP header); solid creation; boolean cut; `BRepCheck` validity; volume and area against closed-form values; STEP write and re-read; binary STL with controlled deflection. |
| `test_trimesh_mesh.py` | STL import, vertex and face access, face normals, face adjacency, watertightness, winding consistency, Euler characteristic, and mesh volume and area against the B-Rep within deflection-derived bounds. |
| `test_numerics.py` | Linear solves, eigendecomposition, linear least squares (NumPy and SciPy), SVD plane fit, nonlinear sphere fit (`scipy.optimize.least_squares`). |
| `test_visualization.py` | `QApplication`; pythonocc `Display` with the PySide6 backend; OCCT offscreen rendering; native OCCT viewer embedded in a PySide6 widget, rendered and captured. |

Temporary worktrees do not belong beside the repository. This makes one in the system's temporary
folder, runs a command in it and removes it (it stays only if it holds uncommitted files):

```powershell
python scripts/temp_worktree.py HEAD -- python -m pytest -q tests/architecture
```

`test_native_viewer_in_pyside6_widget` is marked `gui`. It opens a 480×360
window for about a second. Use `python -m pytest -m "not gui"` to skip it
(on a headless machine, for example).

Fast and full test runs (the suite is organised by markers; `slow` marks tests above about 5 s):

```powershell
python -m pytest -m "not gui and not slow"   # fast suite, about 90 s
python -m pytest -m "not gui"                # full suite, everything but the desktop test
python -m pytest                             # everything, including the gui test
```

`test_native_viewer_in_pyside6_widget` (marker `gui`) needs an interactive desktop session with
OpenGL; it passed in the development environment and is deselected only on headless machines.

## Install and use

After creating and activating the environment (below), `pip install --no-deps .` adds the
`reshape`, `reshape-gui` and `reshape-adapters` commands. The
[user guide](docs/user_guide.md) covers all three modes, the GUI, the CAD adapters, statuses
and limits.

## Quick start (Mode 3)

Mode 3 morphs a reference CAD (STEP) with a nodal displacement file (`Node ID, X, Y, Z, UX, UY,
UZ`, millimetres). ReShape runs no FEM; the field is an input. The example data under `data/` is
Git-ignored, so generate it first (a 40 x 30 x 20 mm box with an R5 hole and two analytic fields;
about 20 s):

```powershell
conda activate .\.venv
python benchmarks/scripts/make_mode3_example.py
```

This writes `data/examples/mode3/reference.step`, `nodes_expansion.csv` (affine: the exact
transform path) and `nodes_bending.csv` (non-affine: the B-spline morph). The lower-level
generators of the benchmark framework are `python -m rsbench.deform.examples` (with `benchmarks`
on `sys.path`), which writes more worked cases to `data/benchmarks/deform_examples/`.

Check the nodal file against the CAD, then morph:

```powershell
python scripts/reshape.py check-nodes --reference data/examples/mode3/reference.step --nodes data/examples/mode3/nodes_bending.csv
python scripts/reshape.py morph --reference data/examples/mode3/reference.step --nodes data/examples/mode3/nodes_bending.csv --tier engineering --semantics forward --direction cold_to_hot --out data/examples/mode3/job_bending
python scripts/reshape.py morph --reference data/examples/mode3/reference.step --nodes data/examples/mode3/nodes_expansion.csv --tier engineering --semantics forward --direction cold_to_hot --out data/examples/mode3/job_expansion
```

Add `--worker --timeout-s 600 --memory-budget-mb 8000` to run in a cancellable worker process with
budgets, `--preserve-parametrisation` to force B-spline faces. Each job directory holds
`report.json`, `report.md` and `outputs/result.step` / `result.brep`. From Python:

```python
from reshape.api import morph_cad, check_nodal_file

result = morph_cad(
    "reference.step",
    "nodes.csv",
    tolerance="engineering",
    semantics="forward",
    direction="cold_to_hot",
    output_dir="job",
)
print(result.status, [i.code for i in result.issues])
```

| exit code | `morph` | `check-nodes` |
|---|---|---|
| 0 | `success`: S1-S6, STEP round trip and accuracy at the target pass | file passed all checks |
| 1 | `failed`: invalid solid, confirmed self-intersection, failed round trip or non-local deviation (partial outputs carry a `partial_` prefix) | a check failed |
| 2 | usage error | usage error |
| 3 | `not_resolvable` (target below the achievability floor, or a Mode 1 mesh too coarse to verify it) or `inconclusive` (S4 undecided); results are kept, never reported as success | - |
| 4 | `success_with_warnings`: valid and verified, deviation above the target only locally (at most 5 % of the judged points), or not proven for every edge that it lies on its faces within the target | - |
| 130 | cancelled | - |

Reference: [docs/api/mode3.md](docs/api/mode3.md) (API, job directory, report schema, issue
codes, nodal file contract, what is supported and what is not).

## VS Code

`.vscode/settings.json` points the Python extension at
`${workspaceFolder}/.venv/python.exe`, enables pytest, and points the Ruff
extension (`charliermarsh.ruff`) at the environment's binary. conda-forge
installs it as `.venv/Library/bin/ruff.exe`, outside the interpreter's
`Scripts` folder, so the extension would not find it on its own. It also keeps `.venv` and
`references/datasets` out of the file watcher and search.

## Repository layout

```
environment.yml       portable Conda spec
conda-win-64.lock     exact win-64 package list
pyproject.toml        pytest and Ruff configuration (no packaging yet)
docs/research/        literature review, methodology, benchmark specification, experiments (Phases 1-2)
docs/architecture/    production architecture, ADRs, risks, roadmap (Phase 3), Phase 4 log (18)
docs/api/             API reference (Mode 3)
src/reshape/          production package (Phase 4: Mode 3 vertical slice)
benchmarks/rsbench/   benchmark framework: tolerances, ground truth, metrics, datasets (Phase 2)
research/prototypes/  isolated research prototypes and feasibility probes (Phases 2-3)
tests/                environment smoke tests and benchmark/prototype tests
references/           research papers and dataset archives (local only, Git-ignored)
data/                 generated benchmark data and experiment outputs (local only, Git-ignored)
.venv/                project-local Conda environment (Git-ignored)
```

`references/` and `data/` stay local and are never committed. The production
package is `src/reshape/` ([architecture](docs/architecture/02_package_structure.md)).

## Roadmap

ReShape supports three reconstruction modes that share one geometry kernel,
fitting, tolerance and validation layer: Mode 1 Mesh Reconstruction (STL to
B-Rep and, where feasible, editable features), Mode 2 Reference-Assisted
Reconstruction (original CAD + deformed STL) and Mode 3 CAD Morphing (original
CAD + externally computed nodal displacements). ReShape performs no FEM,
thermal or structural analysis. Phases 6–11 were approved in advance (2026-12-15).

| Phase | Content | Status |
|---|---|---|
| 0 | environment | done |
| 1, 1B | literature review, scientific audit, modes | done |
| 2 | datasets, benchmark framework, experiments E1-E10 | done |
| 3 | software architecture and implementation plan | done |
| 4 | foundation packages + Mode 3 vertical slice | Mode 3 slice implemented (restricted scope) |
| 5 | Mode 3 on real FE fields (SimJEB) | done (targets not met, see report 21) |
| 6 | Mode 2 (reference CAD + deformed STL) | done (report 22) |
| 7 | Mode 1 As-Is (valid B-Rep, analytic recovery) | done (report 22) |
| 8 | Mode 1 Design Intent (constraints, features) | done (report 22) |
| 9 | GUI (PySide6 + OpenCascade viewer) | done (`python -m reshape_gui`, report 22) |
| 10 | Siemens NX and CATIA adapters | done (NX: reports 40 and 45; CATIA untested, report 22) |
| 11 | release hardening (packaging, user guide, end-to-end tests) | done (v1.0.0) |
| 1.1 | exact S4 hull test, Mode 1 freeform faces, Mode 2 coarse meshes, NX feature tree, GUI redesign, Windows executable | done (report 24) |

Details and acceptance criteria: [docs/architecture/14_implementation_roadmap.md](docs/architecture/14_implementation_roadmap.md).

## Branches

- `main`: the stable branch. It only receives verified work.
- `Development`: the integration branch where day-to-day development happens.

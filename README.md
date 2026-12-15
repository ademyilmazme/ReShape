# ReShape

Standalone engineering software for mesh-to-B-Rep reconstruction, parametric CAD
reconstruction and deformed-geometry reconstruction, with planned Siemens NX and
CATIA integrations. The geometry kernel is OpenCascade, used through
`pythonocc-core`.

**Status: Phase 3 (software architecture).** Phases 0 (environment), 1 and 1B
(literature review, scientific audit) and 2 (datasets, benchmark framework,
experiments) are complete. Phase 3 designs the production architecture
([docs/architecture](docs/architecture/00_index.md)); there is no production
reconstruction code and no application GUI yet. See [Roadmap](#roadmap).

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

`test_native_viewer_in_pyside6_widget` is marked `gui`. It opens a 480×360
window for about a second. Use `python -m pytest -m "not gui"` to skip it
(on a headless machine, for example).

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
docs/architecture/    production architecture, ADRs, risks, roadmap (Phase 3)
benchmarks/rsbench/   benchmark framework: tolerances, ground truth, metrics, datasets (Phase 2)
research/prototypes/  isolated research prototypes and feasibility probes (Phases 2-3)
tests/                environment smoke tests and benchmark/prototype tests
references/           research papers and dataset archives (local only, Git-ignored)
data/                 generated benchmark data and experiment outputs (local only, Git-ignored)
.venv/                project-local Conda environment (Git-ignored)
```

`references/` and `data/` stay local and are never committed. The production
package will live in `src/reshape/` ([architecture](docs/architecture/02_package_structure.md)).

## Roadmap

ReShape supports three reconstruction modes that share one geometry kernel,
fitting, tolerance and validation layer: Mode 1 Mesh Reconstruction (STL to
B-Rep and, where feasible, editable features), Mode 2 Reference-Assisted
Reconstruction (original CAD + deformed STL) and Mode 3 CAD Morphing (original
CAD + externally computed nodal displacements). ReShape performs no FEM,
thermal or structural analysis. Every phase is gated by review and approval.

| Phase | Content | Status |
|---|---|---|
| 0 | environment | done |
| 1, 1B | literature review, scientific audit, modes | done |
| 2 | datasets, benchmark framework, experiments E1-E10 | done |
| 3 | software architecture and implementation plan | in review |
| 4 | foundation packages + Mode 3 vertical slice | planned |
| 5 | Mode 3 completion, Mode 2 | planned |
| 6 | Mode 1 As-Is (valid B-Rep, analytic recovery) | planned |
| 7 | Mode 1 Design Intent (constraints, features) | planned |
| 8 | GUI (PySide6 + OpenCascade viewer) | planned |
| 9 | Siemens NX and CATIA adapters | planned |

Details and acceptance criteria: [docs/architecture/14_implementation_roadmap.md](docs/architecture/14_implementation_roadmap.md).

## Branches

- `main`: the stable branch. It only receives verified work.
- `Development`: the integration branch where day-to-day development happens.

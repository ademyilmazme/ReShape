# ReShape user guide

ReShape turns meshes and displacement data into valid CAD solids on OpenCascade. It has
three modes. Each mode is available as a CLI command, a Python function in `reshape.api`, and a
task in the desktop GUI. Every run writes a job folder: `report.json`, `report.md`, and
`outputs/` (`result.step`, `result.brep`; a `partial_` prefix when the run failed).

## Install

ReShape runs in the project's Conda environment (`environment.yml` or `conda-win-64.lock`; see
the [README](../README.md#environment)). pythonocc-core comes from conda-forge, not PyPI, so the
package declares no pip dependencies. From the repository root, in the activated environment:

```powershell
pip install --no-deps .
```

This installs the `reshape`, `reshape-gui` and `reshape-adapters` commands (version 1.1.0; check
with `reshape --version`). Without installing, use the launchers `python scripts/reshape.py` and
`python scripts/reshape_gui.py`, or `python -m reshape` with `src` on `PYTHONPATH`. On Windows,
`run.bat` in the repository root activates the environment and starts the GUI (no arguments) or
the command line (`run.bat mode1 ...`, `run.bat adapters nx ...`).

### Windows executable

`packaging/build.ps1` builds `dist\ReShape\` with `ReShape.exe` (the GUI; a project file
given on its command line is opened) and `reshape-cli.exe` (the command line:
`reshape-cli.exe mode1 ...`, `reshape-cli.exe adapters nx ...`). The folder needs no Python or
Conda. `reshape-cli.exe --self-test FOLDER` runs one job of each mode on the bundled samples
and opens the window offscreen; `FOLDER\selftest.json` reports each check. Logs of the GUI go
to `%LOCALAPPDATA%\ReShape\logs`. Building needs the Conda environment and PyInstaller in a
separate folder (`-PyInstallerSite`, see `packaging/requirements-build.txt`).

## Modes

| Mode | Input | Output | Command | API |
|---|---|---|---|---|
| 3 CAD morphing | reference STEP + nodal CSV/TXT (`Node ID, X, Y, Z, UX, UY, UZ`) | morphed solid, reference topology and ids | `reshape morph` | `morph_cad` |
| 2 reference-assisted | reference STEP + deformed STL | morphed solid matching the STL | `reshape mode2` | `morph_to_mesh` |
| 1 mesh to CAD | closed STL | valid solid (analytic faces where they fit, B-spline faces for freeform regions, else faceted) | `reshape mode1` | `reconstruct_mesh` |

```powershell
reshape morph --reference part.step --nodes field.csv --tier standard --semantics forward --out job3
reshape mode2 --reference part.step --mesh deformed.stl --tier standard --out job2
reshape mode1 --mesh scan.stl --tier standard --design-intent --out job1
reshape-gui
reshape-adapters nx --step job1/outputs/result.step --out part.prt
reshape-adapters nx --step job1/outputs/result.step --out part.prt --features --feature-graph job1/outputs/feature_graph.json
```

- **Tiers.** `ultra` 0.001, `high` 0.005, `engineering` 0.010, `standard` 0.050, `coarse`
  0.100 mm; or `--target-mm` / `--target-rel`.
- **Worker mode.** `--worker` runs the job in a cancellable process with `--timeout-s` and
  `--memory-budget-mb`.
- **Mode 3 labels.** `--semantics` and `--direction` are recorded labels; vectors are never
  reversed.
- **Mode 2.** `--register` first aligns the STL rigidly with the reference. Mesh vertices and
  sharp feature edges anchor the estimated field; facets are weighted by their chordal error, so
  coarse STLs bias the result less. A target finer than the STL's faceting is
  `not_resolvable`.
- **Mode 1.** `--design-intent` adds relations, features and a replay check, and writes
  `outputs/feature_graph.json` when verified, and `outputs/feature_history.json` (see
  [Siemens NX](#siemens-nx)).

## Desktop GUI

`run.bat` (no arguments), `reshape-gui` or `python -m reshape_gui` opens the viewer-centric window.

- **Navigator (left).** The project tree (Inputs: reference CAD, mesh, nodal field; Mode; Settings;
  Results with one entry per run: result solid, report, issues) sits over a property panel that
  follows the selected node: file information and counts for an input, the mode choice, the
  settings (tier, semantics and direction, registration, design intent, output folder), and for a
  run its status, deciding criterion, best tier, verdicts S1-S6 and the suggested action. A face
  clicked in the viewer appears as "Picked face" with its surface type, area and extent.
- **Viewer (right).** An OpenCascade 3D view: left drag rotates, middle drag pans, right drag and the
  wheel zoom, a click picks a face. Its toolbar has fit all, seven standard views, shaded /
  wireframe / shaded with edges, transparency, show or hide the reference, the deformed target
  (STL mesh, or the Mode 3 nodal points coloured by displacement), the reconstructed result, an
  overlay (the reference as a ghost over the result), mesh edges, the deviation contour with its
  colour legend, and a screenshot.
- **Toolbar and menus.** New / Open / Save project (`*.rsproj`, a small JSON file with the input
  paths, the mode and the settings), open the inputs, Run (F5) and Cancel (Shift+F5), Export STEP,
  Export to NX (needs Siemens NX; disabled with a tooltip otherwise; it runs
  `python -m reshape_adapters nx` with a time limit).
- **Bottom panel.** Stage and progress bar, the message log and the diagnostics (issue codes with
  suggested actions); collapse it to the thin strip with the arrow.
- **Deviation contour.** After a run the result's surface is coloured by its signed distance to
  the STL (Modes 1 and 2; positive outside the mesh) or by the displacement magnitude (Mode 3). It
  is computed in a separate process and is a visual aid; the accuracy claim stays with the report.

![Mode 2 result coloured by its distance to the deformed STL](images/gui/mode2_deviation.png)

## Results

| Status | Exit code | Meaning |
|---|---|---|
| `success` | 0 | valid solid and every check passes at the target |
| `failed` | 1 | a check failed (the issue says which); outputs carry a `partial_` prefix |
| `inconclusive` | 3 | the solid is exported, but a check could not be decided, usually self-interference (S4) |
| `not_resolvable` | 3 | the target is below what the inputs can resolve (the floor); try a coarser tier |
| `cancelled` | 130 | cancelled by the user |

`reshape-adapters` exits 0 only when NX's part matches the STEP (one solid, equal face
count, volume and area within 1e-4; with `--features`, see below). A CATIA part is never
checked, so CATIA exits 3. A missing CAD system also exits 3, and a failed import or build
exits 1.

The console summary names the deciding criterion, the finest tier the result meets, a suggested
action, and three separate statements: **valid solid** (S1–S3), **geometrically accurate** (a
tier met with S4 clear; `undecided` while S4 is open) and **parametric model** (`verified` only
when a feature history was rebuilt and matched the solid). Checks: S1 kernel validity, S2 closed shell, S3 one solid, S4 no
self-interference, S5 topology and ids (Modes 2–3), S6 entity tolerances (Modes 2–3), STEP round
trip, accuracy. In Mode 3 accuracy is measured at the nodes; in Modes 1–2 it is the two-sided
distance to the mesh.

## Siemens NX

`reshape-adapters nx` runs an NX Open journal in batch (`run_journal.exe` of the newest NX
installation, or `UGII_BASE_DIR`). Every run has a hard timeout (300 s for the feature tree,
900 s for the import); on timeout the whole NX process tree is killed.

- **Import (default).** The STEP becomes a body in a new millimetre part; NX's solid count,
  faces, volume and area are compared with the STEP.
- **Feature tree (`--features`).** ReShape first turns the solid into a parametric feature
  history (`reshape.api.parametric_history`; written as `<part>_history/feature_history.json`),
  then the journal builds it as native, editable NX features:

  | history feature | NX feature |
  |---|---|
  | `extrude` (planar profile of lines and arcs) | Sketch + Extrude |
  | `revolve` (profile in a half-plane, closed along the axis) | Sketch + Revolve |
  | `imported_body` (the solid without the recognised features) | imported STEP body |
  | `pocket` (floor profile, depth) | Sketch + Extrude, subtract |
  | `fillet` (radius, edges) | Edge Blend (edges found on the NX body by geometry) |
  | `hole` (diameter, depth or through, axis) | Sketch circle + Extrude, subtract |
  | `pattern_circular` (count, angle, axis) | Pattern Feature, circular |

  The base is recognised after the holes, pockets and fillets are removed from the solid
  (OpenCascade defeaturing): an extrusion, a revolution, or else the imported body. Before NX
  runs, the history is replayed with OpenCascade and compared with the solid; only features
  that verify are kept (falling back to fewer features, then to the imported body).
- **Verification.** The journal saves the `.prt`, writes `<part>_nx_record.json` (features with
  NX names and types, bodies, volume, area) and exports the NX body to `<part>_nx.step`.
  `verified` (exit 0) only when every feature was built, NX has one solid, the NX body is within
  the tier's tolerance of the history solid and of the input solid (two-sided sampled distance)
  and its volume within 1e-4 of the history solid's. `--tier` sets the tolerance (default
  `standard`); `--feature-graph` records the Mode 1 design intent as provenance. The journal
  (`<part>_features.py`, the history embedded) can be re-run in NX.
- **Limits.** Holes are cut as extrudes (flat bottom; no drill-point, countersink or thread),
  patterns are circular only, fillets are constant-radius edge blends, pockets have one floor
  and straight walls. Sketches carry the inferred coincident constraints but no dimensions:
  the values to edit are the feature parameters (extrude and pocket depths, hole diameters,
  blend radii, pattern count and angle). Chamfers, drafts, bosses, linear patterns and
  freeform faces stay in the base (revolve profile or imported body). Verified with NX 2506.

## What ReShape does not do

- It performs no FEM, thermal or structural analysis.
- In Mode 2 the tangential part of the motion is not observable.
- Mode 1 fits planes, spheres, cylinders, cones, tori and freeform B-spline faces; regions it
  cannot assemble (narrow fillet tori broken into small patches, closed ring bands) keep the
  faceted fallback, which is reported.
- Design Intent records holes, fillets and circular hole patterns; the parametric history adds
  extrude/revolve bases, pockets and fillet edges, but no chamfers, drafts or freeform
  features (they stay in the base).
- The CATIA adapter was not run (no CATIA installation); the NX adapter (import and feature
  tree) was verified with NX 2506.

Measured results and open limitations: [Phase 5 report](architecture/21_phase5_report.md),
[Phases 6–11](architecture/22_phases_6_to_11.md) and [release 1.1](architecture/24_v1_1_report.md).

# ReShape user guide

ReShape turns meshes and displacement data into valid CAD solids on OpenCascade. It has
three modes. Each mode is available as a CLI command, a Python function in `reshape.api`, and a
tab in the desktop GUI. Every run writes a job folder: `report.json`, `report.md`, and
`outputs/` (`result.step`, `result.brep`; a `partial_` prefix when the run failed).

## Modes

| Mode | Input | Output | Command | API |
|---|---|---|---|---|
| 3 CAD morphing | reference STEP + nodal CSV/TXT (`Node ID, X, Y, Z, UX, UY, UZ`) | morphed solid, reference topology and ids | `reshape morph` | `morph_cad` |
| 2 reference-assisted | reference STEP + deformed STL | morphed solid matching the STL | `reshape mode2` | `morph_to_mesh` |
| 1 mesh to CAD | closed STL | valid solid (analytic faces where they fit, else faceted) | `reshape mode1` | `reconstruct_mesh` |

```powershell
python -m reshape morph --reference part.step --nodes field.csv --tier standard --semantics forward --out job3
python -m reshape mode2 --reference part.step --mesh deformed.stl --tier standard --out job2
python -m reshape mode1 --mesh scan.stl --tier standard --design-intent --out job1
python -m reshape_gui
python -m reshape_adapters nx --step job1/outputs/result.step --out part.prt
```

- **Tiers.** `ultra` 0.001, `high` 0.005, `engineering` 0.010, `standard` 0.050, `coarse`
  0.100 mm; or `--target-mm` / `--target-rel`.
- **Worker mode.** `--worker` runs the job in a cancellable process with `--timeout-s` and
  `--memory-budget-mb`.
- **Mode 3 labels.** `--semantics` and `--direction` are recorded labels; vectors are never
  reversed.
- **Mode 2.** `--register` first aligns the STL rigidly with the reference.
- **Mode 1.** `--design-intent` adds relations, features and a replay check, and writes
  `outputs/feature_graph.json` when verified.

## Results

| Status | Exit code | Meaning |
|---|---|---|
| `success` | 0 | valid solid and every check passes at the target |
| `failed` | 1 | a check failed (the issue says which); outputs carry a `partial_` prefix |
| `inconclusive` | 3 | the solid is exported, but a check could not be decided, usually self-interference (S4) |
| `not_resolvable` | 3 | the target is below what the inputs can resolve (the floor); try a coarser tier |
| `cancelled` | 130 | cancelled by the user |

The console summary names the deciding criterion, the finest tier the result meets, and a
suggested action. Checks: S1 kernel validity, S2 closed shell, S3 one solid, S4 no
self-interference, S5 topology and ids (Modes 2–3), S6 entity tolerances (Modes 2–3), STEP round
trip, accuracy. In Mode 3 accuracy is measured at the nodes; in Modes 1–2 it is the two-sided
distance to the mesh.

## What ReShape does not do

- It performs no FEM, thermal or structural analysis.
- In Mode 2 the tangential part of the motion is not observable.
- Mode 1 fits planes, spheres, cylinders, cones and tori only (no freeform surfaces); other
  regions stay faceted.
- Design Intent records holes, fillets and circular hole patterns, not a parametric history.
- The CATIA adapter was not run (no CATIA installation); the NX adapter was verified with NX
  2506.

Measured results and open limitations: [Phase 5 report](architecture/21_phase5_report.md) and
[Phases 6–11](architecture/22_phases_6_to_11.md).

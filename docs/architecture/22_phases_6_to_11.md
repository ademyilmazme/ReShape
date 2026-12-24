# 22 — Phases 6–11: Mode 2, Mode 1 As-Is and Design Intent, GUI, CAD adapters, release

Phases 6–11 were approved in advance (2026-12-15) with the instruction to prioritise working
software and to document limitations rather than pursue perfection. Each phase is one short
section: what was built, how it was validated, the measured result and the open limitations.
Numbers come from the benchmark manifests named in each section (rows in Git-ignored `data/`).

## Phase 6 — Mode 2 (reference CAD + deformed STL)

**Built.** `reshape.api.morph_to_mesh`, CLI `reshape mode2`, packages `reference` and
`mesh.stl`, `kernel.sampling`:

- the STL's float32 quantisation and an estimated faceting error enter the floor;
- reference area samples on the exact faces;
- closest-point correspondence with a normal-agreement test; faces without support are a
  topology mismatch (fatal), partly supported faces are warned;
- the estimated field is a non-rigid fit: point-to-plane to the mesh plus neighbour smoothness
  (sparse least squares, re-linearised). Its tangential part is an assumption, labelled as such;
- optional rigid point-to-plane ICP; the conditioning of the exact reference geometry flags
  turned parts (`REFERENCE.REGISTRATION_ILL_CONDITIONED`);
- per-face slippage (Gelfand 2004) in the report;
- then the Mode 3 affine or morph path; the accuracy claim is the two-sided distance between
  the result and the mesh (sampled both ways), not a displacement.

**Validation.** Synthetic families: the Phase 4 dev/val cases (VS3 and VS4 builders, 53 cases)
and the test cases once (27). The STL is the exact field applied to a 0.01 mm tessellation,
written as float32 (`p6_mode2_*_standard.json`). Tier standard (0.05 mm):

| split | n | success (against the STL) | true error ≤ 0.05 mm | median / max wall |
|---|---|---|---|---|
| dev/val | 53 | 50 (two disk cases at 0.0535 mm, one bracket failed) | 42 | 95 s / 268 s |
| test | 27 | 25 (one failed, one inconclusive) | 20 | 51 s / 163 s |

The true error is measured against the exact deformed geometry. Where it exceeds the target
on a success, these are bending cases whose test STLs keep large facets on planes (a plane is
tessellated from its boundary only, then bent). The result matches the STL as claimed; the STL
itself deviates from the true shape by up to 0.1 mm, and the faceting estimate in the floor
does not catch these few large facets.

Tests: `tests/reshape/pipeline/test_pipeline_mode2.py`:
- expansion on the exact path; bending through the morph;
- registration of a rigid offset; ambiguity flagged on a turned part;
- topology mismatch on a removed feature; STL reader and slippage.

Full suite 638 passed, 1 skipped.

**Limitations.** Tangential motion is not observable (only the shape is claimed). Only
synthetic, noise-free STLs were tested (float32, 0.01 mm faceting); scans with noise, holes or
outliers are not. The faceting error that enters the floor is an estimate (99.5th
percentile of the adjacent-facet sagitta below 15°): it misses a few large bent facets,
and then `success` means "matches the STL", not "matches the true shape". Registration needs a
start within the correspondence radius (5 % of the diagonal).

## Phase 7 — Mode 1 As-Is (closed STL to a valid B-Rep solid)

**Built.** `reshape.api.reconstruct_mesh`, CLI `reshape mode1`, packages `recon` (promoted
from the Phase 2 prototypes: tessellation-aware sharp edges (E2), region growing with plane,
sphere, cylinder, cone and torus fits (E3)) and `kernel.build`.

- **R2, analytic solid.** One face per region on its fitted surface. Corners are placed where
  the surfaces meeting there intersect; edges lie on the intersection of the two surfaces (a
  segment between two planes, else a B-spline through the boundary points moved onto both).
  Faces are built from these shared edges, fixed by ShapeFix and sewn. The solid must keep
  every face, in one shell and one more for each cavity closed on all sides.
- **R1, faceted fallback.** When a region has no analytic fit (freeform) or the assembly
  fails: the mesh triangles as planar faces on shared edges, coplanar faces merged. It is a
  valid solid identical to the mesh, but curved regions stay faceted (`BREP.FACETED_FALLBACK`).
- **Checks without a reference.** S1 BRepCheck, S2 closure, S3 one solid, S4 the frozen
  self-interference rule (not evaluated above 2000 faces: inconclusive), the STEP round trip,
  and the two-sided distance to the mesh. The floor includes the STL's float32 rounding and
  its estimated faceting error.
- **Fixes found on the benchmark.**
  - Fits are the ones the segmentation accepted, re-tested on the whole region with the
    facet test capped by the mesh's faceting error: a sphere through two boundary circles had
    passed for a cone.
  - Concave regions get their wires reversed for the surface.
  - Cone half-angles are folded.
  - Degenerate triangles are dropped.

**Validation.** Synthetic families: the first dev and the first val part of each of the 12
families (24), and the first test part of each, once (12). The STL is a 0.01 mm / 0.1 rad
tessellation of the exact part, written as float32 (`p7_mode1_*_standard.json`). Tier standard:

| split | n | valid solid | analytic (R2) | success | inconclusive | failed | true error ≤ 0.05 mm | median wall |
|---|---|---|---|---|---|---|---|---|
| dev/val | 24 | 24 | 14 | 11 | 11 | 2 | 23 | 39 s |
| test | 12 | 12 | 8 | 6 | 4 | 2 | 12 | 29 s |

- **Inconclusive:** S4 undecided on an analytic solid, or not evaluated on a faceted solid.
- **Failed:**
  - three analytic solids lose an edge in the STEP round trip (flange_011, prim_cyl_cone_002,
    disk_005);
  - one wrong analytic solid (prim_sph_torus_014, 9.7 mm off) is caught by the accuracy check.
- **True error.** Measured against the original CAD in both directions: ≤ 0.014 mm on every
  run except that one.
- **Faceted fallback.** Used for families with freeform faces (bspline_solid, aerofoil) or
  complex assemblies (shaft_007, bracket, disk_000, block_fillets_005).

Tests: `tests/reshape/pipeline/test_pipeline_mode1.py` (analytic solid, open mesh rejected,
faceted fallback, CLI).

**Limitations.** No freeform (B-spline) surface fitting: such parts stay faceted (R1).
Assembly fails on some complex parts (many small regions, nearly tangent surfaces): faceted
fallback. Three of 22 analytic solids lose an edge in the STEP round trip (reported failed). S4 is often
inconclusive on larger solids. Only noise-free synthetic meshes were tested.

## Phase 8 — Mode 1 Design Intent

**Built.** `reconstruct_mesh(..., design_intent=True)`, CLI `--design-intent`, `recon.intent`,
`reshape.ir` (FeatureGraph, Feature, Relation, Param, Datum).

- **Relations.** `axis_aligned`, `parallel` (direction clusters within 1°), `coaxial` and
  `equal_radius` (cylinders, within twice the fit tolerance). A candidate is accepted only
  when its members, refitted under it, keep every vertex within the fit tolerance and their
  RMS within a quarter of it of the free fit. This is the residual part of the E6 rule; the
  statistical part is not promoted.
- **Features.** `hole` (concave cylinder, diameter and depth), `fillet` (cylinder or torus with
  a mostly tangent boundary), `pattern_circular` (three or more equal parallel holes on a
  circle), the rest `imported_geometry`.
- **Replay check.** The constrained faces are rebuilt on the mesh topology and compared with
  the As-Is solid (area samples both ways, exact B-Rep distance). Only within the target is
  the constrained solid delivered (level R3, `feature_graph.json`). Otherwise the As-Is solid
  is delivered (R2, `RECOGNITION.INTENT_NOT_VERIFIED`).

**Validation.** The Mode 1 benchmark parts with `--design-intent`, tier standard
(`p8_intent_*_standard.json`):

| split | n | analytic | R3 verified | R2 (intent not used) | features found |
|---|---|---|---|---|---|
| dev/val | 24 | 14 | 12 | 2 | 55 holes, 12 fillets, 10 circular patterns |
| test | 12 | 8 | 6 | 2 | 37 holes, 5 circular patterns |

- **Relations.** 69 accepted on dev/val and 25 on test. No candidate was rejected by the
  residual rule: the windows are narrow and the parts are exact.
- **Replay.** It rejected two constrained models that deviated from the As-Is solid (2.91 mm
  and 14.4 mm). The other R2 cases had no relation to apply (a sphere).

Tests: `tests/reshape/pipeline/test_design_intent.py`: a plate with four holes on a circle gives
R3, 4 holes, a pattern of radius 20 mm, accepted relations and a verified replay.

**Limitations.** No parametric feature history: the replay rebuilds faces, not a sequence of
CAD operations. Features are limited to holes, fillets and circular hole patterns. The
statistical acceptance of E6 is not used.

## Phase 9 — Desktop GUI

**Built.** `reshape_gui` (PySide6 with the OpenCascade viewer), started by `python -m
reshape_gui` or `scripts/reshape_gui.py`. It calls only `reshape.api`; an architecture test
enforces that.

- **Tabs.** Mode 3 (reference STEP, nodal file, semantics, direction), Mode 2 (reference STEP,
  deformed STL, registration) and Mode 1 (closed STL, design intent), plus tier and output
  folder.
- **Running.** Jobs run in the cancellable worker process. A `QThread` waits for them, and
  progress reaches the window through Qt signals, so the window stays responsive.
- **Results.** Status, the summary (deciding criterion, best tier passed, suggested action),
  the issue table, buttons for `report.md` and the output folder.
- **Viewer.** Reference and result shown in the OCC viewer, with a placeholder when OpenGL is
  unavailable.

**Validation.** `tests/gui` runs offscreen (8 tests):
- the window builds; Run stays disabled until the inputs exist;
- an end-to-end Mode 3 run succeeds while a timer keeps ticking in the event loop (the window
  stays responsive);
- Cancel ends the job cancelled;
- the summary logic; the Mode 1 tab builds a mesh-only request.

The window was also opened on a real display.

**Limitations.** The OpenGL viewer is not exercised by the automated tests (offscreen). There
is no end-to-end GUI test for Modes 1 and 2 (they share the tested job thread and API calls).

## Phase 10 — Siemens NX and CATIA V5 adapters

**Built.** `reshape_adapters` (outside the kernel-neutral `reshape` package; an architecture test
keeps `reshape` free of it), command `python -m reshape_adapters nx|catia --step result.step
--out part.prt|part.CATPart`.

- **NX.** `export_to_nx` finds `run_journal.exe` (NX install or `UGII_BASE_DIR`). It runs a
  journal that imports the STEP into a new part (STEP AP242 importer), saves the `.prt` and
  writes the solid count, faces, volume and area. `verify` then compares them with the STEP:
  - exactly one solid and an equal face count;
  - volume and area within 1e-4 relative.
- **CATIA V5.** `export_to_catia` writes a CATScript macro (open the STEP, save as CATPart). It
  runs the macro in batch only if `CNEXT.exe` is found.

The CLI exit codes:

| outcome | NX | CATIA |
|---|---|---|
| system missing | 3 | 3 |
| verified | 0 | — |
| part written, not verified | — | 3 |
| failed or no part | 1 | 1 |

**Validation.** `tests/adapters` (5 tests):
- NX 2506 on this machine: a box with a hole gives one solid with 7 faces, volume 22429.293 mm³
  against 22429.204 mm³ from OpenCascade (4e-6), verified;
- the CATIA macro is written and its absence reported;
- the CATIA CLI never exits 0.

**Limitations.** CATIA is not installed here: the CATIA path is untested beyond the macro text,
and its part is not checked against the STEP. The NX verification compares global properties
(volume, area, face count), not a point-wise distance. The adapters import the B-Rep as a dumb
solid (no NX or CATIA feature tree). Mode 1 design-intent graphs are not turned into native
features.

## Phase 11 — Release 1.0.0

**Built.**
- **Packaging.** `pyproject.toml` declares `reshape` 1.0.0 with the console commands `reshape`,
  `reshape-gui` and `reshape-adapters`. It uses the setuptools `src` layout. Runtime
  dependencies stay with the Conda environment (pythonocc-core is not on PyPI).
- **Docs.** `docs/user_guide.md` (install, modes, commands, statuses and exit codes, limits);
  README status and install section.
- **Release test.** `tests/e2e/test_release.py`: version and entry points, and one run of each
  mode through the CLI.

**Validation.**
- The wheel `reshape-1.0.0-py3-none-any` builds. Installed into a scratch folder (not the
  environment), its `reshape.exe --version` prints 1.0.0 and the three packages import from the
  install.
- Full suite at the release state: 673 passed, 1 skipped (offscreen Qt). Ruff clean.

**Limitations.**
- `pip install --no-deps .` needs setuptools at build time (pip fetches it unless the build is
  isolated off). The Conda environment does not include it.
- No installer or frozen executable. Windows only was tested.
- The phase results above stand: in particular, Mode 3 acceptance on real FE fields was not met.
